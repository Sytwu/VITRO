"""The upstream trainer, training a `VitroGaussians` model.

Upstream optimises the Gaussians. What VITRO adds is optimised around each upstream iteration: before it, a
Ref-IDU round (at `refidu.rounds`) and the mask loss. Inside it, the hull loss (through `get_losses`). After it, the
medium and, if learned, the IOR. Every checkpoint is evaluated as it is saved, in place of upstream's validation:
the last one into the run directory, the others into history/step_<N>/.
"""

import math
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from omegaconf import OmegaConf
from threedgrut import datasets
from threedgrut.trainer import Trainer3DGRUT
from torch.utils.tensorboard import SummaryWriter

from vitro import refidu, report
from vitro.cameras import fibonacci_sphere
from vitro.config import from_upstream, scene_dir
from vitro.evaluate import evaluate, render_videos
from vitro.model import VitroGaussians
from vitro.priors import Hull, hull_loss, mask_loss, resolve_hull
from vitro.scene import SceneDataset, load_scene

IOR_LR, IOR_FD_EPS = 1e-3, 1e-2
MEDIUM_GRAD_CLIP = 1.0
LOG_EVERY = 100  # steps between the logged values that need a host sync


class LearnableIOR:
    """Adam on the IOR along a central finite difference of the loss.

    The IOR decides where rays go, and the tracer has no gradient with respect to a ray's origin or direction, so
    the gradient is measured instead: the same batch is rendered at two nearby IORs.
    """

    def __init__(self, value: torch.Tensor):
        self.value = value  # the 0-d tensor the renderer reads, updated in place
        self.optimizer = torch.optim.Adam([value], lr=IOR_LR)

    @torch.no_grad()
    def step(self, loss) -> None:
        """One step along the central difference of `loss()`, which renders with the current `value`."""
        n = self.value.item()
        losses = []
        for probe in (n + IOR_FD_EPS, n - IOR_FD_EPS):
            self.value.fill_(probe)
            losses.append(float(loss()))
        self.value.fill_(n)

        gradient = (losses[0] - losses[1]) / (2 * IOR_FD_EPS)
        if math.isfinite(gradient):  # a non-finite one would stay in Adam's moments for the rest of the run
            self.value.grad = torch.full_like(self.value, gradient)
            self.optimizer.step()
            self.value.clamp_(1.0, 3.0)  # below 1 the medium would be rarer than air, above 3 no transparent solid


class VitroTrainer(Trainer3DGRUT):
    """conf: the upstream config of `config.to_upstream`."""

    def init_dataloaders(self, conf):
        """Upstream's loaders, over the scene's training split and its "val" split (else "test")."""
        self.scene = load_scene(scene_dir(conf))
        val_split = "val" if "val" in self.scene.splits else "test"
        made = SceneDataset(self.scene, conf.train.split), SceneDataset(self.scene, val_split)
        # upstream builds the loaders around datasets.make: hand it ours, so its loader settings stay as they are
        with mock.patch.object(datasets, "make", lambda **_: made):
            super().init_dataloaders(conf)

    def init_experiments_tracking(self, conf):
        out = Path(conf.out)
        out.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(from_upstream(conf), out / "config.yaml", resolve=True)
        self.tracking = SimpleNamespace(writer=SummaryWriter(str(out / "tensorboard")), output_dir=str(out))

    def init_model(self, conf, scene_extent=None):
        self.model = VitroGaussians(conf, self.scene, scene_extent=scene_extent)
        self.medium_optimizer = torch.optim.Adam(self.model.medium.parameters(), lr=conf.medium.lr)
        self.ior = LearnableIOR(self.model.ior) if conf.refraction.learn_ior else None
        self.hull = Hull(*resolve_hull(conf, self.scene)) if conf.hull.weight > 0 else None
        self.refidu_steps = set(conf.refidu.rounds)
        self.silhouettes = []  # Ref-IDU's kept views, for the mask loss
        self.refidu_done = []  # directions repaired so far
        self.started, self.paused = None, 0.0  # seconds of evaluation and Ref-IDU, left out of the training time

    def write(self, tag: str, value: float, step: int | None = None) -> None:
        self.tracking.writer.add_scalar(tag, value, self.global_step if step is None else step)

    def get_losses(self, gpu_batch, outputs):
        losses = super().get_losses(gpu_batch, outputs)
        if self.hull is not None:
            h = self.conf.hull
            losses["hull_loss"] = hull_loss(self.model, self.hull, h.weight, self.global_step, h.warmup)
            losses["total_loss"] = losses["total_loss"] + losses["hull_loss"]
        if torch.is_grad_enabled() and self.global_step % LOG_EVERY == 0:  # not the IOR's probes; no sync per step
            if "hull_loss" in losses:
                self.write("loss/hull", losses["hull_loss"].item())
            mse = (outputs["pred_features"].detach() - gpu_batch.rgb_gt).square().mean()
            self.write("train/psnr", -10 * math.log10(max(mse.item(), 1e-10)))
        return losses

    def refidu_round(self) -> None:
        """One Ref-IDU round into <out>/refidu/<step>/: its kept silhouettes join those of the mask loss."""
        step, root = self.global_step, Path(self.tracking.output_dir) / "refidu"
        hull_path, _ = resolve_hull(self.conf, self.scene)
        views, directions, haze = refidu.run_round(
            self.model, self.scene, self.conf, hull_path, root / str(step), self.refidu_done
        )
        self.refidu_done += directions
        self.silhouettes += views
        torch.save(self.silhouettes, root / "masks.pt")
        self.write("refidu/haze", haze, step)
        self.write("refidu/kept", len(views), step)
        print(f"Ref-IDU at {step}: kept {len(views)} of {len(directions)}, {len(self.silhouettes)} in all", flush=True)

    def run_train_iter(self, global_step, batch, profilers, metrics, conf):
        if self.started is None:
            self.started = time.perf_counter()
        if global_step in self.refidu_steps:
            start = time.perf_counter()
            self.refidu_round()
            self.paused += time.perf_counter() - start
        if self.silhouettes:
            # before the photograph's iteration: its gradient joins the upstream optimizer step and densification
            r = conf.refidu
            mask, color = mask_loss(self.model, self.silhouettes, r.mask_weight, r.color_weight, global_step, r.warmup)
            (mask + color).backward()
            self.write("loss/mask", mask.item(), global_step)
            self.write("loss/color", color.item(), global_step)
        super().run_train_iter(global_step, batch, profilers, metrics, conf)
        self.step_medium(global_step)
        if self.ior is not None:
            gpu_batch = self.train_dataset.get_gpu_batch_with_intrinsics(batch)
            self.ior.step(lambda: self.get_losses(gpu_batch, self.model(gpu_batch, frame_id=global_step))["total_loss"])
        if global_step % LOG_EVERY == 0:
            self.write("refraction/ior", self.model.ior.item(), global_step)

    def step_medium(self, global_step: int) -> None:
        """Apply the gradient the iteration left on the medium (none if the medium is off: then a no-op)."""
        if not self.conf.medium.enabled:
            return
        parameters = list(self.model.medium.parameters())
        # the learning rate decays exponentially from medium.lr to medium.lr_final over the run
        m = self.conf.medium
        for group in self.medium_optimizer.param_groups:
            group["lr"] = m.lr * (m.lr_final / m.lr) ** (global_step / self.n_iterations)
        # one non-finite gradient would stay in Adam's moments for the rest of the run, so that step is skipped
        if all(torch.isfinite(p.grad).all() for p in parameters if p.grad is not None):
            torch.nn.utils.clip_grad_norm_(parameters, MEDIUM_GRAD_CLIP)
            self.medium_optimizer.step()
        self.medium_optimizer.zero_grad()
        if global_step % LOG_EVERY == 0:
            with torch.no_grad():
                _, attenuation, backscatter = self.model.medium(fibonacci_sphere(256).to(self.model.device))
            self.write("medium/sigma_attn", attenuation.mean().item(), global_step)
            self.write("medium/sigma_bs", backscatter.mean().item(), global_step)

    def save_checkpoint(self, last_checkpoint: bool = False):
        """Save the model and evaluate it: into history/step_<N>/, or for the last step into the run directory,
        with the video and the report.

        Upstream calls this twice for the last step: inside its iteration (before the medium step), which is
        skipped, and after training.
        """
        final = self.global_step >= self.n_iterations
        if final and not last_checkpoint:
            return
        start = time.perf_counter()
        if final:
            self.write("time/train_minutes", (start - self.started - self.paused) / 60)
        out = Path(self.tracking.output_dir)
        out_dir = out if final else out / "history" / f"step_{self.global_step}"
        out_dir.mkdir(parents=True, exist_ok=True)
        parameters = self.model.get_model_parameters() | self.strategy.get_strategy_parameters()
        torch.save(parameters | {"global_step": self.global_step, "epoch": self.n_epochs - 1}, out_dir / "ckpt.pt")

        self.model.build_acc(rebuild=True)
        results = evaluate(self.model, out_dir)
        for name, value in results.items():
            if isinstance(value, float | int):
                self.write(f"eval/{name}", value)
        if final and self.conf.output.video:
            render_videos(self.model, out_dir)
        if final and self.conf.output.report:
            self.tracking.writer.flush()
            report.write(self.model, out_dir)
        self.paused += time.perf_counter() - start
