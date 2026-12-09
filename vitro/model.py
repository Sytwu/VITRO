"""The upstream Gaussian model inside a refractive container, its render modes, and the checkpoint loader."""

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from threedgrut.datasets.protocols import Batch
from threedgrut.model.model import MixtureOfGaussians, nearest_neighbor_dist_cpuKD

from vitro import tracer
from vitro.config import from_upstream, lost_in_upgrade, rename_scene, scene_dir, to_upstream, upgrade
from vitro.container import contains, load_container
from vitro.environment import Environment
from vitro.medium import Medium
from vitro.renderer import render
from vitro.scene import Scene, load_scene

FORMAT = "vitro/2"  # vitro/1 checkpoints load too: their config is upgraded


@dataclass(frozen=True)
class Mode:
    """What a render shows. refract: rays bend at the container (else straight, as without it). gaussians: all of
    them, only the object's (`VitroGaussians.keep`), or none. medium, background: whether they are rendered."""

    refract: bool
    gaussians: Literal["all", "kept", "none"]
    medium: bool
    background: bool


MODES = {
    "full": Mode(True, "all", True, True),  # the scene as trained
    "object": Mode(False, "kept", False, False),  # the object alone, without its container, on black
    "no_medium": Mode(True, "all", False, True),
    "medium_only": Mode(True, "none", True, False),
    "no_object": Mode(True, "none", True, True),
}


class VitroGaussians(MixtureOfGaussians):
    """Gaussians inside the scene's container, rendered through it with `renderer.render`."""

    def __init__(self, conf: DictConfig, scene: Scene, scene_extent=None):
        """conf: the upstream config of `config.to_upstream`."""
        super().__init__(conf, scene_extent=scene_extent)
        self.scene = scene
        self.container = load_container(scene, self.device)
        self.env = Environment(scene.env_map, scene.env_color, self.device)
        self.black = Environment.black(self.device)
        self.medium = Medium().to(self.device)
        ior = scene.ior if conf.refraction.ior == "scene" else conf.refraction.ior
        self.ior = torch.tensor(float(ior), device=self.device)  # 0-d, updated in place when learned
        self.keep = None  # (N,) bool: the Gaussians of the "object" mode, set by evaluation

    def forward(self, batch: Batch, train=False, frame_id=0, mode="full") -> dict[str, torch.Tensor]:
        m = MODES[mode]
        if m.gaussians == "none":
            visible = torch.zeros(self.num_gaussians, dtype=torch.bool, device=self.device)
        elif m.gaussians == "kept":
            assert self.keep is not None, f"mode {mode!r} needs model.keep (cleanup.object_gaussians)"
            visible = self.keep
        else:
            visible = None
        if not m.refract:
            return tracer.trace(self, batch, frame_id=frame_id, visible=visible)
        return render(
            self,
            batch,
            self.container,
            self.ior,
            self.env if m.background else self.black,
            front_reflection=self.conf.refraction.reflection,
            medium=self.medium if m.medium and self.conf.medium.enabled else None,
            near_background=m.background,
            tir=self.conf.refraction.total_internal_reflection,
            frame_id=frame_id,
            visible=visible,
        )

    def init_from_random_point_cloud(self, num_gaussians: int = 100_000, **kwargs):
        """Upstream's random initialisation, with the Gaussians spread through the container instead of a box."""
        low, high = (torch.tensor(b, dtype=torch.float32, device=self.device) for b in self.container.bounds)
        positions = torch.empty(0, 3, device=self.device)
        while len(positions) < num_gaussians:
            candidates = low + (high - low) * torch.rand(2 * num_gaussians, 3, device=self.device)
            positions = torch.cat([positions, candidates[contains(self.container, candidates)]])[:num_gaussians]

        super().init_from_random_point_cloud(num_gaussians, **kwargs)
        # upstream's size of a Gaussian, for the new positions
        distance = nearest_neighbor_dist_cpuKD(positions).clamp_min(1e-3)
        with torch.no_grad():
            self.positions.copy_(positions)
            self.scale.copy_(torch.log(distance * self.conf.model.default_scale_factor)[:, None].expand(-1, 3))

    def get_model_parameters(self) -> dict:
        """The upstream checkpoint, plus VITRO's config, the medium and the IOR, loadable with `weights_only=True`."""
        parameters = super().get_model_parameters()
        for group in parameters["optimizer"]["param_groups"]:  # upstream's schedulers set numpy learning rates
            group.update({k: v.item() for k, v in group.items() if isinstance(v, np.generic)})
        return parameters | {
            "config": OmegaConf.to_container(from_upstream(self.conf), resolve=True),
            "medium": self.medium.state_dict(),
            "ior": float(self.ior.item()),
            "format": FORMAT,
            "scene_extent": float(self.scene_extent),
        }

    def init_from_checkpoint(self, checkpoint: dict, setup_optimizer=True):
        super().init_from_checkpoint(checkpoint, setup_optimizer)
        self.medium.load_state_dict(checkpoint["medium"])
        self.ior.fill_(checkpoint["ior"])  # in place: a learned IOR's optimizer holds this tensor


def load_model(path, overrides=(), scene=None, device="cuda") -> tuple[VitroGaussians, DictConfig, Scene]:
    """A checkpoint as a model ready to render, its upstream config (with `overrides`, key=value pairs of VITRO's
    config) and its scene.

    scene: the scene directory, in place of the one stored in the checkpoint (needed for a portable checkpoint).
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format") not in (FORMAT, "vitro/1"):
        raise ValueError(f"{path}: not a {FORMAT} checkpoint")
    stored = checkpoint["config"]
    if checkpoint["format"] == "vitro/1":
        if lost := lost_in_upgrade(stored):
            warnings.warn(f"{path}: upstream settings not carried over from this old checkpoint: {lost}", stacklevel=2)
        stored = upgrade(stored)
    else:
        stored = OmegaConf.create(stored)
        stored.scene = rename_scene(stored.scene)
    OmegaConf.set_struct(stored, True)  # a misspelt override fails instead of being ignored
    conf = OmegaConf.merge(stored, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.set_struct(conf, False)
    if scene is not None:
        path = Path(scene).resolve()
        conf.data, conf.scene = str(path.parents[1]), str(Path(*path.parts[-2:]))  # data root / category/scene
    if conf.scene is None or conf.data is None or not scene_dir(conf).is_dir():
        raise FileNotFoundError(f"scene {conf.data}/{conf.scene} not found: pass --scene DIR")
    scene = load_scene(scene_dir(conf))

    conf = to_upstream(conf)
    tracer.build(conf)
    model = VitroGaussians(conf, scene)
    model.init_from_checkpoint(checkpoint, setup_optimizer=False)
    if any(o.split("=", 1)[0] == "refraction.ior" for o in overrides) and conf.refraction.ior != "scene":
        model.ior.fill_(float(conf.refraction.ior))  # the checkpoint's IOR was just loaded over it
    model.build_acc()
    return model, conf, scene
