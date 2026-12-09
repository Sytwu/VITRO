"""Configuration: vitro.yaml, a recipe over it and key=value pairs over both, plus the upstream config it implies.

conf = load_config(["scene=controlled/Burj-Al-Arab", "recipe=full"])
upstream = to_upstream(conf)   # what upstream 3DGRUT's trainer and model read, with VITRO's groups beside it
"""

import importlib.util
import random
import shutil
import warnings
from pathlib import Path

import numpy as np
import threedgrut
import threedgrut.utils.misc  # noqa: F401  registers upstream's `div` and `eq` resolvers
import torch
from omegaconf import DictConfig, OmegaConf

from vitro import flux, sam
from vitro.scene import CONTAINER_MISSING, Scene

CONFIG_DIR = Path(__file__).parent / "configs"
UPSTREAM_DIR = Path(threedgrut.__file__).parents[1] / "configs"
RECIPES = ["system", *sorted(p.stem for p in (CONFIG_DIR / "recipe").glob("*.yaml"))]
INIT = {"container": "random", "points": "fused_point_cloud", "hull": "point_cloud"}  # -> upstream's initialization
OPTIMIZE = {  # -> upstream's model.optimize_<name>
    "position": ["position"],
    "rotation": ["rotation"],
    "scale": ["scale"],
    "opacity": ["density"],
    "color": ["features_albedo", "features_specular"],
}
IDU_MODELS = (flux.REPO, sam.REPO)
KEYS = tuple(OmegaConf.load(CONFIG_DIR / "vitro.yaml"))  # the top-level keys of VITRO's config

# used by upstream's base_gs.yaml, registered by its train.py, which VITRO does not run
OmegaConf.register_new_resolver("int_list", lambda values: [int(x) for x in values], replace=True)


def load_config(args: list[str]) -> DictConfig:
    """vitro.yaml, then recipe/<recipe>.yaml, then the key=value pairs of `args`. An unknown key fails."""
    command_line = OmegaConf.from_dotlist(list(args))
    recipe = command_line.get("recipe", "system")
    if recipe not in RECIPES:
        raise ValueError(f"recipe: unknown {recipe!r}, choose from {RECIPES}")
    conf = OmegaConf.load(CONFIG_DIR / "vitro.yaml")
    OmegaConf.set_struct(conf, True)
    layers = [OmegaConf.load(CONFIG_DIR / "recipe" / f"{recipe}.yaml")] if recipe != "system" else []
    return OmegaConf.merge(conf, *layers, command_line)


def scene_dir(conf: DictConfig) -> Path:
    return Path(conf.data) / conf.scene


def to_upstream(conf: DictConfig) -> DictConfig:
    """Upstream 3DGRUT's config for `conf`: upstream's defaults with the keys VITRO sets, and VITRO's own groups
    beside them (upstream reads only its own keys)."""
    g, t = conf.gaussians, conf.train
    base = OmegaConf.load(UPSTREAM_DIR / "base_gs.yaml")
    for key in ("defaults", "hydra"):  # Hydra's, not config
        base.pop(key)
    groups = {"strategy": "gs", "dataset": "nerf", "initialization": INIT[g.init], "render": "3dgrt"}
    upstream = OmegaConf.merge(base, {k: OmegaConf.load(UPSTREAM_DIR / k / f"{v}.yaml") for k, v in groups.items()})

    initialization = {
        "container": {"num_gaussians": g.count},
        "points": {"fused_point_cloud_path": str(scene_dir(conf) / "points3d.ply")},
        "hull": {},
    }[g.init]
    optimize = {f"optimize_{name}": key in g.optimize for key, names in OPTIMIZE.items() for name in names}
    vitro_sets = {
        "path": str(conf.out if g.init == "hull" else scene_dir(conf)),  # where upstream finds point_cloud.ply
        "experiment_name": "",
        "val_frequency": 999999,  # VITRO evaluates at the checkpoints instead
        "test_last": False,
        "n_iterations": t.steps,
        "checkpoint": {"iterations": list(t.checkpoints)},
        "loss": {"lambda_l1": t.photo_loss.l1, "lambda_ssim": t.photo_loss.ssim},
        "initialization": initialization,
        "model": {
            "background": {"name": "skip-background", "color": None},  # the renderer composites the background
            "progressive_training": {"max_n_features": g.sh_degree, "increase_frequency": g.sh_degree_every},
            **optimize,
        },
        "render": {"particle_radiance_sph_degree": g.sh_degree},
        "optimizer": {
            "params": {
                "positions": {"lr": g.lr.position},
                "rotation": {"lr": g.lr.rotation},
                "scale": {"lr": g.lr.scale},
                "density": {"lr": g.lr.opacity},
                "features_albedo": {"lr": g.lr.color},
            }
        },
        "scheduler": {"positions": {"max_steps": t.steps, "lr_final": g.lr.position_final}},
        "strategy": {
            "densify": {
                "start_iteration": g.densify.start,
                "end_iteration": g.densify.stop,
                "frequency": g.densify.every,
                "clone_grad_threshold": g.densify.grad,
                "split_grad_threshold": g.densify.grad,
            },
            "prune": {
                "start_iteration": g.prune.start,
                "end_iteration": g.prune.stop,
                "frequency": g.prune.every,
                "density_threshold": g.prune.opacity,
            },
            "reset_density": {
                "end_iteration": g.opacity_reset.stop,
                "frequency": g.opacity_reset.every,
                "new_max_density": g.opacity_reset.value,
            },
        },
    }
    return OmegaConf.merge(upstream, vitro_sets, conf)


OLD_KEYS = {"scene", "out", "seed", "train_split", "optics", "prior", "refidu", "eval"}  # VITRO's keys in vitro/1


def from_upstream(upstream: DictConfig) -> DictConfig:
    """VITRO's config inside the result of `to_upstream`."""
    return OmegaConf.masked_copy(upstream, list(KEYS))


def rename_scene(scene: str | None) -> str | None:
    """The scene name of a checkpoint made before the data folders were renamed (lab, lab_clean, reneus_real and
    reneus_overlay), in today's."""
    if scene is None:
        return None
    head, _, rest = scene.partition("/")
    if head == "lab_clean":
        return f"controlled/{rest}/clean"
    return f"{ {'lab': 'controlled', 'reneus_real': 'wild_reneus', 'reneus_overlay': 'wild_reneus'}.get(head, head) }/{rest}"


def upgrade(old: dict) -> DictConfig:
    """The config of a checkpoint saved before this config existed (format vitro/1: upstream's keys plus optics,
    prior, refidu and eval), in today's keys."""
    o = OmegaConf.create(old)
    s, m, lr, optics, prior = o.strategy, o.model, o.optimizer.params, o.optics, o.prior
    if o.initialization.method != "random":
        recipe = "pgt" if o.initialization.method == "fused_point_cloud" else "rvh_color"
    elif optics.ior == 1.0 and not optics.medium:
        recipe = "3dgrt"
    else:
        recipe = "full" if o.refidu.steps else "rvh" if prior.hull_weight > 0 else "system"
    return OmegaConf.merge(
        load_config([]),
        {
            "data": str(Path(o.scene).parents[1]) if o.scene else None,  # None in a portable checkpoint
            "scene": rename_scene(str(Path(*Path(o.scene).parts[-2:]))) if o.scene else None,  # category/scene, as in vitro/2
            "recipe": recipe,
            "out": o.out,
            "seed": o.seed,
            "train": {
                "steps": o.n_iterations,
                "split": o.train_split,
                "checkpoints": list(o.checkpoint.iterations),
                "photo_loss": {"l1": o.loss.lambda_l1, "ssim": o.loss.lambda_ssim},
            },
            "gaussians": {
                "init": {v: k for k, v in INIT.items()}[o.initialization.method],
                "count": o.initialization.get("num_gaussians", 100000),
                "sh_degree": m.progressive_training.max_n_features,
                "sh_degree_every": m.progressive_training.increase_frequency,
                "optimize": [key for key, names in OPTIMIZE.items() if m[f"optimize_{names[0]}"]],
                "lr": {
                    "position": lr.positions.lr,
                    "position_final": o.scheduler.positions.lr_final,
                    "rotation": lr.rotation.lr,
                    "scale": lr.scale.lr,
                    "opacity": lr.density.lr,
                    "color": lr.features_albedo.lr,
                },
                "densify": {
                    "start": s.densify.start_iteration,
                    "stop": s.densify.end_iteration,
                    "every": s.densify.frequency,
                    "grad": s.densify.clone_grad_threshold,
                },
                "prune": {
                    "start": s.prune.start_iteration,
                    "stop": s.prune.end_iteration,
                    "every": s.prune.frequency,
                    "opacity": s.prune.density_threshold,
                },
                "opacity_reset": {
                    "stop": s.reset_density.end_iteration,
                    "every": s.reset_density.frequency,
                    "value": s.reset_density.new_max_density,
                },
            },
            "medium": {"enabled": optics.medium},
            "refraction": {
                "ior": "scene" if optics.ior is None else optics.ior,
                "learn_ior": optics.learn_ior,
                "reflection": optics.front_reflection,
                "total_internal_reflection": optics.tir,
            },
            "hull": {
                "path": "scene" if prior.hull is None else prior.hull,
                "margin": "scene" if prior.hull_margin is None else prior.hull_margin,
                "weight": prior.hull_weight,
                "warmup": list(prior.ramp),
            },
            "refidu": {
                "rounds": list(o.refidu.steps),
                "views": o.refidu.cameras,
                "ref_photos": o.refidu.references,
                "keep_inside": o.refidu.inside,
                "mask_weight": prior.mask_weight,
                "color_weight": prior.color_weight,
                "warmup": list(prior.ramp),
            },
            "output": {"video": False},  # vitro/1 carries eval.video=true: a re-render does not redo the videos
        },
    )


def lost_in_upgrade(old: dict) -> list[str]:
    """The upstream keys of a vitro/1 config that `upgrade` does not carry over (different once rebuilt), apart
    from the paths."""

    def flat(tree, prefix=""):
        out = {}
        for key, value in tree.items():
            out |= flat(value, f"{prefix}{key}.") if isinstance(value, dict) else {prefix + key: value}
        return out

    conf = upgrade(old)
    if conf.scene is None:  # a portable checkpoint: any scene will do, the paths are not compared
        conf.data, conf.scene = ".", "portable"
    rebuilt = flat(OmegaConf.to_container(to_upstream(conf), resolve=True))
    stored = flat({k: v for k, v in old.items() if k not in OLD_KEYS})
    return sorted(k for k in stored if rebuilt.get(k) != stored[k] and not k.endswith("path"))


def validate(conf: DictConfig, scene: Scene) -> None:
    """Raise ValueError naming the key for a config that would fail later in the run, and check what the run will
    need from the system (ffmpeg, Ref-IDU packages and weights). Without ffmpeg the video is switched off."""
    from vitro.priors import resolve_hull  # here: importing vitro.priors loads upstream's tracer

    def fail(key: str, message: str):
        raise ValueError(f"{key}: {message}")

    if not scene.container.exists():
        fail("scene", CONTAINER_MISSING.format(root=scene.root))
    if conf.train.split not in scene.splits:
        fail("train.split", f"the scene has no split {conf.train.split!r}, only {sorted(scene.splits)}")
    if conf.gaussians.init not in INIT:
        fail("gaussians.init", f"unknown {conf.gaussians.init!r}, choose from {list(INIT)}")
    if unknown := set(conf.gaussians.optimize) - OPTIMIZE.keys():
        fail("gaussians.optimize", f"unknown {sorted(unknown)}, choose from {list(OPTIMIZE)}")
    ior = conf.refraction.ior
    if ior != "scene" and (isinstance(ior, str) or ior <= 0):
        fail("refraction.ior", "must be `scene` or a positive number")
    has_hull = (hull := resolve_hull(conf, scene)) is not None and hull[0].exists()
    no_hull = f"needs a hull: run tools/carve_hull.py {scene.root} or set hull.path"
    if conf.hull.weight > 0 and not has_hull:
        fail("hull.weight", no_hull)
    steps = conf.train.steps
    if late := [s for s in conf.refidu.rounds if s > steps]:
        fail("refidu.rounds", f"steps {late} come after train.steps={steps}")
    if conf.hull.weight > 0 and conf.hull.warmup[0] >= steps:
        fail("hull.warmup", f"starts at or after train.steps={steps}: the hull loss would stay 0")
    if conf.refidu.rounds:
        if not has_hull:
            fail("refidu.rounds", no_hull)
        if conf.refidu.mask_weight == 0:
            fail("refidu.rounds", "needs refidu.mask_weight > 0, or the repaired silhouettes are never used")
        if not (scene.object_prompt and scene.container_prompt):
            fail("refidu.rounds", "needs prompts.object and prompts.container in scene.json")

    if conf.output.video and "video" in scene.splits and shutil.which("ffmpeg") is None:
        warnings.warn("ffmpeg not found: the video is not rendered (output.video=false)", stacklevel=2)
        conf.output.video = False
    if conf.refidu.rounds:
        _check_idu_install()


def _check_idu_install() -> None:
    """Ref-IDU runs FLUX.2 and SAM3 in the middle of training: make sure both are there before it starts."""
    for package in ("diffusers", "sam3"):
        if importlib.util.find_spec(package) is None:
            raise RuntimeError(f"Ref-IDU needs the package {package}: run bash install.sh --idu")
    from huggingface_hub import snapshot_download

    for repo in IDU_MODELS:
        try:
            snapshot_download(repo, local_files_only=True)
        except Exception as error:
            raise RuntimeError(
                f"Ref-IDU needs the weights of {repo}: accept its licence on huggingface.co, then run "
                f"`hf download {repo}` ({error})"
            ) from error


def seed_everything(seed: int | None) -> None:
    """Seed python, numpy and torch on every device. None leaves them unseeded."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
