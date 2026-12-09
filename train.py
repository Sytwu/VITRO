"""Train VITRO on a scene.

    python train.py [scene=<path in data/>] [recipe=system|rvh|full|3dgrt|pgt|rvh_color] [key=value ...] [--print]

    system     the refraction model alone (the default)
    rvh        + the hull prior: no Gaussians in the container outside the refracted visual hull
    full       + Ref-IDU: FLUX.2 repairs hazy views of the object, SAM3 turns them into silhouettes
    3dgrt      plain 3DGRT, the baseline
    pgt        3DGRT of a capture without container (pseudo ground truth of controlled/SCENE/clean)
    rvh_color  Gaussians fixed on the hull, only their colours trained (a baseline, scripts/paper/rvh_color.py)

Keys are those of vitro/configs/vitro.yaml, e.g. train.steps=10000 or hull.weight=0.1. --print prints the merged
config and exits. The run goes to `out` (runs/<scene>/<recipe>): config.yaml, ckpt.pt, metrics.json, report.html,
renders/, history/ and tensorboard/. Training always starts from scratch, and never into an `out` that holds a
trained model.
"""

import sys
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from vitro import tracer
from vitro.config import load_config, scene_dir, seed_everything, to_upstream, validate
from vitro.metrics import Scores
from vitro.scene import load_scene
from vitro.trainer import VitroTrainer


def main(argv: list[str]) -> None:
    if {"-h", "--help"} & set(argv):
        print(__doc__)
        return
    try:
        conf = load_config([a for a in argv if a != "--print"])
        if "--print" in argv:
            print(OmegaConf.to_yaml(conf, resolve=True), end="")
            return
        # the checkpoint stores these: independent of the cwd
        conf.out = str(Path(conf.out).resolve())
        conf.data = str(Path(conf.data).resolve())
        if conf.hull.path != "scene":
            conf.hull.path = str(Path(conf.hull.path).resolve())
        validate(conf, load_scene(scene_dir(conf)))
    except (ValueError, FileNotFoundError, OmegaConfBaseException) as error:
        raise SystemExit(f"train.py: {error}") from None
    if (Path(conf.out) / "ckpt.pt").exists():
        raise SystemExit(f"{conf.out} already holds a trained model (ckpt.pt): choose another out=")
    Scores("cuda")  # fetches the LPIPS weights now rather than at the first checkpoint
    seed_everything(conf.seed)
    upstream = to_upstream(conf)
    tracer.build(upstream)
    VitroTrainer(upstream).run_training()


if __name__ == "__main__":
    main(sys.argv[1:])
