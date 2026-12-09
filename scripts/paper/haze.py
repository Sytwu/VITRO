"""Haze of a reconstruction: how half-transparent its object looks from directions around it.

    python scripts/paper/haze.py CKPT [--hull PATH] [--grid held|candidate] [--out DIR]

The object Gaussians are rendered with straight rays on grey from each direction of the grid, by the Ref-IDU rig
framed on --hull (default: the run's hull prior if it used one, else the scene's hull_<train.split>.ply). `held` are
the directions Ref-IDU never repairs (the paper's haze), `candidate` the ones it picks from. Writes
<out>/haze.json (one value per direction) and <out>/<i>/opacity.png, default out <ckpt dir>/haze_<grid>.
"""

import argparse
import json
from pathlib import Path

from vitro import HelpFormatter, refidu
from vitro.cleanup import object_gaussians
from vitro.model import load_model
from vitro.priors import resolve_hull


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("--hull", type=Path, help="the hull that frames the views")
    parser.add_argument("--grid", choices=("held", "candidate"), default="held")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scene", help="the scene, if it is no longer where the checkpoint was trained")
    args = parser.parse_args()

    model, conf, scene = load_model(args.ckpt, scene=args.scene)
    hull = args.hull
    if hull is None:
        prior = resolve_hull(conf, scene) if conf.hull.weight > 0 else None
        hull = prior[0] if prior else scene.splits[conf.train.split].hull
    if hull is None:
        raise SystemExit(f"{scene.root} has no hull_{conf.train.split}.ply: pass --hull")
    out = args.out or args.ckpt.parent / f"haze_{args.grid}"
    keep = object_gaussians(model)
    directions = refidu.HELD if args.grid == "held" else refidu.GRID
    scores = refidu.haze_views(model, keep, scene, hull, directions, split=conf.train.split, save_dir=out)
    (out / "haze.json").write_text(json.dumps(scores))
    print(f"{args.ckpt}: mean haze {sum(scores) / len(scores):.4f} over {len(scores)} views ({hull})")


if __name__ == "__main__":
    main()
