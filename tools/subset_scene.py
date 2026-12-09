"""Adds a split of fewer training photos to a scene: the blurred ones left out, and of the rest `--views` spread as
evenly as can be around the container.

    python tools/subset_scene.py <scene> --views 60                 writes the split train_60
    python tools/subset_scene.py <scene> --views 60 --above 0       only views from above the container's centre

The new split shares the photos, names and poses of the one it is taken from, and every split is still scored on the
same test photos. Train on it with `train.split=train_60`, after `tools/carve_hull.py <scene> --split train_60` if
the recipe uses the hull.

A photo is blurred if its sharpness, the variance of its Laplacian, is under `--blur` times the median of the split's.
Of those left, the views are picked one at a time, each the one whose direction from the container is the farthest
from all the directions already picked.
"""

import argparse

import cv2
import numpy as np
import trimesh

from vitro import HelpFormatter
from vitro.cameras import scene_up
from vitro.scene import load_scene, update_scene


def sharpness(path) -> float:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, (1000, 1000 * image.shape[0] // image.shape[1]), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def spread(directions: np.ndarray, k: int) -> list:
    """Indices of k of the unit directions, each picked the farthest from those picked before, from the first."""
    picked, nearest = [0], directions @ directions[0]
    while len(picked) < min(k, len(directions)):
        picked.append(int(np.argmin(nearest)))
        nearest = np.maximum(nearest, directions @ directions[picked[-1]])
    return sorted(picked)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("scene", help="directory of the scene")
    parser.add_argument("--views", type=int, required=True, help="training photos to keep")
    parser.add_argument("--from", dest="source", default="train", help="the split to pick from")
    parser.add_argument("--name", help="of the new split (default: <from>_<views>)")
    parser.add_argument("--above", type=float, help="keep only views at least this many degrees above the container")
    parser.add_argument(
        "--blur", type=float, default=0.5, help="sharpness, relative to the median, below which a photo is left out"
    )
    args = parser.parse_args()

    scene = load_scene(args.scene)
    name = args.name or f"{args.source}_{args.views}"
    if name in scene.splits:
        raise SystemExit(f"{scene.root} has a split {name} already: choose another --name")
    if args.source not in scene.splits:
        raise SystemExit(f"{scene.root} has no split {args.source}: it has {', '.join(scene.splits)}")
    frames = sorted(scene.splits[args.source].frames, key=lambda frame: frame.name)
    sharp = np.array([sharpness(frame.image) for frame in frames])
    keep = np.flatnonzero(sharp >= args.blur * np.median(sharp))
    c2ws = np.array([frame.c2w for frame in frames])
    eyes = c2ws[:, :3, 3] - trimesh.load(scene.container, force="mesh", process=False).bounds.mean(0)
    eyes /= np.linalg.norm(eyes, axis=1, keepdims=True)
    if args.above is not None:
        keep = keep[np.degrees(np.arcsin(eyes[keep] @ scene_up(c2ws))) >= args.above]
    if not len(keep):
        raise SystemExit("No photo is left to pick from: lower --above or --blur")
    keep = keep[spread(eyes[keep], args.views)]

    update_scene(
        scene.root,
        {
            "splits": {
                name: {"frames": [{"name": frames[i].name, "c2w": np.asarray(frames[i].c2w).tolist()} for i in keep]}
            }
        },
    )
    blurred = ", ".join(frames[i].name for i in np.flatnonzero(sharp < args.blur * np.median(sharp)))
    print(f"{scene.root}: split {name} of {len(keep)} of {len(frames)} photos, blurred: {blurred or 'none'}")


if __name__ == "__main__":
    main()
