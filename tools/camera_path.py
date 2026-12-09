"""Makes the cameras of a scene's video: the split `video` of scene.json, which evaluation renders into a video.

    python tools/camera_path.py <scene> --mode spiral

    arc          one turn around the container at the training cameras' median elevation
    spiral       turns around the container while the elevation rises and falls between LOW and HIGH
    interpolate  from one training camera to the nearest next, never looking from where no photo did

`arc` and `spiral` circle the container at the training cameras' mean distance (times --radius), about the scene's
up (the direction the training cameras hold up). Elevations are in degrees. The default spiral stays between the
10th and 90th percentile of the training cameras'. All three paths end where they start. `--fit SIZE` aims every
camera at the container and gives the video its own square SIZE-pixel camera, framing the container's bounding
sphere (grown by --margin) in the closest view, so that every method is framed alike.
"""

import argparse

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation, Slerp

from vitro import HelpFormatter
from vitro.cameras import angles, look_at, scene_axes, unit
from vitro.scene import load_scene, update_scene


def through(c2ws: np.ndarray, n: int) -> list:
    """n poses along the closed path through the given ones: positions linearly, rotations by slerp."""
    # the photos come in no particular order: from each camera, go on to the nearest one not visited yet
    order, left = [0], set(range(1, len(c2ws)))
    while left:
        order.append(min(left, key=lambda i: np.linalg.norm(c2ws[i, :3, 3] - c2ws[order[-1], :3, 3])))
        left.remove(order[-1])
    c2ws = c2ws[order + order[:1]]
    at = np.arange(n) / n * (len(c2ws) - 1)
    rotations = Slerp(np.arange(len(c2ws)), Rotation.from_matrix(c2ws[:, :3, :3]))(at).as_matrix()
    positions = np.stack([np.interp(at, np.arange(len(c2ws)), c2ws[:, i, 3]) for i in range(3)], axis=1)
    path = np.tile(np.eye(4), (n, 1, 1))
    path[:, :3, :3], path[:, :3, 3] = rotations, positions
    return list(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("scene", help="directory of the scene")
    parser.add_argument(
        "--mode", choices=["arc", "spiral", "interpolate"], default="spiral", help="the path, see above"
    )
    parser.add_argument("--frames", type=int, default=400, help="cameras of the video (13 s at 30 fps, as datagen)")
    parser.add_argument("--radius", type=float, default=1.0, help="distance, relative to the training cameras'")
    parser.add_argument("--elevation", type=float, nargs=2, metavar=("LOW", "HIGH"), help="of spiral, in degrees")
    parser.add_argument("--turns", type=float, default=2.0, help="turns of spiral")
    parser.add_argument("--fit", type=int, metavar="SIZE", help="square SIZE-pixel views framing the container")
    parser.add_argument("--margin", type=float, default=1.1, help="of --fit: the container's sphere grown by this")
    parser.add_argument("--force", action="store_true", help="replace the scene's video split")
    args = parser.parse_args()

    scene = load_scene(args.scene)
    if "video" in scene.splits and not args.force:
        raise SystemExit(f"{scene.root} has a video split: pass --force to replace it")
    c2ws = np.array([frame.c2w for frame in sorted(scene.splits["train"].frames, key=lambda f: f.name)])
    vertices = trimesh.load(scene.container, force="mesh", process=False).vertices
    centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2

    if args.mode == "interpolate":
        path = through(c2ws, args.frames)
    else:
        axes = scene_axes(c2ws)
        offsets = c2ws[:, :3, 3] - centre
        distance = np.linalg.norm(offsets, axis=1)
        elevations = np.array([angles(axes.T @ offset)[0] for offset in offsets / distance[:, None]])
        t = np.arange(args.frames) / args.frames
        if args.mode == "arc":
            elevation, azimuth = np.full_like(t, np.median(elevations)), 360 * t
        else:
            low, high = args.elevation or np.percentile(elevations, [10, 90])
            elevation, azimuth = low + (high - low) * (0.5 + 0.5 * np.sin(2 * np.pi * t)), 360 * args.turns * t
        radius = args.radius * distance.mean()
        path = [look_at(centre + radius * axes @ unit(e, a), centre, axes[:, 2]) for e, a in zip(elevation, azimuth)]

    camera = None
    if args.fit:
        sphere = np.linalg.norm(vertices - centre, axis=1).max() * args.margin
        path = [look_at(c2w[:3, 3], centre, c2w[:3, 1]) for c2w in path]
        closest = min(np.linalg.norm(c2w[:3, 3] - centre) for c2w in path)
        focal = args.fit / 2 / np.tan(np.arcsin(min(sphere / closest, 0.99)))
        camera = {"width": args.fit, "height": args.fit, "fx": focal, "fy": focal}
        camera |= {"cx": args.fit / 2, "cy": args.fit / 2}
    frames = [{"name": f"video_{i:04d}", "c2w": c2w.tolist()} for i, c2w in enumerate(path)]
    update_scene(scene.root, {"splits": {"video": {"frames": frames, "camera": camera}}})  # None: the scene's camera
    print(f"{scene.root}: {len(path)} video cameras ({args.mode})")


if __name__ == "__main__":
    main()
