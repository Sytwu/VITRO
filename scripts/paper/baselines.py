"""What another method needs to be scored on our data the way VITRO is.

    python scripts/paper/baselines.py pgt-cameras CONTROLLED_SCENE CLEAN_SCENE ALIGN_JSON OUT
    python scripts/paper/baselines.py container-masks SCENE OUT

pgt-cameras: OUT becomes a scene that links every file of LAB_SCENE but has the clean capture's test views (the
object without the container) as its test split, moved into the frame of a run that scripts/paper/pseudo_gt.py
aligned to the pseudo ground truth. ALIGN_JSON is that run's metrics.json (x_gt = R x_run + t), so each pose M
becomes A^-1 M. A method renders its object on black at OUT's test views, to compare with the clean photographs.

container-masks: OUT/<name>.png is the container's silhouette at each test camera, for scenes whose test frames
have no masks/matte. The triangles of container.ply are drawn at 4x the size and averaged down, and pixels covered
by half or more are in. It is the region evaluation traces for VITRO, up to pixels on the edge.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from vitro import HelpFormatter
from vitro.cameras import project
from vitro.scene import load_scene, save_scene, write_mask

SUPERSAMPLE = 4


def pgt_cameras(controlled: Path, clean: Path, align_json: Path, out: Path) -> None:
    align = json.loads(align_json.read_text())
    a = np.eye(4)
    a[:3, :3], a[:3, 3] = align["rotation"], align["translation"]
    to_run = np.linalg.inv(a)
    data = json.loads((controlled / "scene.json").read_text())
    clean_data = json.loads((clean / "scene.json").read_text())
    clean_test = clean_data["splits"]["test"]
    names = {f["name"] for split in data["splits"].values() for f in split["frames"]}
    if clash := names & {f["name"] for f in clean_test["frames"]}:
        raise SystemExit(f"frame names in both captures: {sorted(clash)[:5]}")

    out.mkdir(parents=True, exist_ok=True)
    for entry in controlled.iterdir():
        if entry.name not in ("scene.json", "images", "clean") and not (out / entry.name).exists():
            (out / entry.name).symlink_to(entry.resolve())
    (out / "images").mkdir(exist_ok=True)
    sources = [(controlled, f["name"]) for split in data["splits"].values() for f in split["frames"]]
    for root, name in sources + [(clean, f["name"]) for f in clean_test["frames"]]:
        image, link = root / "images" / f"{name}.png", out / "images" / f"{name}.png"
        if image.exists() and not link.exists():
            link.symlink_to(image.resolve())

    test = {
        "frames": [{"name": f["name"], "c2w": (to_run @ np.array(f["c2w"])).tolist()} for f in clean_test["frames"]]
    }
    camera = clean_test.get("camera", clean_data["camera"])
    if camera != data["camera"]:
        test["camera"] = camera
    data["splits"]["test"] = test
    save_scene(data, out)
    load_scene(out)
    print(f"{out}: {len(test['frames'])} clean test views in the frame of the run")


def silhouette(vertices: np.ndarray, faces: np.ndarray, camera, c2w) -> np.ndarray:
    """(H, W) bool: the pixels a closed mesh covers by half or more."""
    x, y, in_front = project(camera, c2w, vertices)
    if not in_front.all():
        raise SystemExit("a container vertex is behind the camera (camera inside the container?)")
    image = Image.new("L", (camera.width * SUPERSAMPLE, camera.height * SUPERSAMPLE), 0)
    draw = ImageDraw.Draw(image)
    for face in faces:
        draw.polygon([(x[i] * SUPERSAMPLE, y[i] * SUPERSAMPLE) for i in face], fill=255)
    return np.asarray(image.resize((camera.width, camera.height), Image.BOX)) >= 128


def container_masks(scene_dir: Path, out: Path) -> None:
    scene = load_scene(scene_dir)
    mesh = trimesh.load(scene.container, force="mesh")
    test = scene.splits["test"]
    out.mkdir(parents=True, exist_ok=True)
    for frame in test.frames:
        mask = silhouette(np.asarray(mesh.vertices), np.asarray(mesh.faces), test.camera, frame.c2w)
        write_mask(out / f"{frame.name}.png", mask)
        print(frame.name, f"{mask.mean():.3f} of the image")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    cameras = commands.add_parser("pgt-cameras", help="clean test views in the frame of an aligned run")
    for name in ("controlled_scene", "clean_scene", "align_json", "out"):
        cameras.add_argument(name, type=Path)
    masks = commands.add_parser("container-masks", help="container silhouettes of the test views")
    masks.add_argument("scene", type=Path)
    masks.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "pgt-cameras":
        pgt_cameras(args.controlled_scene, args.clean_scene, args.align_json, args.out)
    else:
        container_masks(args.scene, args.out)


if __name__ == "__main__":
    main()
