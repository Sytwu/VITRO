"""Converts the real scenes of the ReNeuS release (https://github.com/hirotong/ReNeuS) into vitro scenes.

    python tools/reneus_to_scene.py <release>/real data/wild_reneus

converts every sample of <release>/real that has an overlay in <wild_reneus>/<sample>, into that same folder.
--only picks samples. A sample converted before is skipped. What the release has that a vitro scene does not:

    poses        they look down +z, ours down -z
    focal        the one of sparse/cameras.bin
    centre       the principal point is off the image's centre: the images are padded with black until it is the
                 centre, and masks/valid marks the padding as not to be trained on or scored
    alpha        the container's matte: kept for the test frames as masks/matte (evaluation's container region)
    container    bbox.obj, the release's box, with IOR 1.45: the default of the official ReNeuS code, used for all methods
                 on these scenes
    background   the median colour outside the container

An overlay (data/wild_reneus/<sample>/ of `bash download.sh wild_reneus`) carries what the paper's runs used on top:
its files (container.ply, hull_train.ply, masks/object/) are copied over the scene, and its overlay.json, a partial
scene.json, is merged into it. The synthetic scenes of the release are not supported.
"""

import argparse
import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from tqdm import tqdm

from vitro import HelpFormatter
from vitro.cameras import project
from vitro.scene import load_scene, read_mask, save_scene, update_scene

SPLITS = {"train": "train", "valid": "val", "test": "test"}  # the release's name -> ours
IOR = 1.45
CONTAINER_PROMPT = "clear resin block"
NEEDED = ("sparse/cameras.bin", "bbox.obj", "train", "test", "transforms_train.json", "transforms_test.json")
COLMAP_PARAMETERS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}  # camera model -> number of parameters


def check_release(sample: Path) -> None:
    """Exit naming what a release sample lacks."""
    if (sample / "withbox").is_dir():
        raise SystemExit(f"{sample} is a synthetic ReNeuS scene: only the real ones are supported")
    missing = [name for name in NEEDED if not (sample / name).exists()]
    if missing:
        raise SystemExit(f"{sample} is not a real scene of the ReNeuS release: it has no {', '.join(missing)}")


def colmap_camera(path: Path) -> tuple:
    """width, height, fx, cx, cy of the first camera of a COLMAP cameras.bin."""
    with open(path, "rb") as f:
        f.read(8)  # number of cameras
        _, model, width, height = struct.unpack("<iiQQ", f.read(24))
        p = struct.unpack(f"<{COLMAP_PARAMETERS[model]}d", f.read(8 * COLMAP_PARAMETERS[model]))
    return (width, height, p[0], p[1], p[2]) if len(p) == 3 else (width, height, p[0], p[2], p[3])


def convert(sample: Path, out: Path) -> None:
    width, height, focal, cx, cy = colmap_camera(sample / "sparse" / "cameras.bin")
    # pad the side the principal point leans to, until it is the centre
    left, right = max(0, round(width - 2 * cx)), max(0, round(2 * cx - width))
    top, bottom = max(0, round(height - 2 * cy)), max(0, round(2 * cy - height))
    padded = any((left, right, top, bottom))
    rows, columns = height + top + bottom, width + left + right  # of the padded images
    for directory in ("images", "masks/valid", "masks/matte"):
        (out / directory).mkdir(parents=True, exist_ok=True)

    splits, outside = {}, {}
    for release_split, split in SPLITS.items():
        if not (sample / f"transforms_{release_split}.json").exists():
            continue
        meta = json.loads((sample / f"transforms_{release_split}.json").read_text())
        frames = []
        for frame in tqdm(meta["frames"], desc=f"{sample.name} {split}"):
            name = Path(frame["file_path"]).stem
            image = np.array(Image.open(sample / release_split / f"{name}.png").convert("RGBA"))
            if image.shape[:2] != (height, width):
                raise SystemExit(f"{sample / release_split / name}.png is not {width} x {height} like cameras.bin")
            image = np.pad(image, ((top, bottom), (left, right), (0, 0)))
            valid = np.zeros(image.shape[:2], np.uint8)
            valid[top : top + height, left : left + width] = 255
            Image.fromarray(image[..., :3]).save(out / "images" / f"{name}.png")
            if padded:
                Image.fromarray(valid).save(out / "masks" / "valid" / f"{name}.png")
            if split == "test":
                Image.fromarray(image[..., 3]).save(out / "masks" / "matte" / f"{name}.png")
            if split == "train":
                outside[name] = np.median(image[..., :3][(image[..., 3] < 128) & (valid > 0)], axis=0)
            c2w = np.array(frame["transform_matrix"], dtype=np.float64)
            c2w[:, 1:3] *= -1
            frames.append({"name": name, "c2w": c2w.tolist()})
        splits[split] = {"frames": frames}

    # the focal length through camera_angle_x, as the NeRF loader computes it, so that both agree to the bit
    fx = 0.5 * columns / math.tan(0.5 * (2 * math.atan(0.5 * columns / focal)))
    # the backdrop's colour: the median outside the container, over the first five training photos
    colour = np.mean([outside[name] for name in sorted(outside)[:5]], axis=0) / 255
    trimesh.load(sample / "bbox.obj", force="mesh", process=False).export(out / "container.ply")
    save_scene(
        {
            "name": sample.name,
            "camera": {"width": columns, "height": rows, "fx": fx, "fy": fx, "cx": columns / 2, "cy": rows / 2},
            "splits": splits,
            "container_shape": "mesh",
            "ior": IOR,
            "background_color": colour.round(4).tolist(),
            "prompts": {"container": CONTAINER_PROMPT},
        },
        out,
    )


def apply_overlay(overlay: Path, out: Path) -> None:
    for entry in sorted(overlay.iterdir()):
        if entry.name == "overlay.json":
            continue
        if entry.is_dir():
            shutil.copytree(entry, out / entry.name, dirs_exist_ok=True)
        else:
            shutil.copy(entry, out / entry.name)
    if (overlay / "overlay.json").exists():
        update_scene(out, json.loads((overlay / "overlay.json").read_text()))


def outline_error(scene) -> float:
    """How far, in pixels, the container's outline seen through the test cameras lies from the matte's."""
    vertices = np.asarray(trimesh.load(scene.container, force="mesh", process=False).vertices)
    errors = []
    for frame in scene.splits["test"].frames[:3]:
        ys, xs = np.nonzero(read_mask(scene.mask("matte", frame.name)))
        u, v, _ = project(scene.camera, frame.c2w, vertices)
        errors.append(np.abs([u.min() - xs.min(), u.max() - xs.max(), v.min() - ys.min(), v.max() - ys.max()]).mean())
    return float(np.mean(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("release", type=Path, help="the real/ directory of the ReNeuS release")
    parser.add_argument("out_root", type=Path, help="the wild_reneus directory: its <sample>/ folders hold the overlays and receive the scenes")
    parser.add_argument("--only", nargs="+", metavar="SAMPLE", help="the samples to convert, e.g. sample04")
    args = parser.parse_args()

    if (args.release / "sparse").is_dir():  # one sample given
        samples = [args.release]
    else:
        samples = [args.release / name for name in args.only] if args.only else sorted(args.release.iterdir())
        samples = [sample for sample in samples if sample.is_dir() or args.only]
    missing = [sample.name for sample in samples if not (args.out_root / sample.name).is_dir()]
    if args.only and missing:
        raise SystemExit(f"No overlay in {args.out_root} for {', '.join(missing)}: bash download.sh wild_reneus")
    samples = [sample for sample in samples if sample.name not in missing]
    if not samples:
        raise SystemExit(f"Nothing to convert in {args.release}")
    for sample in samples:
        check_release(sample)

    for sample in samples:
        out = args.out_root / sample.name
        if (out / "scene.json").exists():
            print(f"{out}: converted before, skipped")
            continue
        work = args.out_root / f".{sample.name}.tmp"  # renamed once complete
        shutil.rmtree(work, ignore_errors=True)
        convert(sample, work)
        apply_overlay(out, work)
        scene = load_scene(work)
        error = outline_error(scene)
        # into the overlay's folder, scene.json last: it marks the sample as converted
        shutil.copytree(work, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("scene.json"))
        shutil.copy(work / "scene.json", out / "scene.json")
        shutil.rmtree(work)
        print(f"{out}: the container's outline is {error:.1f} px off the test mattes on average")


if __name__ == "__main__":
    main()
