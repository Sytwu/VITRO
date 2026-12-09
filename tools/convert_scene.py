"""Convert a pre-release NeRF-style scene (transforms_<split>.json + refraction.json) into a vitro-scene/1 directory.

    python tools/convert_scene.py OLD_DIR NEW_DIR [--split train_60=sub/transforms_train.json] [--hull train=h.ply:0.02]

Every transforms_<split>.json becomes a split (transforms_video.json the camera-only split `video`). Images are
written as RGB PNG (alpha dropped) and checked pixel by pixel. The alpha of a test image becomes its container matte,
`<image>_mask.png` its valid-pixel mask, sam/obj/<name>.png the object mask of a training frame.
"""

import argparse
import json
import math
import shutil
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from vitro import HelpFormatter
from vitro.priors import DEFAULT_MARGIN
from vitro.scene import load_scene, save_scene

OLD_CONTAINER_PROMPT = "clear resin block"  # the default of pre-release scenes


def parse_hull(text: str) -> tuple[str, Path, float | None]:
    """SPLIT=PATH[:MARGIN] -> (split, path, margin or None)."""
    split, _, path = text.partition("=")
    head, _, tail = path.rpartition(":")
    try:
        return split, Path(head), float(tail)
    except ValueError:
        return split, Path(path), None


def hull_margin(path: Path, margin: float | None) -> float:
    """The given margin, else the one carve_hull measured next to the hull, else DEFAULT_MARGIN."""
    if margin is not None:
        return margin
    refine = path.parent / "hull_refine.json"
    return json.loads(refine.read_text())["margin"] if refine.exists() else DEFAULT_MARGIN


def read_split(path: Path) -> tuple[dict, list[tuple[str, list, Path]]]:
    """A transforms json: its header and its frames as (name, c2w, image path), in file order."""
    meta = json.loads(path.read_text())
    frames = []
    for frame in meta["frames"]:
        image = path.parent / frame["file_path"]
        if not image.exists():
            image = image.with_name(image.name + ".png")
        frames.append((Path(frame["file_path"]).stem, frame["transform_matrix"], image))
    return meta, frames


def same_pixels(a, b) -> bool:
    return np.array_equal(np.asarray(Image.open(a))[..., :3], np.asarray(Image.open(b))[..., :3])


def write_frames(splits: dict, new: Path, masks: Path, put, link: bool) -> None:
    """Write the images of every split once by frame name, with their valid, matte and object masks. `put` copies
    or links (`link`) a file into the new scene."""
    written = {}  # frame name -> source image
    for split, (_, frames) in splits.items():
        for name, _, image in frames:
            if name in written:
                if image.resolve() != written[name].resolve() and not same_pixels(image, written[name]):
                    raise SystemExit(f"two different images named {name}: {image} and {written[name]}")
                continue
            written[name] = image
            source = Image.open(image)
            if source.mode not in ("RGB", "RGBA"):
                raise SystemExit(f"{image}: mode {source.mode}, expected 8-bit RGB or RGBA")
            pixels = np.asarray(source)
            if link:
                put(image, f"images/{name}.png")
            else:
                (new / "images").mkdir(exist_ok=True)
                (new / "images" / f"{name}.png").unlink(missing_ok=True)
                source.convert("RGB").save(new / "images" / f"{name}.png")
                if not np.array_equal(np.asarray(Image.open(new / "images" / f"{name}.png")), pixels[..., :3]):
                    raise SystemExit(f"{image} did not survive the copy pixel for pixel")
            if (valid := image.with_name(image.stem + "_mask.png")).exists():
                if Image.open(valid).mode != "L":
                    raise SystemExit(f"{valid} must be mode L")
                put(valid, f"masks/valid/{name}.png")
            if split == "test" and source.mode == "RGBA" and pixels[..., 3].min() < 255:
                (new / "masks" / "matte").mkdir(parents=True, exist_ok=True)
                (new / "masks" / "matte" / f"{name}.png").unlink(missing_ok=True)
                Image.fromarray(pixels[..., 3], "L").save(new / "masks" / "matte" / f"{name}.png")
            if split.startswith("train") and (mask := masks / f"{name}.png").exists():
                put(mask, f"masks/object/{name}.png")


def video_split(path: Path, camera: dict) -> dict:
    """The camera-only split of a transforms_video.json, with its own camera if it differs from `camera`."""
    meta, frames = read_split(path)
    split = {"frames": [{"name": f"video_{i:04d}", "c2w": c2w} for i, (_, c2w, _) in enumerate(frames)]}
    if "w" in meta and "fl_x" in meta:
        w, h = int(meta["w"]), int(meta["h"])
        own = {
            "width": w,
            "height": h,
            "fx": meta["fl_x"],
            "fy": meta.get("fl_y", meta["fl_x"]),
            "cx": meta.get("cx", w / 2),
            "cy": meta.get("cy", h / 2),
        }
        if not all(math.isclose(own[k], camera[k], rel_tol=1e-9) for k in camera):
            split["camera"] = own
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("old", type=Path, help="pre-release scene directory")
    parser.add_argument("new", type=Path, help="new scene directory")
    parser.add_argument(
        "--split",
        action="append",
        default=[],
        metavar="NAME=FILE",
        help="add or replace a split from any transforms json",
    )
    parser.add_argument(
        "--hull",
        action="append",
        default=[],
        metavar="SPLIT=PATH[:MARGIN]",
        help="hull of a split (default: <old>/sam/hull.ply for train)",
    )
    parser.add_argument("--capture-hull", type=Path, help="hull carved from every capture photo")
    parser.add_argument("--masks", type=Path, help="object masks of the training frames (default <old>/sam/obj)")
    parser.add_argument("--container", type=Path, help="container mesh (default: the one refraction.json names)")
    parser.add_argument("--ior", type=float, help="medium IOR (default: refraction.json's medium_ior)")
    parser.add_argument("--points", action="store_true", help="copy points3d.ply")
    parser.add_argument("--name", help="scene name (default: the old directory's name)")
    parser.add_argument("--meters-per-unit", type=float)
    parser.add_argument("--link", action="store_true", help="symlink images and meshes instead of copying")
    args = parser.parse_args()
    old, new = args.old, args.new
    if (new / "scene.json").exists():
        raise SystemExit(f"{new / 'scene.json'} exists")

    def put(source: Path, target: str) -> None:
        """Copy (or link) a file into the new scene, replacing what a failed run left (never writing through it)."""
        (new / target).parent.mkdir(parents=True, exist_ok=True)
        (new / target).unlink(missing_ok=True)
        if args.link:
            (new / target).symlink_to(source.resolve())
        else:
            shutil.copyfile(source, new / target)

    sources = {p.stem.removeprefix("transforms_"): p for p in sorted(old.glob("transforms_*.json"))}
    sources |= {name: Path(file) for name, _, file in (s.partition("=") for s in args.split)}
    video, clean = sources.pop("video", None), sources.pop("clean", None)
    splits = {name: read_split(path) for name, path in sources.items()}

    meta, frames = splits["train"]
    width, height = Image.open(frames[0][2]).size
    focal = float(0.5 * width / np.tan(0.5 * meta["camera_angle_x"]))
    camera = {"width": width, "height": height, "fx": focal, "fy": focal, "cx": width / 2, "cy": height / 2}
    if "cx" in meta and abs(meta["cx"] * width / meta.get("w", width) - width / 2) > 0.5:
        warnings.warn(
            f"the principal point {meta['cx']} is not at the image centre: it is ignored, as upstream does",
            stacklevel=1,
        )

    new.mkdir(parents=True, exist_ok=True)
    write_frames(splits, new, args.masks or old / "sam" / "obj", put, args.link)
    data_splits = {
        split: {"frames": [{"name": name, "c2w": c2w} for name, c2w, _ in frames]}
        for split, (_, frames) in splits.items()
    }
    if clean is not None:
        test = {name: c2w for name, c2w, _ in splits["test"][1]}
        for name, c2w, image in read_split(clean)[1]:
            if not np.array_equal(c2w, test[name]):
                raise SystemExit(f"clean frame {name} has another pose than the test frame")
            put(image, f"clean/{name}.png")
    if video is not None:
        data_splits["video"] = video_split(video, camera)

    hulls = dict((s, (p, m)) for s, p, m in map(parse_hull, args.hull))
    if "train" not in hulls and (old / "sam" / "hull.ply").exists():
        hulls["train"] = (old / "sam" / "hull.ply", None)
    for split, (path, margin) in hulls.items():
        put(path, f"hull_{split}.ply")
        data_splits[split]["hull_margin"] = hull_margin(path, margin)
    if args.capture_hull:
        put(args.capture_hull, "hull_capture.ply")
    if args.points:
        put(old / "points3d.ply", "points3d.ply")

    # pre-release datasets write a missing value as the string "None"
    info = {k: None if v == "None" else v for k, v in json.loads((old / "refraction.json").read_text()).items()}
    put(args.container or old / info["container"], "container.ply")
    data = {
        "name": args.name or old.resolve().name,
        "camera": camera,
        "splits": data_splits,
        "container_shape": "sphere" if info.get("container_shape") == "sphere" else "mesh",
        "ior": args.ior if args.ior is not None else info["medium_ior"],
    }
    if info.get("env_map"):
        put(old / info["env_map"], "env.exr")
    else:
        data["background_color"] = info.get("env_color") or [0.0, 0.0, 0.0]
    if info.get("object"):
        put(old / info["object"], "object.ply")
    if args.meters_per_unit is not None:
        data["meters_per_unit"] = args.meters_per_unit
    if info.get("object_prompt"):
        data["prompts"] = {
            "object": info["object_prompt"],
            "container": info.get("container_prompt") or OLD_CONTAINER_PROMPT,
        }
    save_scene(data, new)
    scene = load_scene(new)
    print(f"{new}: " + ", ".join(f"{len(s.frames)} {name}" for name, s in scene.splits.items()))


if __name__ == "__main__":
    main()
