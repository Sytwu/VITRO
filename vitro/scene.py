"""The scene format `vitro-scene/1`: a directory with `scene.json` and files of fixed names.

    <scene>/scene.json                camera, frames of every split, container, IOR, background
    <scene>/images/<name>.png         one RGB image per frame name (alpha is ignored)
    <scene>/container.ply             outer surface of the container, closed triangle mesh
    <scene>/env.exr                   equirectangular background radiance, if scene.json has no background_color
    <scene>/object.ply                ground-truth object mesh (synthetic scenes)
    <scene>/hull_<split>.ply          refracted visual hull carved from a training split
    <scene>/hull_capture.ply          hull carved from every capture photo (frames haze measurements)
    <scene>/clean/<name>.png          test frame without the container, RGBA, alpha = object matte
    <scene>/masks/<kind>/<name>.png   object, container, matte (container of test frames), valid (pixels that count)
    <scene>/points3d.ply              sparse COLMAP points
    <scene>/pseudo_gt/                pseudo ground truth checkpoint and mesh

Poses (`c2w`) are camera-to-world 4x4 matrices in OpenGL/NeRF axes: x right, y up, z back, the camera looks along
-z. World units are arbitrary (board captures: z up, decimetres). A frame name identifies one image: it may appear in
several splits only with the same pose, and test names never appear in a split whose name starts with `train`. The
split `video` has cameras only. `background_color` is a constant sRGB colour of everything outside the container,
`env.exr` is linear radiance in Blender's z-up layout (row 0 = +z, u = -atan2(y, x) / 2pi + 0.5).
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from threedgrut.datasets.dataset_nerf import NeRFDataset
from threedgrut.datasets.utils import get_center_and_diag

FORMAT = "vitro-scene/1"
MASK_KINDS = ("object", "container", "matte", "valid")
SCENE_KEYS = {
    "format",
    "name",
    "camera",
    "splits",
    "container_shape",
    "ior",
    "background_color",
    "meters_per_unit",
    "prompts",
}
SPLIT_KEYS = {"frames", "hull_margin", "camera"}
CONTAINER_MISSING = (
    "container.ply is missing: run tools/sam_masks.py {root} --prompt <the container> --name "
    "container, then tools/fit_container.py {root} --shape cube|sphere|cylinder|mesh"
)


@dataclass(frozen=True)
class Camera:
    """Pinhole camera without distortion, in pixels: x right, y down, pixel centres at +0.5."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def scaled(self, width: int, height: int) -> "Camera":
        """The same camera for an image resized to width x height."""
        sx, sy = width / self.width, height / self.height
        return Camera(width, height, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)


@dataclass(frozen=True, eq=False)
class Frame:
    name: str
    c2w: np.ndarray  # (4, 4) float64, OpenGL axes
    image: Path | None  # None in the video split


@dataclass
class Split:
    frames: list[Frame]
    camera: Camera
    hull: Path | None = None
    hull_margin: float | None = None


@dataclass
class Scene:
    root: Path
    name: str
    camera: Camera
    splits: dict[str, Split]
    container: Path  # may not exist yet in a fresh capture (see CONTAINER_MISSING)
    sphere: bool  # intersect the analytic sphere fitted to container.ply
    ior: float
    env_map: Path | None
    env_color: tuple[float, float, float] | None
    object_mesh: Path | None = None
    capture_hull: Path | None = None
    object_prompt: str | None = None
    container_prompt: str | None = None
    meters_per_unit: float | None = None
    pseudo_gt: Path | None = None  # the directory

    def mask(self, kind: Literal["object", "container", "matte", "valid"], name: str) -> Path | None:
        assert kind in MASK_KINDS, kind
        return _existing(self.root / "masks" / kind / f"{name}.png")

    def clean_image(self, name: str) -> Path | None:
        return _existing(self.root / "clean" / f"{name}.png")


def _existing(path: Path) -> Path | None:
    return path if path.exists() else None


def load_scene(root) -> Scene:
    """Read and check a scene directory."""
    root = Path(root)
    path = root / "scene.json"
    if not path.exists():
        if (root / "transforms_train.json").exists():
            raise ValueError(f"{root} is an old NeRF-style scene: run tools/convert_scene.py {root} <new dir>")
        raise FileNotFoundError(
            f"{path} not found: make a scene with tools/capture_to_scene.py, "
            "tools/convert_scene.py, tools/reneus_to_scene.py or datagen/generate.py"
        )
    data = json.loads(path.read_text())

    def fail(message: str):
        raise ValueError(f"{path}: {message}")

    if data.get("format") != FORMAT:
        fail(f"format is {data.get('format')!r}, expected {FORMAT!r}")
    if missing := {"name", "camera", "splits", "ior"} - data.keys():
        fail(f"missing {sorted(missing)}")
    if unknown := data.keys() - SCENE_KEYS:
        fail(f"unknown keys {sorted(unknown)}")
    if not {"train", "test"} <= data["splits"].keys():
        fail("needs the splits 'train' and 'test'")
    if data.get("container_shape", "mesh") not in ("mesh", "sphere"):
        fail(f"container_shape must be 'mesh' or 'sphere', not {data['container_shape']!r}")
    color = data.get("background_color")
    if color is None and not (root / "env.exr").exists():
        fail("needs background_color or env.exr (tools/recover_env.py)")

    try:
        camera = Camera(**data["camera"])
    except TypeError as error:
        fail(f"camera needs exactly width, height, fx, fy, cx, cy ({error})")
    splits, poses = {}, {}
    for split_name, split in data["splits"].items():
        if unknown := split.keys() - SPLIT_KEYS:
            fail(f"splits.{split_name}: unknown keys {sorted(unknown)}")
        if "frames" not in split:
            fail(f"splits.{split_name} has no frames")
        frames = []
        for frame in split["frames"]:
            if {"name", "c2w"} - frame.keys():
                fail(f"splits.{split_name}: every frame needs a name and a c2w")
            name, c2w = frame["name"], np.array(frame["c2w"], dtype=np.float64)
            if c2w.shape != (4, 4):
                fail(f"frame {name}: c2w must be 4x4")
            if name in poses and not np.array_equal(poses[name], c2w):
                fail(f"frame {name} appears with different poses")
            poses[name] = c2w
            image = None if split_name == "video" else root / "images" / f"{name}.png"
            if image is not None and not image.exists():
                fail(f"images/{name}.png of split {split_name} is missing")
            frames.append(Frame(name, c2w, image))
        hull = _existing(root / f"hull_{split_name}.ply")
        if (hull is None) != ("hull_margin" not in split):
            fail(f"splits.{split_name}: hull_margin and hull_{split_name}.ply go together")
        split_camera = Camera(**split["camera"]) if "camera" in split else camera
        splits[split_name] = Split(frames, split_camera, hull, split.get("hull_margin"))

    test = {f.name for f in splits["test"].frames}
    for split_name, split in splits.items():
        if split_name.startswith("train") and (leaked := test & {f.name for f in split.frames}):
            fail(f"test frames in split {split_name}: {sorted(leaked)[:5]}")

    prompts = data.get("prompts", {})
    return Scene(
        root=root,
        name=data["name"],
        camera=camera,
        splits=splits,
        container=root / "container.ply",
        sphere=data.get("container_shape") == "sphere",
        ior=float(data["ior"]),
        env_map=None if color is not None else root / "env.exr",
        env_color=None if color is None else tuple(float(c) for c in color),
        object_mesh=_existing(root / "object.ply"),
        capture_hull=_existing(root / "hull_capture.ply"),
        object_prompt=prompts.get("object"),
        container_prompt=prompts.get("container"),
        meters_per_unit=data.get("meters_per_unit"),
        pseudo_gt=root / "pseudo_gt" if (root / "pseudo_gt").is_dir() else None,
    )


def save_scene(data: dict, root) -> None:
    """Write `data` as <root>/scene.json, `format` first, each number list on one line."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"format": FORMAT, **{k: v for k, v in data.items() if k != "format"}}, indent=2)
    text = re.sub(r"\[([^\[\]{}\"]*)\]", lambda m: "[" + " ".join(m.group(1).split()) + "]", text)
    (root / "scene.json").unlink(missing_ok=True)  # never write through a symlink into a read-only source
    (root / "scene.json").write_text(text + "\n")


def merge(base: dict, patch: dict) -> dict:
    """`base` updated by `patch` recursively: dicts merge by key, a None value deletes the key, anything else
    (lists included) replaces."""
    out = dict(base)
    for key, value in patch.items():
        if value is None:
            out.pop(key, None)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def update_scene(root, patch: dict) -> None:
    """Deep-merge `patch` into <root>/scene.json (see `merge`)."""
    root = Path(root)
    save_scene(merge(json.loads((root / "scene.json").read_text()), patch), root)


def read_mask(path) -> np.ndarray:
    """A mask PNG as a bool (H, W) array."""
    return np.array(Image.open(path).convert("L")) > 127


def write_mask(path, mask) -> None:
    """A bool (H, W) array as a mode L PNG of 0 and 255."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)  # never write through a symlink
    Image.fromarray(np.asarray(mask, dtype=bool).astype(np.uint8) * 255, "L").save(path)


class SceneDataset(NeRFDataset):
    """One split of a scene as upstream's NeRFDataset: its image reader, batches and extents, our frames."""

    def __init__(self, scene: Scene, split: str, device="cuda", ray_jitter=None):
        self.frames = scene.splits[split].frames
        self.camera = scene.splits[split].camera
        # the attributes NeRFDataset.__init__ (3DGRUT e6f4552) sets, without its parsing of transforms_*.json
        self.root_dir = str(scene.root)
        self.split = split
        self.device = device
        self.ray_jitter = ray_jitter
        self.bg_color = None
        self._worker_gpu_cache = {}
        self.reload()

    def read_intrinsics(self):
        c = self.camera
        if (image := self.frames[0].image) is not None:
            with Image.open(image) as first:
                if first.size != (c.width, c.height):
                    raise ValueError(f"{image} is {first.size[0]}x{first.size[1]}, the camera {c.width}x{c.height}")
        self.img_wh = (c.width, c.height)
        self.K = np.float32([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]])
        self.intrinsics = [c.fx, c.fy, c.cx, c.cy]
        self.suffix = ""

    def read_meta(self, split):
        poses = []
        for frame in self.frames:
            c2w = np.array(frame.c2w, dtype=np.float32)
            c2w[:, 1:3] *= -1  # OpenGL [right up back] to upstream's [right down front]
            poses.append(c2w)
        self.camera_centers = np.array([c2w[:3, 3] for c2w in poses])
        self.cameras_extent = get_center_and_diag(self.camera_centers)[1] * 1.1
        masks = Path(self.root_dir) / "masks" / "valid"
        self.image_paths = np.stack([str(f.image or "") for f in self.frames], dtype=str)
        self.mask_paths = np.stack([str(masks / f"{f.name}.png") for f in self.frames], dtype=str)
        self.poses = np.array(poses).astype(np.float32)

    def __getitem__(self, idx) -> dict:
        if self.frames[idx].image is not None:
            return super().__getitem__(idx)
        return {  # a video camera: no image
            "data": torch.zeros((1, self.image_h, self.image_w, 3), dtype=torch.uint8),
            "pose": torch.tensor(self.poses[idx]).unsqueeze(0),
            "camera_idx": self.get_camera_idx(idx),
            "frame_idx": idx,
        }
