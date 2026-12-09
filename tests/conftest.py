"""Shared fixtures: a tiny procedural scene (new format and its old NeRF-style twin), a few Gaussians and a camera.

Tests marked `gpu` or `blender` are deselected unless `-m gpu` (or `-m blender`) is given. Without CUDA or a Blender
binary ($BLENDER or blender) they are skipped.
"""

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image

from vitro.cameras import camera_rays, look_at, project, unit
from vitro.scene import Camera, save_scene, write_mask

SIZE = 32
ANGLE = 0.9  # camera_angle_x of the old twin, the new camera's fx is derived from it as upstream does
RADIUS = 0.5  # of the sphere container, centred at the origin
BACKGROUND = (0.4, 0.45, 0.5)
BLOBS = [  # (centre, colour)
    ((0.12, 0.0, 0.0), (0.9, 0.2, 0.2)),
    ((-0.1, 0.08, 0.05), (0.2, 0.9, 0.2)),
    ((0.0, -0.1, -0.06), (0.2, 0.2, 0.9)),
]
TRAIN, TEST, VIDEO = [f"{i:03d}" for i in range(8)], ["008", "009"], [f"video_{i:04d}" for i in range(4)]


def pytest_collection_modifyitems(config, items):
    no_gpu = pytest.mark.skip(reason="needs CUDA")
    no_blender = pytest.mark.skip(reason="needs Blender ($BLENDER or blender on PATH)")
    has_blender = shutil.which(os.environ.get("BLENDER", "blender")) is not None
    for item in items:
        if "gpu" in item.keywords and not torch.cuda.is_available():
            item.add_marker(no_gpu)
        if "blender" in item.keywords and not has_blender:
            item.add_marker(no_blender)


def tiny_camera() -> Camera:
    focal = float(0.5 * SIZE / np.tan(0.5 * ANGLE))
    return Camera(SIZE, SIZE, focal, focal, SIZE / 2, SIZE / 2)


def tiny_poses() -> dict[str, np.ndarray]:
    """Cameras on a sphere of radius 2 looking at the origin, z up."""
    poses = {}
    for i, name in enumerate(TRAIN + TEST):
        poses[name] = look_at(2.0 * unit(25 if i % 2 else -10, 36 * i + 5), np.zeros(3), np.array([0.0, 0.0, 1.0]))
    for i, name in enumerate(VIDEO):
        poses[name] = look_at(2.2 * unit(15, 90 * i), np.zeros(3), np.array([0.0, 0.0, 1.0]))
    return poses


def tiny_view(c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RGB uint8 (S, S, 3) of coloured blobs splatted over the background (no refraction), the container matte
    uint8 (S, S) and the object silhouette bool (S, S)."""
    camera = tiny_camera()
    v, u = np.mgrid[:SIZE, :SIZE] + 0.5
    image = np.broadcast_to(np.array(BACKGROUND), (SIZE, SIZE, 3)).copy()
    cover = np.zeros((SIZE, SIZE))
    for centre, colour in BLOBS:
        x, y, _ = project(camera, c2w, np.array([centre]))
        weight = np.exp(-((u - x[0]) ** 2 + (v - y[0]) ** 2) / (2 * 2.0**2))
        image = image * (1 - weight[..., None]) + np.array(colour) * weight[..., None]
        cover = np.maximum(cover, weight)
    origin, directions = camera_rays(camera, c2w, "cpu")
    origin, directions = origin.numpy(), directions.numpy()
    miss = np.linalg.norm(np.cross(directions, -origin), axis=1).reshape(SIZE, SIZE)  # ray distance to the centre
    matte = np.clip((RADIUS - miss) / 0.05, 0, 1)
    return (image * 255).round().astype(np.uint8), (matte * 255).round().astype(np.uint8), cover > 0.5


def hull_points() -> np.ndarray:
    """Voxel centres of a ball of radius 0.2 at pitch 0.04."""
    axis = np.arange(-0.2, 0.2001, 0.04)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    return points[np.linalg.norm(points, axis=1) <= 0.2]


def write_tiny_scene(root: Path, old_format: bool = False) -> Path:
    """The tiny scene in vitro-scene/1, or as an old NeRF-style scene with the same content."""
    root.mkdir(parents=True, exist_ok=True)
    poses = tiny_poses()
    container = trimesh.creation.icosphere(subdivisions=3, radius=RADIUS)
    hull = trimesh.PointCloud(hull_points())
    for name in TRAIN + TEST:
        image, matte, silhouette = tiny_view(poses[name])
        alpha = matte if name == TEST[0] else np.full_like(matte, 255)
        split = "train" if name in TRAIN else "test"
        if old_format:
            (root / split).mkdir(exist_ok=True)
            Image.fromarray(np.dstack([image, alpha]), "RGBA").save(root / split / f"{name}.png")
        else:
            (root / "images").mkdir(exist_ok=True)
            Image.fromarray(image, "RGB").save(root / "images" / f"{name}.png")
            if name == TEST[0]:
                (root / "masks" / "matte").mkdir(parents=True, exist_ok=True)
                Image.fromarray(matte, "L").save(root / "masks" / "matte" / f"{name}.png")
        if name in TRAIN:
            write_mask(root / ("sam/obj" if old_format else "masks/object") / f"{name}.png", silhouette)
    valid = np.ones((SIZE, SIZE), bool)
    valid[:, :2] = False
    write_mask(root / ("train/000_mask.png" if old_format else "masks/valid/000.png"), valid)

    if old_format:
        (root / "meshes").mkdir(exist_ok=True)
        container.export(root / "meshes" / "container.ply")
        (root / "sam").mkdir(exist_ok=True)
        hull.export(root / "sam" / "hull.ply")
        for split, names in (("train", TRAIN), ("test", TEST), ("video", VIDEO)):
            folder = "video" if split == "video" else split
            frames = [
                {
                    "file_path": f"./{folder}/{i:04d}" if split == "video" else f"./{folder}/{name}",
                    "transform_matrix": poses[name].tolist(),
                }
                for i, name in enumerate(names)
            ]
            meta = {"camera_angle_x": ANGLE, "frames": frames}
            (root / f"transforms_{split}.json").write_text(json.dumps(meta))
        info = {
            "container": "meshes/container.ply",
            "container_shape": "sphere",
            "object": "None",
            "init_points": "None",
            "medium_ior": 1.333,
            "env_map": "None",
            "env_color": list(BACKGROUND),
            "object_prompt": "blob",
        }
        (root / "refraction.json").write_text(json.dumps(info))
        return root

    container.export(root / "container.ply")
    hull.export(root / "hull_train.ply")
    camera = tiny_camera()

    def frames(names):
        return [{"name": name, "c2w": poses[name].tolist()} for name in names]

    save_scene(
        {
            "name": "tiny",
            "camera": {
                "width": SIZE,
                "height": SIZE,
                "fx": camera.fx,
                "fy": camera.fy,
                "cx": camera.cx,
                "cy": camera.cy,
            },
            "splits": {
                "train": {"frames": frames(TRAIN), "hull_margin": 0.02},
                "test": {"frames": frames(TEST)},
                "video": {"frames": frames(VIDEO)},
            },
            "container_shape": "sphere",
            "ior": 1.333,
            "background_color": list(BACKGROUND),
            "prompts": {"object": "blob", "container": "clear resin block"},
        },
        root,
    )
    return root


@pytest.fixture
def tiny_scene(tmp_path) -> Path:
    """A vitro-scene/1 directory: sphere container r=0.5, 8 train + 2 test 32x32 views, 4 video cameras."""
    return write_tiny_scene(tmp_path / "tiny")


@pytest.fixture
def old_tiny_scene(tmp_path) -> Path:
    """The tiny scene as an old NeRF-style scene (transforms_*.json, refraction.json, RGBA, sam/)."""
    return write_tiny_scene(tmp_path / "old_tiny", old_format=True)


@pytest.fixture
def tiny_gaussians(tiny_scene):
    """500 upstream Gaussians in the cube [-0.2, 0.2]^3 inside the tiny scene's container, BVH built (GPU)."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from threedgrut.model.model import MixtureOfGaussians

    from vitro import tracer
    from vitro.config import load_config, to_upstream

    conf = to_upstream(load_config([f"data={tiny_scene.parent}", f"scene={tiny_scene.name}"]))
    tracer.build(conf)
    torch.manual_seed(0)
    gaussians = MixtureOfGaussians(conf)
    gaussians.init_from_random_point_cloud(num_gaussians=500, xyz_max=0.2, xyz_min=-0.2)
    gaussians.build_acc()
    return gaussians


def make_blobs(n: int = 64, density: float = 2.0, seed: int = 0):
    """An upstream MixtureOfGaussians of `n` coloured Gaussians in [-0.3, 0.3]^3 (`density` before the sigmoid).
    Its tracer is `.renderer` (GPU)."""
    from threedgrut.model.model import MixtureOfGaussians

    from vitro import tracer
    from vitro.config import load_config, to_upstream

    conf = to_upstream(load_config([]))
    tracer.build(conf)
    torch.manual_seed(seed)
    model = MixtureOfGaussians(conf)
    model.init_from_random_point_cloud(num_gaussians=n, xyz_min=-0.3, xyz_max=0.3)
    with torch.no_grad():
        model.density.fill_(density)
        model.scale.fill_(math.log(0.06))
        model.features_albedo.uniform_(-1, 1)
    model.build_acc()
    return model


def make_camera_batch(size: int = 32, distance: float = 2.0):
    """World-space rays of a pinhole camera on +z looking at the origin, 40 degree field of view (GPU)."""
    from threedgrut.datasets.protocols import Batch

    half = math.tan(math.radians(20))
    v, u = torch.meshgrid(torch.linspace(-half, half, size), torch.linspace(-half, half, size), indexing="ij")
    directions = torch.nn.functional.normalize(torch.stack([u, -v, -torch.ones_like(u)], -1), dim=-1)
    origins = torch.tensor([0.0, 0.0, distance]).expand_as(directions)
    return Batch(rays_ori=origins[None].contiguous().cuda(), rays_dir=directions[None].contiguous().cuda(),
                 T_to_world=torch.eye(4)[None].cuda())  # fmt: skip


@pytest.fixture
def blobs():
    """`make_blobs`, for tests that call it with their own arguments."""
    return make_blobs


@pytest.fixture
def camera_batch():
    """`make_camera_batch`."""
    return make_camera_batch
