"""Datagen: spec validation, derive() and poses against the engine that rendered the paper data, and a Blender smoke run."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from datagen import spec

SPECS = Path(spec.__file__).parent / "specs"
EXAMPLE = json.loads((SPECS / "example.json").read_text())


def write(tmp_path, data, name="s.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return path


def test_specs_load():
    paths = sorted(SPECS.rglob("*.json"))
    assert len(list((SPECS / "synthetic").glob("*.json"))) == 32  # the paper's scenes
    for path in paths:
        assert spec.load(path).name == path.stem or path.stem == "example"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"colour": 1}, "unknown keys"),
        ({"format": "vitro-datagen/0"}, "format"),
        ({"camera_radius": None}, "camera_radius"),  # None: key removed
        ({"object": "fish/no_such_fish"}, "asset id"),
        ({"environment": "no_such_hdri"}, "HDRI"),
        ({"medium": {**EXAMPLE["medium"], "radius": 0.3}}, "exactly"),
        ({"medium": {**EXAMPLE["medium"], "shape": "torus"}}, "shape"),
        ({"medium": {**EXAMPLE["medium"], "preset": "honey"}}, "preset"),
        ({"medium": {"shape": "blob", "preset": "amber", "bounds": [0.5, 0.5, 1.0]}}, "no glass"),
        ({"glass": {"wall_ratio": 0.6}}, "no room"),
    ],
)
def test_spec_errors(tmp_path, change, message):
    data = {k: v for k, v in {**EXAMPLE, **change}.items() if v is not None}
    with pytest.raises(ValueError, match=message):
        spec.load(write(tmp_path, data))


def test_relative_paths(tmp_path):
    s = spec.load(write(tmp_path, {**EXAMPLE, "object": "meshes/fish.obj", "environment": "studio.exr"}))
    assert spec.asset_file(s.object, "objects", "/assets", s.root) == tmp_path / "meshes/fish.obj"
    assert spec.asset_file("fish/grass_puffer", "objects", "/assets", s.root) == Path(
        "/assets/objects/fish/grass_puffer.glb"
    )


def test_derive_matches_old_engine():
    """Numbers the old prep_container / media code produced for these scenes (Blender float32 where read back)."""
    cube = spec.derive(spec.load(SPECS / "synthetic/Cube-AmurCatfish.json"))
    np.testing.assert_allclose(cube["inner"], [0.166698498, 0.312398498, 1.087098498])
    assert cube["render_ior"] == pytest.approx(0.89) and cube["medium_ior"] == 1.335
    np.testing.assert_allclose(cube["material"]["base_color"], [1.0, 0.7366916537, 0.2546343505], atol=1e-7)
    assert cube["material"]["scatter_density"] == pytest.approx(0.01) and cube["material"]["absorption"] is None

    cylinder = spec.derive(spec.load(SPECS / "synthetic/Cylinder-RiceFish.json"))
    np.testing.assert_allclose(cylinder["inner"], [0.13499892, 1.08709784])
    np.testing.assert_allclose(
        cylinder["material"]["base_color"], [0.5640668273, 0.8911216855, 0.3792238235], atol=1e-7
    )

    blob = spec.derive(spec.load(SPECS / "synthetic/Blob-JewelBug.json"))
    assert blob["glass_ior"] is None and blob["render_ior"] == 1.55 and blob["object_fit"] == pytest.approx(0.693)
    np.testing.assert_allclose(
        blob["material"]["absorption"]["color"], [0.9848029613, 0.6033849120, 0.0147279194], atol=1e-7
    )
    assert blob["material"]["absorption"]["density"] == pytest.approx(3.1995208263, rel=1e-7)
    assert blob["material"]["roughness"] == 0.08

    sphere = spec.derive(spec.load(SPECS / "synthetic/Sphere-AppleMoss.json"))
    assert sphere["inner"] == pytest.approx([0.54359904]) and sphere["render_ior"] == pytest.approx(0.98)
    assert sphere["material"]["scatter_density"] == pytest.approx(0.0302328207, rel=1e-7)


def test_split():
    assignment = spec.split(list(range(1, 201)))
    names = {k: sorted(f for f, v in assignment.items() if v == k) for k in ("train", "val", "test")}
    assert [len(names[k]) for k in ("train", "val", "test")] == [160, 20, 20]
    assert names["test"] == [7, 8, 9, 23, 24, 27, 29, 36, 56, 58, 60, 63, 71, 109, 140, 152, 164, 174, 189, 190]


@pytest.mark.parametrize(
    "scene, split, name, c2w",
    [  # first 3 rows of the released v5 cameras
        (
            "Cube-AmurCatfish",
            "train",
            "0001",
            [
                [-0.449231, -0.683, -0.575936, -1.26706],
                [-0.893416, 0.343429, 0.289595, 0.637108],
                [0.0, 0.644645, -0.764482, -1.68186],
            ],
        ),
        (
            "Sphere-AppleMoss",
            "test",
            "0023",
            [
                [0.943966, -0.20355, -0.259799, -0.753418],
                [-0.330043, -0.582179, -0.743061, -2.154876],
                [0.0, 0.787169, -0.616737, -1.788539],
            ],
        ),
        (
            "Blob-JewelBug",
            "val",
            "0072",
            [
                [-0.094494, 0.727305, 0.679778, 1.461523],
                [0.995525, 0.069035, 0.064523, 0.138726],
                [0.0, 0.682834, -0.730574, -1.570734],
            ],
        ),
        (
            "Cube-AmurCatfish",
            "video",
            "video_0100",
            [
                [0.007874, -0.003149, -0.999964, -2.199932],
                [-0.999969, -0.000025, -0.007874, -0.017322],
                [0.0, 0.999995, -0.003149, -0.006929],
            ],
        ),
    ],
)
def test_poses_match_released_scenes(scene, split, name, c2w):
    poses = dict(spec.poses(spec.load(SPECS / f"synthetic/{scene}.json"))[split])
    np.testing.assert_allclose(np.array(poses[name])[:3], c2w, atol=2e-6)


def test_missing_asset_message(tmp_path):
    generate = Path(spec.__file__).parent / "generate.py"
    result = subprocess.run(
        [
            sys.executable,
            str(generate),
            str(SPECS / "example.json"),
            "--out",
            str(tmp_path / "out"),
            "--assets",
            str(tmp_path / "assets"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "bash download.sh datagen_assets/objects/fish/grass_puffer" in result.stderr


CUBE_OBJ = (
    "\n".join(
        [f"v {x} {y} {z}" for x in (-1, 1) for y in (-1, 1) for z in (-2, 2)]
        + ["f 1 2 4 3", "f 5 7 8 6", "f 1 5 6 2", "f 3 4 8 7", "f 1 3 7 5", "f 2 6 8 4"]
    )
    + "\n"
)


@pytest.mark.blender
def test_blender_smoke(tmp_path):
    """A 32x32, 4-sample CPU render of a tiny scene is a loadable vitro scene."""
    (tmp_path / "box.obj").write_text(CUBE_OBJ)
    path = write(tmp_path, {**EXAMPLE, "name": "Smoke", "object": "box.obj", "frames": 10})
    subprocess.run(
        [
            sys.executable,
            str(Path(spec.__file__).parent / "generate.py"),
            str(path),
            "--out",
            str(tmp_path / "out"),
            "--samples",
            "4",
            "--res",
            "32",
            "--device",
            "cpu",
            "--blender",
            shutil.which(os.environ.get("BLENDER", "blender")),
        ],
        check=True,
    )
    from vitro.scene import load_scene

    scene = load_scene(tmp_path / "out" / "Smoke")
    assert [len(scene.splits[s].frames) for s in ("train", "val", "test", "video")] == [8, 1, 1, 400]
    assert scene.camera.width == 32 and scene.env_color is not None and scene.object_mesh is not None
    test_name = scene.splits["test"].frames[0].name
    assert scene.mask("matte", test_name) is not None and scene.clean_image(test_name) is not None
