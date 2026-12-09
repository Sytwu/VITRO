import json
import shutil
import sys

import numpy as np
import pytest
from PIL import Image

from tools import convert_scene
from vitro.scene import load_scene


def convert(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["convert_scene.py", *map(str, args)])
    convert_scene.main()


def pixels(path):
    return np.asarray(Image.open(path))


def test_old_twin_converts_to_the_tiny_scene(monkeypatch, tiny_scene, old_tiny_scene, tmp_path):
    new = tmp_path / "new"
    convert(monkeypatch, old_tiny_scene, new, "--name", "tiny")
    assert json.loads((new / "scene.json").read_text()) == json.loads((tiny_scene / "scene.json").read_text())
    files = sorted(p.relative_to(tiny_scene) for p in tiny_scene.rglob("*.png"))
    assert files == sorted(p.relative_to(new) for p in new.rglob("*.png"))
    for f in files:  # images as RGB, test alpha -> masks/matte, _mask -> masks/valid, sam/obj -> masks/object
        assert Image.open(new / f).mode == Image.open(tiny_scene / f).mode, f
        assert np.array_equal(pixels(new / f), pixels(tiny_scene / f)), f
    for f in ("container.ply", "hull_train.ply"):
        assert (new / f).read_bytes() == (tiny_scene / f).read_bytes()
    with pytest.raises(SystemExit):  # never over an existing scene
        convert(monkeypatch, old_tiny_scene, new)


def test_options(monkeypatch, old_tiny_scene, tmp_path):
    info = json.loads((old_tiny_scene / "refraction.json").read_text())
    info |= {"container_shape": "cube", "env_color": "None", "object_prompt": "None"}
    (old_tiny_scene / "refraction.json").write_text(json.dumps(info))
    meta = json.loads((old_tiny_scene / "transforms_train.json").read_text())
    meta["frames"] = meta["frames"][::2]  # a subset of train: same names, same poses
    (tmp_path / "subset").mkdir()
    shutil.copytree(old_tiny_scene / "train", tmp_path / "subset" / "train")
    (tmp_path / "subset" / "transforms_train.json").write_text(json.dumps(meta))
    (tmp_path / "hull.ply").write_bytes((old_tiny_scene / "sam" / "hull.ply").read_bytes())
    (tmp_path / "hull_refine.json").write_text(json.dumps({"margin": 0.05}))
    video = json.loads((old_tiny_scene / "transforms_video.json").read_text())
    video |= {"w": 64, "h": 48, "fl_x": 50.0}
    (old_tiny_scene / "transforms_video.json").write_text(json.dumps(video))

    new = tmp_path / "new"
    convert(
        monkeypatch,
        old_tiny_scene,
        new,
        "--split",
        f"train_half={tmp_path / 'subset/transforms_train.json'}",
        "--hull",
        f"train_half={tmp_path / 'hull.ply'}",
        "--hull",
        f"train={tmp_path / 'hull.ply'}:0.01",
        "--ior",
        "1.5",
        "--meters-per-unit",
        "0.1",
        "--link",
    )
    scene = load_scene(new)
    assert not scene.sphere and scene.ior == 1.5 and scene.env_color == (0.0, 0.0, 0.0) and scene.meters_per_unit == 0.1
    assert scene.object_prompt is None and scene.container_prompt is None
    assert [f.name for f in scene.splits["train_half"].frames] == ["000", "002", "004", "006"]
    assert scene.splits["train_half"].hull_margin == 0.05 and scene.splits["train"].hull_margin == 0.01
    assert scene.splits["video"].camera.width == 64 and scene.splits["video"].camera.cy == 24
    assert (new / "images" / "000.png").is_symlink()
