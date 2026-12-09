from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
from omegaconf import OmegaConf

from vitro.container import SphereContainer
from vitro.priors import Hull, hull_loss, ramp, resolve_hull
from vitro.scene import load_scene


def write_cloud(path, points):
    trimesh.PointCloud(np.asarray(points, dtype=float)).export(path)
    return path


def test_hull_volume(tmp_path):
    hull = Hull(write_cloud(tmp_path / "hull.ply", [[0.0, 0, 0], [0.4, 0, 0]]), margin=0.05, device="cpu")
    inside = torch.tensor([[0.0, 0, 0], [0.04, 0, 0], [0.4, 0.03, 0.0]])
    outside = torch.tensor([[0.2, 0, 0], [0.0, 0.08, 0], [-0.1, 0, 0], [5.0, 5, 5]])
    assert hull.contains(inside).all()
    assert not hull.contains(outside).any()


def test_hull_fills_cavities(tmp_path):
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.3).vertices  # a hollow shell of points
    hull = Hull(write_cloud(tmp_path / "shell.ply", sphere), margin=0.03, device="cpu")
    assert hull.contains(torch.zeros(1, 3)).all()


def test_ramp():
    assert ramp(0, (10, 20)) == 0 and ramp(15, (10, 20)) == 0.5 and ramp(99, (10, 20)) == 1
    assert ramp(10, (10, 10)) == 0 and ramp(11, (10, 10)) == 1


def test_resolve_hull(tiny_scene, tmp_path):
    scene = load_scene(tiny_scene)
    conf = OmegaConf.create({"train": {"split": "train"}, "hull": {"path": "scene", "margin": "scene"}})
    assert resolve_hull(conf, scene) == (tiny_scene / "hull_train.ply", 0.02)
    conf.hull.margin = 0.1
    assert resolve_hull(conf, scene)[1] == 0.1
    conf.hull.path, conf.hull.margin = str(tmp_path / "other.ply"), "scene"
    assert resolve_hull(conf, scene) == (tmp_path / "other.ply", 0.02)
    conf.hull.path, conf.train.split = "scene", "test"
    assert resolve_hull(conf, scene) is None


def test_hull_loss(tmp_path):
    hull = Hull(write_cloud(tmp_path / "hull.ply", [[0.0, 0, 0]]), margin=0.1, device="cpu")
    container = SphereContainer(trimesh.creation.icosphere(subdivisions=3, radius=0.5), device="cpu")
    density = torch.tensor([[0.5], [0.2], [0.9]], requires_grad=True)

    def model(positions):
        return SimpleNamespace(positions=torch.tensor(positions), container=container, get_density=lambda: density)

    in_hull = model([[0.0, 0, 0], [0.05, 0, 0], [0, 0.05, 0]])
    assert hull_loss(in_hull, hull, 0.03, 100, (0, 10)).item() == 0
    # the second is in the container but outside the hull, the third is outside the container
    mixed = model([[0.0, 0, 0], [0.3, 0, 0], [2.0, 0, 0]])
    loss = hull_loss(mixed, hull, 0.03, 5, (0, 10))
    assert loss.item() == pytest.approx(0.03 * 0.5 * 0.2)
    loss.backward()
    assert density.grad[:, 0].tolist() == pytest.approx([0, 0.015, 0])
