import types

import pytest
import torch
import trimesh

from vitro.container import MeshContainer, SphereContainer, contains, load_container

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("device", DEVICES)
def test_cube_hits_and_normals(device):
    cube = MeshContainer(trimesh.creation.box(extents=(2, 2, 2)), device)
    rays_o = torch.tensor([[0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]], device=device)
    rays_d = torch.tensor([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=device)
    hit, t, normals = cube.intersect(rays_o, rays_d)
    assert hit.tolist() == [True, True, False]
    assert t[:2].tolist() == pytest.approx([4.0, 1.0])
    assert torch.isinf(t[2])
    assert normals[:2].tolist() == [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]  # outward, flat


@pytest.mark.parametrize("device", DEVICES)
def test_sphere_matches_its_mesh(device):
    mesh = trimesh.creation.icosphere(subdivisions=5, radius=0.5)
    sphere, faceted = SphereContainer(mesh, device), MeshContainer(mesh, device)
    assert sphere.radius == pytest.approx(0.5, rel=1e-3)
    rays_o = torch.tensor([[0.0, 0.0, 3.0], [0.1, 0.2, 0.0]], device=device)
    rays_d = torch.nn.functional.normalize(torch.tensor([[0.05, 0.0, -1.0], [0.3, -0.2, 1.0]], device=device), dim=-1)
    (hit_a, t_a, n_a), (hit_b, t_b, n_b) = sphere.intersect(rays_o, rays_d), faceted.intersect(rays_o, rays_d)
    assert hit_a.all() and hit_b.all()  # from outside, and from inside (the far root)
    assert torch.allclose(t_a, t_b, atol=2e-3)
    assert torch.allclose(n_a, n_b, atol=2e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_contains(device):
    for container in (MeshContainer(trimesh.creation.box(extents=(2, 2, 2)), device),
                      SphereContainer(trimesh.creation.icosphere(radius=1.0), device)):  # fmt: skip
        points = torch.tensor([[0.0, 0.0, 0.0], [0.5, -0.5, 0.2], [1.5, 0.0, 0.0], [0.0, 0.0, -3.0]], device=device)
        assert contains(container, points).tolist() == [True, True, False, False]


def test_sphere_normals_are_finite_on_a_miss():
    sphere = SphereContainer(trimesh.creation.icosphere(radius=0.5), "cpu")
    hit, t, normals = sphere.intersect(torch.tensor([[0.0, 0.0, 2.0]]), torch.tensor([[0.6, 0.0, -0.8]]))
    assert not hit.any() and torch.isinf(t).all() and torch.isfinite(normals).all()


def test_sphere_fit_rejects_a_cylinder():
    with pytest.raises(ValueError, match="sphere"):
        SphereContainer(trimesh.creation.cylinder(radius=0.5, height=2.0), "cpu")


def test_load_container(tmp_path):
    scene = types.SimpleNamespace(root=tmp_path, container=tmp_path / "container.ply", sphere=True)
    with pytest.raises(FileNotFoundError, match="fit_container.py"):
        load_container(scene, "cpu")
    trimesh.creation.icosphere(radius=0.5).export(scene.container)
    assert isinstance(load_container(scene, "cpu"), SphereContainer)
    scene.sphere = False
    assert isinstance(load_container(scene, "cpu"), MeshContainer)
