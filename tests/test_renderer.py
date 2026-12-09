import pytest
import torch
import trimesh

from vitro.container import SphereContainer, contains
from vitro.environment import Environment
from vitro.medium import Medium
from vitro.renderer import render, world_rays
from vitro.tracer import trace

pytestmark = pytest.mark.gpu


def sphere(radius=0.5):
    return SphereContainer(trimesh.creation.icosphere(subdivisions=4, radius=radius))


def test_ior_one_is_a_straight_trace(blobs, camera_batch):
    gaussians, batch = blobs(), camera_batch()
    out = render(gaussians, batch, sphere(), torch.tensor(1.0, device="cuda"),
                 Environment.black(), front_reflection=False)  # fmt: skip
    straight = trace(gaussians, batch)
    assert torch.allclose(out["pred_features"], straight["pred_features"], atol=1e-3)
    assert torch.allclose(out["pred_opacity"], straight["pred_opacity"], atol=1e-3)


def test_near_and_black_background(blobs, camera_batch):
    gaussians, batch = blobs(), camera_batch()
    with torch.no_grad():
        gaussians.positions[:, 2] -= 1.0  # all of them behind the container, outside it
    gaussians.build_acc()
    assert not contains(sphere(0.4), gaussians.positions.detach()).any()
    env = Environment(None, (0.2, 0.4, 0.6))
    ior = torch.tensor(1.333, device="cuda")

    near = render(gaussians, batch, sphere(0.4), ior, env, front_reflection=False)
    far = render(gaussians, batch, sphere(0.4), ior, env, front_reflection=False,
                 near_background=False)  # fmt: skip
    hit = sphere(0.4).intersect(*world_rays(batch))[0].view(far["pred_opacity"].shape)
    assert far["pred_opacity"][hit].abs().max() == 0  # through the container only the environment is seen
    assert near["pred_opacity"][hit].max() > 0.1
    assert torch.allclose(far["pred_features"][hit.expand_as(far["pred_features"])].view(-1, 3),
                          torch.tensor([0.2, 0.4, 0.6], device="cuda").expand(int(hit.sum()), 3), atol=1e-6)  # fmt: skip

    black = render(gaussians, batch, sphere(0.4), ior, Environment.black(),
                   front_reflection=False, near_background=False)  # fmt: skip
    assert black["pred_features"][hit.expand_as(black["pred_features"])].abs().max() == 0


def test_gradients_reach_gaussians_and_medium(blobs, camera_batch):
    gaussians, batch = blobs(), camera_batch()
    medium = Medium().cuda()
    out = render(gaussians, batch, sphere(), torch.tensor(1.333, device="cuda"),
                 Environment(None, (0.3, 0.3, 0.3)), medium=medium)  # fmt: skip
    (out["pred_features"].sum() + out["pred_dist"].sum()).backward()
    for name in ("positions", "density", "features_albedo"):
        grad = getattr(gaussians, name).grad
        assert torch.isfinite(grad).all() and grad.abs().max() > 0, name
    assert all(torch.isfinite(p.grad).all() for p in medium.parameters())
    assert medium.net[4].bias.grad.abs().max() > 0


def test_fresnel_only_on_the_container_and_without_dimming(blobs, camera_batch):
    gaussians, batch = blobs(), camera_batch()
    hidden = torch.zeros(gaussians.num_gaussians, dtype=torch.bool, device="cuda")
    ior = torch.tensor(1.5, device="cuda")
    container = sphere(0.4)
    hit = container.intersect(*world_rays(batch))[0].view(1, 32, 32, 1).expand(1, 32, 32, 3)
    env = Environment(None, (0.2, 0.4, 0.6))

    # a constant environment mirrored and transmitted adds up to itself: transmission is not dimmed
    out = render(gaussians, batch, container, ior, env, visible=hidden)
    assert torch.allclose(out["pred_features"], torch.tensor([0.2, 0.4, 0.6], device="cuda").expand(1, 32, 32, 3),
                          atol=1e-5)  # fmt: skip

    with_mirror = render(gaussians, batch, container, ior, Environment.black())
    without = render(gaussians, batch, container, ior, Environment.black(), front_reflection=False)
    assert torch.equal(with_mirror["pred_features"][~hit], without["pred_features"][~hit])
    assert (with_mirror["pred_features"][hit] <= without["pred_features"][hit] + 1e-6).all()  # black mirrored in
    assert (with_mirror["pred_features"][hit] < without["pred_features"][hit] - 1e-4).any()
