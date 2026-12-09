import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vitro.environment import (
    Environment,
    equirect_directions,
    equirect_lookup,
    linear_to_srgb,
    read_exr,
    srgb_to_linear,
    write_exr,
)
from vitro.renderer import face_forward, fresnel, reflect, refract


def test_face_forward_opposes_ray():
    d = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    n = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    assert torch.equal(face_forward(d, n), torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))


def test_refract_obeys_snell():
    angle, eta = math.radians(30), 1 / 1.333
    d = torch.tensor([[math.sin(angle), 0.0, -math.cos(angle)]])
    n = torch.tensor([[0.0, 0.0, 1.0]])
    out, is_tir = refract(d, n, torch.tensor([eta]))
    assert not is_tir.any()
    assert out[0, 0].item() == pytest.approx(eta * math.sin(angle), abs=1e-6)  # sin(t) = eta sin(i)
    assert out.norm().item() == pytest.approx(1.0, abs=1e-6)


def test_total_internal_reflection_reflects():
    angle = math.radians(60)  # beyond the critical angle of water to air (48.6 deg)
    d = torch.tensor([[math.sin(angle), 0.0, -math.cos(angle)]])
    n = torch.tensor([[0.0, 0.0, 1.0]])
    out, is_tir = refract(d, n, torch.tensor([1.333]))
    assert is_tir.all()
    assert torch.allclose(out, reflect(d, n))
    assert fresnel(d, n, torch.tensor([1.333])).item() == pytest.approx(1.0)


def test_fresnel_normal_incidence():
    d, n = torch.tensor([[0.0, 0.0, -1.0]]), torch.tensor([[0.0, 0.0, 1.0]])
    expected = ((1.5 - 1) / (1.5 + 1)) ** 2
    assert fresnel(d, n, torch.tensor([1 / 1.5])).item() == pytest.approx(expected, rel=1e-5)


def test_srgb_round_trip_and_finite_gradients():
    c = torch.linspace(0, 1, 101, requires_grad=True)
    assert torch.allclose(linear_to_srgb(srgb_to_linear(c)), c, atol=1e-6)
    (linear_to_srgb(c).sum() + srgb_to_linear(c).sum()).backward()
    assert torch.isfinite(c.grad).all()
    x = torch.tensor([-0.5, 0.0, 2.0], requires_grad=True)  # out of range: clamped, no nan
    linear_to_srgb(x).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_equirect_lookup_returns_texels_at_their_directions():
    env = torch.rand(8, 16, 3, dtype=torch.float64)
    directions = torch.from_numpy(equirect_directions(8, 16))
    assert torch.allclose(directions.norm(dim=-1), torch.ones(8, 16, dtype=torch.float64))
    assert torch.allclose(equirect_lookup(env, directions), env, atol=1e-9)


def test_equirect_layout_is_blender_z_up():
    env = torch.zeros(9, 16, 3)
    env[0] = 1.0  # row 0 is +z
    assert equirect_lookup(env, torch.tensor([[0.0, 0.0, 1.0]])).allclose(torch.ones(1, 3))
    assert equirect_lookup(env, torch.tensor([[0.0, 0.0, -1.0]])).allclose(torch.zeros(1, 3))


def test_constant_environment_is_linearised():
    env = Environment(None, (0.5, 0.5, 0.5), device="cpu")
    radiance = env.radiance(F.normalize(torch.randn(4, 3), dim=-1))
    assert torch.allclose(radiance, srgb_to_linear(torch.tensor(0.5)).expand(4, 3))
    assert Environment.black("cpu").radiance(torch.ones(2, 3)).abs().sum() == 0


def test_exr_round_trip(tmp_path):
    pytest.importorskip("OpenEXR")
    image = np.random.default_rng(0).uniform(0, 50, (4, 6, 3)).astype(np.float32)
    write_exr(tmp_path / "env.exr", image)
    assert np.array_equal(read_exr(tmp_path / "env.exr"), image)
    env = Environment(tmp_path / "env.exr", None, device="cpu")
    assert torch.equal(env.map, torch.from_numpy(image))
