"""GPU tests of the tracer."""

import pytest
import torch

from vitro.config import load_config, to_upstream
from vitro.tracer import build, trace

pytestmark = pytest.mark.gpu


def test_build_once_per_render_config():
    conf = to_upstream(load_config([]))
    build(conf)  # the same config again: nothing happens
    conf.render.min_transmittance = 0.01
    with pytest.raises(RuntimeError, match="one render config"):
        build(conf)


def test_t_max_bounds_the_segment(blobs, camera_batch):
    gaussians, batch = blobs(), camera_batch()
    shape = batch.rays_ori.shape[:3]
    whole = trace(gaussians, batch)
    assert whole["pred_opacity"].max() > 0.5

    unbounded = trace(gaussians, batch, torch.full(shape, 1e10, device="cuda"))
    for key in ("pred_features", "pred_opacity", "pred_dist"):
        assert torch.equal(unbounded[key], whole[key])

    half = trace(gaussians, batch, torch.full(shape, 2.0, device="cuda"))  # up to the plane z = 0
    assert (half["pred_opacity"] <= whole["pred_opacity"] + 1e-6).all()
    assert half["pred_opacity"].sum() < whole["pred_opacity"].sum()
    front = trace(gaussians, batch, torch.full(shape, 1.6, device="cuda"))  # ends before every centre
    assert front["pred_opacity"].sum() < 0.05 * whole["pred_opacity"].sum()

    none = trace(gaussians, batch, torch.zeros(shape, device="cuda"))
    assert none["pred_opacity"].abs().max() == 0
    (none["pred_features"].sum() + none["pred_opacity"].sum()).backward()
    assert gaussians.density.grad.abs().max() == 0

    (half["pred_features"].sum() + half["pred_opacity"].sum()).backward()
    assert torch.isfinite(gaussians.positions.grad).all() and gaussians.density.grad.abs().max() > 0


def test_invisible_gaussians_are_hidden(blobs, camera_batch):
    gaussians, batch = blobs(), camera_batch()
    out = trace(gaussians, batch, visible=torch.zeros(gaussians.num_gaussians, dtype=torch.bool, device="cuda"))
    assert out["pred_opacity"].abs().max() == 0 and out["pred_features"].abs().max() == 0
