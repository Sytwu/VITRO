"""Our build of the 3DGRT tracer: upstream's C++ OptixTracer subclassed to run our kernels (src/tracer.cpp).

`build(conf)` must run before the first upstream `Tracer` is created (the model creates it), so that the tracer
upstream constructs is ours. `trace` replaces upstream `Tracer.render` for one ray segment.
"""

from pathlib import Path
from typing import NamedTuple
from unittest import mock

import threedgrt_tracer.tracer as upstream
import torch
from omegaconf import DictConfig, OmegaConf
from threedgrt_tracer.setup_3dgrt import setup_3dgrt
from threedgrut.datasets.protocols import Batch
from threedgrut.utils import jit

ROOT = Path(__file__).parent
_built_render_config = None


def build(conf: DictConfig) -> None:
    """JIT-compile (or load the cached) tracer for `conf.render`, once per process."""
    global _built_render_config
    render_config = OmegaConf.to_container(conf.render, resolve=True)
    if _built_render_config is not None:
        if render_config != _built_render_config:
            raise RuntimeError("one render config per process")
        return

    jit_load = jit.load

    def load(name, sources, extra_include_paths, **kwargs):
        sources = [s for s in sources if not s.endswith("bindings.cpp")] + [str(ROOT / "src/tracer.cpp")]
        return jit_load(
            name="lib3dgrt_vitro_cc",
            sources=sources,
            extra_include_paths=extra_include_paths + [str(ROOT / "include")],
            **kwargs,
        )

    # Upstream's build with our source in place of its bindings: it derives the compile flags from the config.
    with mock.patch.object(jit, "load", load):
        upstream._3dgrt_plugin = setup_3dgrt(conf)
    _built_render_config = render_config


class _TraceSegment(torch.autograd.Function):
    """One launch of the forward kernel, differentiable in the particles and in the medium."""

    @staticmethod
    def forward(ctx, tracer, settings, to_world, rays_o, rays_d, particles, features, t_max, *medium):
        segment = (t_max, *medium)
        rgb, opacity, hit_distance, normals, hits_count, visibility = tracer.trace_segment(
            settings.frame_id, to_world, rays_o, rays_d, particles, features, *settings[1:], segment
        )
        ctx.save_for_backward(
            to_world, rays_o, rays_d, rgb, opacity, hit_distance, normals, particles, features, *segment
        )
        ctx.tracer, ctx.settings = tracer, settings
        # hit_distance is [integrated distance, distance of the last hit]: the second is for the backward kernel
        return rgb, opacity, hit_distance[..., :1], normals, hits_count, visibility

    @staticmethod
    def backward(ctx, rgb_grad, opacity_grad, distance_grad, normals_grad, _hits_count_grad, _visibility_grad):
        to_world, rays_o, rays_d, rgb, opacity, hit_distance, normals, particles, features, *segment = ctx.saved_tensors
        particles_grad, features_grad, *medium_grad = ctx.tracer.trace_segment_bwd(
            ctx.settings.frame_id, to_world, rays_o, rays_d, rgb, opacity, hit_distance, normals, particles, features,
            rgb_grad, opacity_grad, distance_grad, normals_grad, *ctx.settings[1:], tuple(segment),
        )  # fmt: skip
        # inputs: tracer, settings, to_world, rays_o, rays_d | particles, features | t_max | colour, sigmas | depth
        return (None,) * 5 + (particles_grad, features_grad, None, *medium_grad, None)


class _Settings(NamedTuple):
    frame_id: int
    sph_degree: int
    min_transmittance: float


def trace(gaussians, batch: Batch, t_max=None, medium=None, frame_id=0, visible=None) -> dict:
    """Upstream `Tracer.render` of `gaussians` for one ray segment, run by their tracer `gaussians.renderer`.

    t_max: [B, H, W], each ray is integrated only up to this distance. No gradient flows to it.
    medium: (colour, sigma_attn, sigma_bs, depth) of the medium each ray travels through, the first three
        [B, H, W, 3], and `depth` [B, H, W] the distance the ray has already travelled through the medium. Needs
        `t_max`, the end of the medium. See include/vitro/medium.cuh for the model.
    visible: (N,) bool, the Gaussians to render. None renders all.
    """
    assert medium is None or t_max is not None
    tracer = gaussians.renderer
    empty = torch.empty(0, device=tracer.device)
    segment = [t_max if t_max is not None else empty, *(medium or [empty] * 4)]
    density = gaussians.get_density()
    if visible is not None:
        density = density * visible.view(-1, 1)  # a Gaussian without density is skipped by the kernel
    # one row per particle, in the layout of the kernel's ParticleDensity
    particles = torch.cat(
        [gaussians.positions, density, gaussians.get_rotation(), gaussians.get_scale(), torch.zeros_like(density)],
        dim=1,
    )
    rgb, opacity, distance, normals, hits_count, visibility = _TraceSegment.apply(
        tracer.tracer_wrapper,
        _Settings(frame_id, gaussians.n_active_features, tracer.conf.render.min_transmittance),
        batch.T_to_world.contiguous(),
        batch.rays_ori.contiguous(),
        batch.rays_dir.contiguous(),
        particles,
        gaussians.get_features().contiguous(),
        *(x.float().contiguous() for x in segment),
    )
    return {
        "pred_features": rgb,
        "pred_opacity": opacity,
        "pred_dist": distance,
        "pred_normals": torch.nn.functional.normalize(normals, dim=3),
        "hits_count": hits_count,
        "mog_visibility": visibility,
    }


def surface_depth(out: dict) -> torch.Tensor:
    """Distance to the surface a `trace` shows: its `pred_dist` sums distance times opacity along the ray."""
    return out["pred_dist"] / out["pred_opacity"].clamp(min=1e-6)
