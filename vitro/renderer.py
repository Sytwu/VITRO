"""Renders the Gaussians along rays that bend at every crossing of the container surface.

A ray is traced as a chain of straight segments. Each segment ends where the ray meets the container. There it
refracts (or reflects, under total internal reflection) and the next segment starts. The segments are composited
front to back over the light of the environment. Inside the container the ray travels through a medium that tints
what lies behind it.

Optics shapes: directions `d` and normals `n` are (R, 3) and unit length, `eta` is (R,) and equals n1 / n2, the IOR
on the incoming side over the IOR on the outgoing side. Normals must point against the ray (`face_forward`).
"""

import torch
import torch.nn.functional as F
from threedgrut.datasets.protocols import Batch

from vitro.environment import Environment, linear_to_srgb, srgb_to_linear
from vitro.medium import Medium
from vitro.tracer import trace

SURFACE_OFFSET = 1e-4  # a bent ray starts this far past the surface, so that it does not hit it again
BEYOND = 1e10  # t_max of a segment without an end: finite, as the medium multiplies it by sigmas that may be 0
MAX_BOUNCES = 4  # segments per ray
EPS = 1e-8


def face_forward(d: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Flip the normals that point along the ray, so that all of them oppose it."""
    return torch.where((d * n).sum(-1, keepdim=True) > 0, -n, n)


def reflect(d: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    return d - 2 * (d * n).sum(-1, keepdim=True) * n


def _cosines(d, n, eta):
    """cos of the incident angle, cos of the transmitted angle (0 under total internal reflection), TIR mask."""
    cos_i = -(d * n).sum(-1, keepdim=True)
    sin2_t = eta.unsqueeze(-1) ** 2 * (1 - cos_i**2)
    return cos_i, torch.sqrt((1 - sin2_t).clamp(min=0)), sin2_t.squeeze(-1) >= 1


def refract(d: torch.Tensor, n: torch.Tensor, eta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Outgoing direction (R, 3) and a total-internal-reflection mask (R,), where the ray is reflected instead."""
    cos_i, cos_t, is_tir = _cosines(d, n, eta)
    eta = eta.unsqueeze(-1)
    refracted = eta * d + (eta * cos_i - cos_t) * n
    refracted = refracted / (refracted.norm(dim=-1, keepdim=True) + EPS)
    return torch.where(is_tir.unsqueeze(-1), reflect(d, n), refracted), is_tir


def fresnel(d: torch.Tensor, n: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    """Reflected fraction of unpolarised light (R,) in [0, 1]: the exact Fresnel equations, not Schlick's."""
    cos_i, cos_t, _ = _cosines(d, n, eta)
    cos_i = cos_i.clamp(0, 1)
    eta = eta.unsqueeze(-1)
    r_s = (eta * cos_i - cos_t) / (eta * cos_i + cos_t + EPS)
    r_p = (eta * cos_t - cos_i) / (eta * cos_t + cos_i + EPS)
    return (0.5 * (r_s**2 + r_p**2)).clamp(0, 1).squeeze(-1)


def world_rays(batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """The rays of a batch in world space: (R, 3) origins and directions."""
    R, T = batch.T_to_world[:, :3, :3], batch.T_to_world[:, :3, 3]
    rays_o = torch.einsum("bhwc,bdc->bhwd", batch.rays_ori, R) + T[:, None, None]
    rays_d = torch.einsum("bhwc,bdc->bhwd", batch.rays_dir, R)
    return rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)


def render(
    gaussians,
    batch: Batch,
    container,
    ior: torch.Tensor,
    env: Environment,
    *,
    front_reflection: bool = True,
    medium: Medium | None = None,
    near_background: bool = True,
    tir: bool = True,
    frame_id: int = 0,
    visible: torch.Tensor | None = None,
) -> dict:
    """Trace up to MAX_BOUNCES segments per ray through `container` filled with a medium of IOR `ior` (0-d).

    front_reflection: add the environment mirrored in the container's outer surface, weighted by Fresnel. The
        reflected ray is not traced further, and the light entering the container is not dimmed.
    medium: fills the container, None for an empty one.
    near_background: a ray that leaves the container goes on to see the Gaussians behind it. Otherwise it sees only
        the environment, as if nothing but the container's content were nearby.
    tir: False ends a ray at total internal reflection, where it sees the environment straight on.
    visible: (N,) bool, the Gaussians to render, see `trace`.

    Returns what upstream `Tracer.render` does, as far as the upstream trainer reads it: `pred_features` [B, H, W, 3],
    the image, `pred_opacity` and `pred_dist` [B, H, W, 1], the opacity of the Gaussians alone and the distance to them
    along the bent ray, `hits_count` [B, H, W, 1] and `mog_visibility` [N, 1], summed over the segments.
    """
    B, H, W = batch.rays_ori.shape[:3]
    device = batch.rays_ori.device

    rays_o, rays_d = world_rays(batch)
    identity = torch.eye(4, device=device).expand(B, 4, 4)

    rgb = torch.zeros(B, H, W, 3, device=device)
    transmittance = torch.ones(B, H, W, 1, device=device)
    inside = torch.zeros(B * H * W, dtype=torch.bool, device=device)  # is the ray inside the container
    active = torch.ones(B * H * W, dtype=torch.bool, device=device)  # is the ray still being traced
    mirror = None  # (pixels showing the container, reflectance, reflected radiance)
    medium_depth = torch.zeros(B * H * W, device=device)  # distance the ray has travelled through the medium
    env_attenuation = torch.ones(B, H, W, 3, device=device)  # of the environment light, by the medium
    distance = torch.zeros(B, H, W, 1, device=device)
    travelled = torch.zeros(B, H, W, 1, device=device)  # length of the ray's earlier segments
    hits_count, visibility = 0, 0

    for bounce in range(MAX_BOUNCES):
        hit, t, normals = container.intersect(rays_o, rays_d)
        hit = hit & active
        if bounce == 0:
            t_max = t  # inf for a camera ray that misses the container: its segment covers the whole scene
        else:  # a ray that has just left the container
            t_max = torch.where(hit, t, (BEYOND if near_background else 0.0) * active)

        segment = Batch(rays_ori=rays_o.view(B, H, W, 3), rays_dir=rays_d.view(B, H, W, 3), T_to_world=identity)
        segment_medium = None
        if medium is not None and inside.any():
            # the rays outside the container get a medium that does nothing
            color, sigma_attn, sigma_bs = (x * inside.unsqueeze(-1) for x in medium(F.normalize(rays_d, dim=-1)))
            segment_medium = [x.view(B, H, W, -1).squeeze(-1) for x in (color, sigma_attn, sigma_bs, medium_depth)]
            env_attenuation = env_attenuation * torch.exp(-sigma_attn * t_max.unsqueeze(-1)).view(B, H, W, 3)
            medium_depth = medium_depth + inside * t_max
        out = trace(gaussians, segment, t_max.view(B, H, W), segment_medium, frame_id, visible)
        rgb = rgb + transmittance * out["pred_features"]
        distance = distance + transmittance * (out["pred_dist"] + out["pred_opacity"] * travelled)
        transmittance = transmittance * (1 - out["pred_opacity"])
        hits_count = hits_count + out["hits_count"]
        visibility = visibility + out["mog_visibility"]

        active = hit  # a ray that did not reach the container is finished
        if not active.any():
            break

        # bend the rays that reached the surface and move them onto it
        eta = torch.where(inside, ior, 1 / ior)
        normals = face_forward(rays_d, normals)
        if bounce == 0 and front_reflection:
            reflectance = fresnel(rays_d, normals, eta).view(B, H, W, 1)
            mirror = hit.view(B, H, W, 1), reflectance, env.radiance(reflect(rays_d, normals)).view(B, H, W, 3)
        new_d, is_tir = refract(rays_d, normals, eta)
        if not tir:
            hit = active = hit & ~is_tir
        new_o = rays_o + rays_d * t.unsqueeze(-1) + new_d * SURFACE_OFFSET
        travelled = travelled + torch.where(hit, t, 0.0).view(B, H, W, 1)
        rays_o = torch.where(hit.unsqueeze(-1), new_o, rays_o)
        rays_d = torch.where(hit.unsqueeze(-1), new_d, rays_d)
        inside = inside ^ (hit & ~is_tir)  # a reflected ray stays on its side

    # what the Gaussians leave uncovered shows the environment in the direction the ray ends up travelling
    rgb = rgb + transmittance * linear_to_srgb(env_attenuation * env.radiance(rays_d).view(B, H, W, 3))
    if mirror is not None:
        on_container, reflectance, reflected = mirror
        mixed = linear_to_srgb((1 - reflectance) * srgb_to_linear(rgb) + reflectance * reflected)
        rgb = torch.where(on_container, mixed, rgb)

    return {
        "pred_features": rgb,
        "pred_opacity": 1 - transmittance,
        "pred_dist": distance,
        "hits_count": hits_count,
        "mog_visibility": visibility,
    }
