"""A mesh of the object, to look at its shape in a 3D viewer.

The object's Gaussians (cleanup.py) are seen without the container from directions all around, along parallel rays.
Each view gives the depth of the rays that are at least SOLID opaque. The depths are fused into a truncated signed
distance on a voxel grid, whose zero level is the mesh.
"""

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes

from vitro.cameras import fibonacci_sphere, ray_batch
from vitro.tracer import surface_depth, trace

MARGIN = 1.1  # the grid is this much larger than the box of the Gaussians' centres
TRUNCATION = 4  # the distance is kept up to this many voxels from a surface
PIXELS_PER_VOXEL = 2  # of the depth images
SOLID = 0.5  # a ray shows a surface if it is at least this opaque (lower than evaluate.SOLID: fusion averages it)


def view_basis(forward: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Right and up of an image looking along the unit `forward`."""
    helper = torch.eye(3, device=forward.device)[forward.abs().argmin()]
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, helper), dim=0)
    return right, torch.linalg.cross(right, forward)


def fuse(views, centre: torch.Tensor, half: float, resolution: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Truncated signed distance (positive outside) on a resolution^3 grid filling the cube `centre` +- `half`, and
    the colour seen at each voxel.

    views: (forward, right, up, depth [S, S], colour [S, S, 3]) per image. The image is square and covers `centre`
        +- `half` along `right` and `up`. Its rays are parallel to `forward` and start 2 * half before the centre.
        depth is the distance along the ray, inf where it meets no surface.
    """
    device = centre.device
    axis = torch.linspace(-half, half, resolution, device=device)
    voxels = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)  # about the centre
    truncation = TRUNCATION * 2 * half / (resolution - 1)
    distance, weight = torch.zeros(len(voxels), device=device), torch.zeros(len(voxels), device=device)
    colours, coloured = torch.zeros(len(voxels), 3, device=device), torch.zeros(len(voxels), 1, device=device)
    for forward, right, up, depth, colour in views:
        size = depth.shape[0]
        column = ((voxels @ right / half + 1) / 2 * size).long().clamp(0, size - 1)
        row = ((1 - voxels @ up / half) / 2 * size).long().clamp(0, size - 1)
        signed = depth[row, column] - (voxels @ forward + 2 * half)  # inf on a ray that meets nothing: empty space
        seen = signed > -truncation  # further behind the surface, the view says nothing
        distance += seen * (signed / truncation).clamp(max=1)
        weight += seen
        near = (seen & (signed < truncation))[:, None]
        colours += near * colour[row, column]
        coloured += near
    # what no view sees in front of a surface is inside the object
    distance = torch.where(weight > 0, distance / weight.clamp(min=1), -1.0)
    shape = (resolution,) * 3
    return distance.view(shape), (colours / coloured.clamp(min=1)).view(*shape, 3)


def to_mesh(distance: torch.Tensor, colours: torch.Tensor, centre: torch.Tensor, half: float) -> trimesh.Trimesh:
    """The zero level of the grid of `fuse`, coloured by the nearest voxel."""
    resolution = distance.shape[0]
    vertices, faces, _, _ = marching_cubes(distance.cpu().numpy(), 0.0)
    nearest = np.round(vertices).astype(int).T
    vertex_colours = (255 * colours.cpu().numpy()[nearest[0], nearest[1], nearest[2]]).astype(np.uint8)
    vertices = vertices / (resolution - 1) * 2 * half - half + centre.cpu().numpy()
    return trimesh.Trimesh(vertices, faces, vertex_colors=vertex_colours)


@torch.no_grad()
def extract_mesh(model, keep: torch.Tensor, resolution: int = 256, n_views: int = 64) -> trimesh.Trimesh:
    """The mesh of the Gaussians of the (N,) bool mask `keep`, seen from `n_views` directions."""
    device = model.device
    positions = model.positions[keep]
    low, high = positions.min(0).values, positions.max(0).values
    centre, half = (low + high) / 2, MARGIN * float((high - low).max()) / 2
    size = PIXELS_PER_VOXEL * resolution
    pixel = (torch.arange(size, device=device) + 0.5) / size * 2 - 1
    y, x = torch.meshgrid(-pixel, pixel, indexing="ij")

    def views():
        for forward in fibonacci_sphere(n_views).to(device):
            right, up = view_basis(forward)
            origins = centre - 2 * half * forward + half * (x[..., None] * right + y[..., None] * up)
            out = trace(model, ray_batch(origins, forward.expand(size, size, 3)), visible=keep)
            opacity = out["pred_opacity"][0, ..., 0]
            depth = torch.where(opacity >= SOLID, surface_depth(out)[0, ..., 0], torch.inf)
            yield forward, right, up, depth, out["pred_features"][0].clip(0, 1)

    return to_mesh(*fuse(views(), centre, half, resolution), centre, half)
