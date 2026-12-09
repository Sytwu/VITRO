import numpy as np
import torch

from vitro.cameras import fibonacci_sphere
from vitro.mesh import fuse, to_mesh, view_basis

RADIUS = 0.3


def sphere_views(centre, half, n_views, size=96):
    """Orthographic depth images of a sphere of RADIUS at `centre`, laid out as extract_mesh's views."""
    pixel = (torch.arange(size) + 0.5) / size * 2 - 1
    y, x = torch.meshgrid(-pixel, pixel, indexing="ij")
    for forward in fibonacci_sphere(n_views):
        right, up = view_basis(forward)
        offset = half * (x[..., None] * right + y[..., None] * up)  # ray start, relative to the centre, minus forward
        across = offset.norm(dim=-1)
        along = (RADIUS**2 - across**2).clamp(min=0).sqrt()
        depth = torch.where(across < RADIUS, 2 * half - along, torch.inf)
        yield forward, right, up, depth, torch.full((size, size, 3), 0.25)


def test_fuse_to_mesh_recovers_sphere():
    centre, half = torch.tensor([0.1, -0.2, 0.3]), 0.5
    distance, colours = fuse(sphere_views(centre, half, 32), centre, half, resolution=48)
    mesh = to_mesh(distance, colours, centre, half)
    radii = np.linalg.norm(mesh.vertices - centre.numpy(), axis=1)
    assert abs(radii.mean() - RADIUS) < 0.02 and radii.std() < 0.02
    assert np.allclose(mesh.visual.vertex_colors[:, :3], 63, atol=1)
