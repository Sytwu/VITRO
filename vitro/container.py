"""Ray intersection with the container: a triangle mesh (warp BVH) or an analytic sphere.

Both classes expose `bounds` (2, 3) and `centroid` (3,) as numpy arrays, and
`intersect(rays_o, rays_d) -> (hit, t, normals)` for (R, 3) rays: `hit` (R,) bool, `t` (R,) the distance to the
closest hit (inf on a miss) and `normals` (R, 3) the outward surface normals (undefined on a miss).
"""

import logging

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import warp as wp
from scipy import ndimage

from vitro.scene import CONTAINER_MISSING, Scene

T_MIN = 1e-6  # sphere hits closer than this are the surface the ray starts on


@wp.kernel
def _closest_hit(
    mesh: wp.uint64,
    rays_o: wp.array(dtype=wp.vec3),
    rays_d: wp.array(dtype=wp.vec3),
    face: wp.array(dtype=wp.int32),
    t: wp.array(dtype=float),
):
    i = wp.tid()
    query = wp.mesh_query_ray(mesh, rays_o[i], rays_d[i], 1.0e6)
    if query.result:
        face[i] = query.face
        t[i] = query.t


class MeshContainer:
    """A closed triangle mesh with flat face normals."""

    def __init__(self, mesh: trimesh.Trimesh, device: str = "cuda"):
        wp.config.log_level = logging.WARNING  # no init banner
        wp.init()  # once per process, later calls do nothing
        self.bounds = mesh.bounds
        self.centroid = mesh.centroid
        self.vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device=device).contiguous()
        self.faces = torch.tensor(mesh.faces, dtype=torch.int32, device=device).contiguous()
        self.face_normals = torch.tensor(mesh.face_normals, dtype=torch.float32, device=device)
        # warp wraps the torch memory without copying, so the tensors above must outlive the BVH
        self._bvh = wp.Mesh(
            points=wp.from_torch(self.vertices, dtype=wp.vec3),
            indices=wp.from_torch(self.faces.flatten(), dtype=wp.int32),
        )

    def intersect(self, rays_o: torch.Tensor, rays_d: torch.Tensor):
        n = rays_o.shape[0]
        face = torch.full((n,), -1, dtype=torch.int32, device=rays_o.device)
        t = torch.full((n,), float("inf"), device=rays_o.device)
        wp.launch(
            _closest_hit,
            dim=n,
            device=wp.device_from_torch(rays_o.device),
            inputs=[
                self._bvh.id,
                wp.from_torch(rays_o.contiguous(), dtype=wp.vec3),
                wp.from_torch(rays_d.contiguous(), dtype=wp.vec3),
                wp.from_torch(face),
                wp.from_torch(t),
            ],
        )
        return face >= 0, t, self.face_normals[face.clamp(min=0).long()]


def largest_piece(mask: np.ndarray, structure=None) -> np.ndarray:
    """The largest connected piece of a bool mask (of any dimension), all False if the mask is."""
    pieces, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return np.zeros(mask.shape, dtype=bool)
    return pieces == 1 + np.argmax(np.bincount(pieces.ravel())[1:])


def fit_sphere(points) -> tuple[np.ndarray, float]:
    """Centre and radius of the least-squares sphere through (N, 3) points."""
    p = np.asarray(points, dtype=np.float64)
    # |p - c|^2 = r^2  <=>  2 p.c + (r^2 - |c|^2) = |p|^2, linear in c and (r^2 - |c|^2)
    solution, *_ = np.linalg.lstsq(np.hstack([2 * p, np.ones((len(p), 1))]), (p**2).sum(1), rcond=None)
    center = solution[:3]
    return center, float(np.sqrt(solution[3] + center @ center))


class SphereContainer:
    """The least-squares sphere through a mesh's vertices: exact smooth normals where a mesh is faceted."""

    def __init__(self, mesh: trimesh.Trimesh, device: str = "cuda"):
        p = np.asarray(mesh.vertices, dtype=np.float64)
        center, self.radius = fit_sphere(p)
        self.center = torch.tensor(center, dtype=torch.float32, device=device)
        self.bounds = mesh.bounds
        self.centroid = mesh.centroid

        error = np.abs(np.linalg.norm(p - center, axis=1) - self.radius).max() / self.radius
        if error > 1e-2:
            raise ValueError(f"container is marked as a sphere but its vertices deviate from one by {error:.1%}")

    def intersect(self, rays_o: torch.Tensor, rays_d: torch.Tensor):
        # solve |o + t d - c|^2 = r^2 for the smallest t > T_MIN
        oc = rays_o - self.center
        a = (rays_d * rays_d).sum(-1)
        half_b = (rays_d * oc).sum(-1)
        c = (oc * oc).sum(-1) - self.radius**2
        discriminant = half_b * half_b - a * c
        root = torch.sqrt(discriminant.clamp(min=0))
        t_near, t_far = (-half_b - root) / a, (-half_b + root) / a
        t = torch.where(t_near > T_MIN, t_near, t_far)  # the far root when the ray starts inside

        hit = (discriminant >= 0) & (t > T_MIN)
        t = torch.where(hit, t, torch.full_like(t, float("inf")))
        # finite on a miss too: a nan there would come back as a nan gradient through the renderer's torch.where
        normals = (rays_o + rays_d * torch.where(hit, t, 0.0).unsqueeze(-1) - self.center) / self.radius
        return hit, t, normals


def contains(container: MeshContainer | SphereContainer, points: torch.Tensor) -> torch.Tensor:
    """(N,) bool: whether each of the (N, 3) points is inside, i.e. a ray from it crosses the surface an odd number
    of times."""
    direction = F.normalize(torch.tensor([0.3, 0.5, 0.8], device=points.device), dim=0).expand_as(points)
    inside = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    hit = ~inside
    while hit.any():
        hit, t, _ = container.intersect(points, direction)
        inside = inside ^ hit
        points = torch.where(hit.unsqueeze(-1), points + direction * (t.unsqueeze(-1) + 1e-4), points)
    return inside


def load_container(scene: Scene, device: str = "cuda") -> MeshContainer | SphereContainer:
    """The scene's container.ply, as a sphere if `container_shape` is "sphere"."""
    if not scene.container.exists():
        raise FileNotFoundError(CONTAINER_MISSING.format(root=scene.root))
    mesh = trimesh.load(scene.container, force="mesh", process=False)
    return SphereContainer(mesh, device) if scene.sphere else MeshContainer(mesh, device)
