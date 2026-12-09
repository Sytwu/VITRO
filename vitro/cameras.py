"""Camera geometry shared by the package and the tools: poses, view directions, rays and projection.

A pose is a camera-to-world 4x4 matrix in OpenGL/NeRF axes: x right, y up, z back, the camera looks along -z.
Directions given as angles have z up and azimuth 0 along +x.
"""

import math

import numpy as np
import torch
from threedgrut.datasets.protocols import Batch

from vitro.scene import Camera


def look_at(eye, target, up) -> np.ndarray:
    """Pose of a camera at `eye` facing `target`, its up as close to `up` as the view allows."""
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, np.cross(right, forward), -forward], axis=1)
    pose[:3, 3] = eye
    return pose


def fibonacci_sphere(n: int) -> torch.Tensor:
    """(n, 3) float32 unit vectors spread evenly over the sphere, on a Fibonacci spiral (computed in float32, as the
    paper's meshes were extracted)."""
    i = torch.arange(n) + 0.5
    z, angle = 1 - 2 * i / n, i * torch.pi * (3 - 5**0.5)
    return torch.stack([(1 - z**2).sqrt() * angle.cos(), (1 - z**2).sqrt() * angle.sin(), z], dim=-1)


def scene_up(c2ws: np.ndarray) -> np.ndarray:
    """The scene's up from (N, 4, 4) poses. Cameras are taken to be held level, so up is the direction most
    orthogonal to their right axes, on the side their up axes point to."""
    up = np.linalg.eigh(c2ws[:, :3, 0].T @ c2ws[:, :3, 0])[1][:, 0]
    return up * np.sign(up @ c2ws[:, :3, 1].sum(0))


def scene_axes(c2ws: np.ndarray) -> np.ndarray:
    """3x3 columns x, y, up of the scene, in which `unit` and `angles` measure azimuth and elevation: azimuth 0 is
    along the world's x (along y if x is up)."""
    up = scene_up(c2ws)
    x = next(v for v in np.eye(3) if abs(v @ up) < 0.9)
    x = x - (x @ up) * up
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(up, x), up], axis=1)


def camera_rays(camera: Camera, c2w, device) -> tuple[torch.Tensor, torch.Tensor]:
    """The origin (3,) and unit directions (H * W, 3) of a camera's rays through the pixel centres."""
    v, u = torch.meshgrid(
        torch.arange(camera.height, device=device) + 0.5, torch.arange(camera.width, device=device) + 0.5, indexing="ij"
    )
    directions = torch.stack(
        [(u - camera.cx) / camera.fx, -(v - camera.cy) / camera.fy, -torch.ones_like(u)], dim=-1
    ).reshape(-1, 3)
    to_world = torch.tensor(np.asarray(c2w), dtype=torch.float32, device=device)
    directions = directions @ to_world[:3, :3].T
    return to_world[:3, 3], directions / directions.norm(dim=-1, keepdim=True)


def ray_batch(origins: torch.Tensor, directions: torch.Tensor) -> Batch:
    """A tracer Batch of world-space rays: origins and directions [H, W, 3] (expanded views are fine)."""
    return Batch(
        rays_ori=origins[None].contiguous(),
        rays_dir=directions[None].contiguous(),
        T_to_world=torch.eye(4, device=origins.device)[None],
    )


def camera_batch(camera: Camera, c2w, device) -> Batch:
    """A tracer Batch of a camera's rays through its pixel centres."""
    origin, directions = camera_rays(camera, c2w, device)
    shape = (camera.height, camera.width, 3)
    return ray_batch(origin.expand(shape), directions.view(shape))


def project(camera: Camera, c2w, points) -> tuple:
    """Pixel coordinates x, y of (N, 3) points and whether each is in front of the camera.
    Takes and returns tensors or arrays alike."""
    if isinstance(points, torch.Tensor):
        to_world = torch.tensor(np.asarray(c2w), dtype=points.dtype, device=points.device)
    else:
        to_world = np.asarray(c2w, dtype=np.float64)
    local = (points - to_world[:3, 3]) @ to_world[:3, :3]
    depth = (-local[:, 2]).clip(1e-6)
    return camera.fx * local[:, 0] / depth + camera.cx, camera.fy * -local[:, 1] / depth + camera.cy, local[:, 2] < 0


def pixel_lookup(camera: Camera, c2w, points: torch.Tensor, height: int, width: int) -> tuple:
    """Row and column (clamped into the image) of the pixel each of the (N, 3) points falls in, and whether it
    falls in the image in front of the camera."""
    x, y, in_front = project(camera, c2w, points)
    row, column = y.floor().long(), x.floor().long()
    seen = in_front & (row >= 0) & (row < height) & (column >= 0) & (column < width)
    return row.clamp(0, height - 1), column.clamp(0, width - 1), seen


def unit(elevation_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit direction of the given elevation and azimuth in degrees."""
    e, a = math.radians(elevation_deg), math.radians(azimuth_deg)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def angles(direction) -> tuple[float, float]:
    """(elevation, azimuth) in degrees of a unit direction, the inverse of `unit`."""
    x, y, z = direction
    return math.degrees(math.asin(np.clip(z, -1, 1))), math.degrees(math.atan2(y, x))
