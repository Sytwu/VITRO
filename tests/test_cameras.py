import numpy as np
import torch

from vitro.cameras import angles, camera_rays, fibonacci_sphere, look_at, project, scene_up, unit
from vitro.scene import Camera

CAMERA = Camera(40, 30, 35.0, 35.0, 20.0, 15.0)


def test_look_at():
    eye, target = np.array([2.0, 1.0, 0.5]), np.array([0.1, -0.2, 0.0])
    pose = look_at(eye, target, [0, 0, 1])
    assert np.allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3)) and np.isclose(np.linalg.det(pose[:3, :3]), 1)
    assert np.allclose(-pose[:3, 2], (target - eye) / np.linalg.norm(target - eye))  # looks along -z
    assert pose[2, 1] > 0 and abs(pose[2, 0]) < 1e-12  # held level, z up
    x, y, front = project(CAMERA, pose, target[None])
    assert np.allclose([x[0], y[0]], [20, 15]) and front[0]


def test_rays_and_projection_agree():
    pose = look_at([1.5, -1.0, 0.8], [0, 0, 0], [0, 0, 1])
    origin, directions = camera_rays(CAMERA, pose, "cpu")
    assert directions.shape == (40 * 30, 3) and torch.allclose(directions.norm(dim=-1), torch.ones(1200))
    points = origin + 2.0 * directions  # a point on each pixel's ray projects to the pixel centre
    x, y, front = project(CAMERA, pose, points)
    v, u = torch.meshgrid(torch.arange(30) + 0.5, torch.arange(40) + 0.5, indexing="ij")
    assert front.all() and torch.allclose(x, u.flatten(), atol=1e-3) and torch.allclose(y, v.flatten(), atol=1e-3)
    assert np.allclose(project(CAMERA, pose, points.double().numpy())[0], x.numpy(), atol=1e-3)


def test_scene_up():
    poses = np.stack([look_at(3 * unit(e, a), [0, 0, 0], [0, 0, 1]) for e in (5, 30) for a in range(0, 360, 40)])
    assert np.allclose(scene_up(poses), [0, 0, 1])
    flipped = poses.copy()
    flipped[:, :3, :3] = np.diag([1, 1, -1]) @ poses[:, :3, :3]  # the world mirrored: up is -z
    assert np.allclose(scene_up(flipped), [0, 0, -1])


def test_directions():
    for elevation, azimuth in [(0, 0), (30, -150), (-45, 90), (89, 12)]:
        d = unit(elevation, azimuth)
        assert np.isclose(np.linalg.norm(d), 1) and np.allclose(angles(d), (elevation, azimuth))
    sphere = fibonacci_sphere(200).numpy()
    assert np.allclose(np.linalg.norm(sphere, axis=1), 1) and np.abs(sphere.mean(0)).max() < 0.01
