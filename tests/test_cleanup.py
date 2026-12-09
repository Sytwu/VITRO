from types import SimpleNamespace

import numpy as np
import torch
import trimesh

from vitro.cleanup import object_gaussians
from vitro.container import SphereContainer


def container():
    return SphereContainer(trimesh.creation.icosphere(subdivisions=3, radius=1.0), device="cpu")


def test_shell_and_floaters_dropped():
    rng = np.random.default_rng(0)
    blob = rng.normal(0, 0.08, (2000, 3))  # the object
    shell = rng.normal(size=(1500, 3))
    shell = 0.97 * shell / np.linalg.norm(shell, axis=1, keepdims=True)  # Gaussians on the container's surface
    floaters = rng.uniform(-0.5, 0.5, (20, 3))
    outside = np.array([[2.0, 0, 0], [0, 3.0, 0]])
    positions = torch.tensor(np.concatenate([blob, shell, floaters, outside]), dtype=torch.float32)
    keep = object_gaussians(SimpleNamespace(positions=positions, container=container()))
    assert keep[:2000].float().mean() > 0.99
    assert not keep[2000:3500].any()
    assert keep[3500:3520].float().mean() < 0.5
    assert not keep[3520:].any()


def test_largest_cluster_fallback():
    rng = np.random.default_rng(1)
    # nearly everything sits on the surface: the rule keeps under 20%, so the largest cluster is taken
    shell = rng.normal(size=(3000, 3))
    shell = 0.95 * shell / np.linalg.norm(shell, axis=1, keepdims=True)
    blob = rng.normal(0, 0.03, (200, 3))
    positions = torch.tensor(np.concatenate([shell, blob]), dtype=torch.float32)
    keep = object_gaussians(SimpleNamespace(positions=positions, container=container()))
    assert keep[:3000].float().mean() > 0.9 and not keep[3000:].any()
