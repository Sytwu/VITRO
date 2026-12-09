"""The "RVH + color" baseline: opaque flat Gaussians tile the surface of a refracted visual hull.

    python scripts/paper/rvh_color.py HULL.ply OUT_DIR
    python train.py scene=SCENE out=OUT_DIR recipe=rvh_color   (SCENE inside data/, or data=DIR)

HULL.ply holds the voxel centres tools/carve_hull.py writes. Their marching-cubes surface is sampled with at least
300k points, spaced at most 0.01 apart. Each becomes a Gaussian with its short axis along the surface normal,
opacity 0.99 and black colour, written as OUT_DIR/point_cloud.ply. The rvh_color recipe then trains only the
colours, through the same refraction model as VITRO.
"""

import argparse
from pathlib import Path

import numpy as np
import trimesh
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

from vitro import HelpFormatter

MIN_GAUSSIANS = 300_000
MAX_SPACING = 0.01  # scene units
OPACITY = 0.99
FLATNESS = 0.1  # short axis / long axes


def hull_gaussians(centres: np.ndarray) -> np.ndarray:
    """3DGRUT point_cloud.ply vertex records tiling the surface of the voxel centres."""
    pitch = min(np.diff(np.unique(centres[:, i])).min() for i in range(3))
    mesh = trimesh.voxel.ops.points_to_marching_cubes(centres, pitch=pitch)
    n = max(MIN_GAUSSIANS, int(mesh.area / MAX_SPACING**2))
    xyz, face = trimesh.sample.sample_surface(mesh, n, seed=0)
    normal = mesh.face_normals[face]
    helper = np.where(np.abs(normal[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    t1 = np.cross(normal, helper)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(normal, t1)
    quat = Rotation.from_matrix(np.stack([t1, t2, normal], -1)).as_quat()[:, [3, 0, 1, 2]]  # wxyz, z along the normal
    spacing = np.sqrt(mesh.area / n)
    fields = {
        "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
        "opacity": np.full(n, np.log(OPACITY / (1 - OPACITY))),
        "scale_0": np.full(n, np.log(spacing)), "scale_1": np.full(n, np.log(spacing)),
        "scale_2": np.full(n, np.log(FLATNESS * spacing)),
        **{f"rot_{i}": quat[:, i] for i in range(4)},
        **{f"f_dc_{i}": np.zeros(n) for i in range(3)},
        **{f"f_rest_{i}": np.zeros(n) for i in range(45)},
    }  # fmt: skip
    vertices = np.empty(n, dtype=[(k, "f4") for k in fields])
    for k, x in fields.items():
        vertices[k] = x
    print(f"{n} Gaussians on the hull, spacing {spacing:.4f}, area {mesh.area:.3f}, watertight {mesh.is_watertight}")
    return vertices


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("hull", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    vertices = hull_gaussians(np.asarray(trimesh.load(args.hull).vertices))
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / "point_cloud.ply.tmp"
    PlyData([PlyElement.describe(vertices, "vertex")]).write(tmp)
    tmp.rename(args.out / "point_cloud.ply")


if __name__ == "__main__":
    main()
