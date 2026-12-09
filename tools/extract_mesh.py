"""Turns the object of a checkpoint into a coloured mesh, to look at its shape in any 3D viewer.

    python tools/extract_mesh.py <run>/ckpt.pt

writes object.ply beside the checkpoint. Any key=value after the checkpoint overrides its config.

The object's Gaussians (vitro/cleanup.py) are seen without the container from `--views` directions around them,
along parallel rays. Each view gives the depth of the rays that are at least half opaque, and the depths are fused
into a truncated signed distance on a grid of `--resolution` voxels a side, whose zero level is the mesh.
"""

import argparse
from pathlib import Path

import numpy as np

from vitro import HelpFormatter
from vitro.cleanup import object_gaussians
from vitro.mesh import extract_mesh
from vitro.model import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("overrides", nargs="*", help="key=value, over the config stored in the checkpoint")
    parser.add_argument("--out", type=Path, help="the mesh to write (default: object.ply beside the checkpoint)")
    parser.add_argument("--scene", help="the scene, if it is no longer where the checkpoint was trained")
    parser.add_argument("--resolution", type=int, default=256, help="voxels along each side of the grid")
    parser.add_argument("--views", type=int, default=64, help="directions the object is seen from")
    parser.add_argument("--force", action="store_true", help="replace the mesh that is already there")
    args = parser.parse_args()

    out_path = args.out or args.checkpoint.parent / "object.ply"
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} exists: pass --force to replace it")
    model, _, _ = load_model(args.checkpoint, args.overrides, scene=args.scene)
    keep = object_gaussians(model)
    mesh = extract_mesh(model, keep, args.resolution, args.views)
    mesh.export(out_path)
    print(
        f"{out_path}: {len(mesh.vertices)} vertices and {len(mesh.faces)} faces from {int(keep.sum())} Gaussians, "
        f"extents {np.round(mesh.extents, 4)}"
    )


if __name__ == "__main__":
    main()
