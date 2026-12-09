"""The two priors on the object's shape.

hull: a Gaussian inside the container but outside the object's refracted visual hull (tools/carve_hull.py) sits
    in empty space, so its opacity is a loss.
mask: the silhouettes Ref-IDU cuts from repaired renders of the object alone. The content of the container, seen
    straight without it, should match them (soft IoU), and inside them its colours (L1).

Both weights rise from 0 to 1 over their warmup (`hull.warmup`, `refidu.warmup`), as early on the object has not
found its place yet.
"""

from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy import ndimage

from vitro.cameras import ray_batch
from vitro.container import contains
from vitro.environment import GREY
from vitro.tracer import trace

DEFAULT_MARGIN = 0.02  # hull margin of a hull given as a path, in scene units


class Hull:
    """The hull's point cloud as a solid volume: voxels within `margin` of a point, with the cavities filled.

    The hull is carved from masks that are not exact, so it needs a margin: one too large only weakens the prior,
    one too small removes parts of the object.
    """

    PITCH = 0.008  # size of a voxel, in scene units: a grid of its own, independent of the pitch carve_hull used

    def __init__(self, path, margin: float, device="cuda"):
        points = np.asarray(trimesh.load(path).vertices)
        corner = points.min(0) - margin - 2 * self.PITCH
        size = np.ceil((points.max(0) + margin + 2 * self.PITCH - corner) / self.PITCH).astype(int) + 1
        occupied = np.zeros(size, dtype=bool)
        occupied[tuple(((points - corner) / self.PITCH).astype(int).T)] = True
        grown = ndimage.distance_transform_edt(~occupied, sampling=self.PITCH) <= margin
        self.solid = torch.from_numpy(ndimage.binary_fill_holes(grown)).to(device)
        self.corner = torch.tensor(corner, dtype=torch.float32, device=device)

    def contains(self, points: torch.Tensor) -> torch.Tensor:
        """(N,) bool: whether each of the (N, 3) points is in the volume."""
        size = torch.tensor(self.solid.shape, device=points.device)
        index = ((points - self.corner) / self.PITCH).long()
        in_grid = ((index >= 0) & (index < size)).all(-1)
        i, j, k = torch.minimum(index.clamp(min=0), size - 1).unbind(-1)
        return in_grid & self.solid[i, j, k]


def resolve_hull(conf, scene) -> tuple[Path, float] | None:
    """(path, margin) of the hull prior: `hull.path`, else the training split's hull.

    The margin is `hull.margin`, else the split's `hull_margin` (DEFAULT_MARGIN for a path). None: no hull.
    """
    if conf.hull.path != "scene":
        path, margin = conf.hull.path, DEFAULT_MARGIN
    else:
        split = scene.splits[conf.train.split]
        if split.hull is None:
            return None
        path, margin = split.hull, split.hull_margin if split.hull_margin is not None else DEFAULT_MARGIN
    if conf.hull.margin != "scene":
        margin = conf.hull.margin
    return Path(path), float(margin)


def ramp(step: int, span: tuple[int, int]) -> float:
    """The share of its weight a prior has at `step`: 0 before span[0], rising linearly to 1 at span[1]."""
    start, end = span
    return min(max((step - start) / max(end - start, 1), 0), 1)


def hull_loss(model, hull: Hull, weight: float, step: int, ramp_steps) -> torch.Tensor:
    """Mean opacity of the Gaussians in the container but outside the hull, times the weight and the ramp."""
    positions = model.positions.detach()
    empty = contains(model.container, positions) & ~hull.contains(positions)
    density = model.get_density()
    return weight * ramp(step, ramp_steps) * density[empty].mean() if empty.any() else density.new_zeros(())


def mask_loss(model, views: list[dict], mask_weight: float, color_weight: float, step: int, ramp_steps) -> tuple:
    """(mask, color) losses of one random silhouette: 1 - soft IoU between it and the opacity of the container's
    content seen along its rays, and the L1 distance to the repaired image's colours inside it (0 without weight).

    views: {origins [H, W, 3], directions [H, W, 3], mask [H, W], image [H, W, 3]} per silhouette (vitro.sam).
    """
    view = views[int(torch.randint(len(views), ()))]
    device = model.device
    rays = ray_batch(view["origins"].to(device), view["directions"].to(device))
    content = contains(model.container, model.positions.detach())
    out = trace(model, rays, frame_id=step, visible=content)
    opacity, mask = out["pred_opacity"][0, ..., 0], view["mask"].to(device).float()
    overlap = (opacity * mask).sum()
    loss = mask_weight * (1 - overlap / (opacity.sum() + mask.sum() - overlap))
    color = loss.new_zeros(())
    if color_weight > 0:
        # the repair shows the object on grey, so the render is put on grey too
        colour = out["pred_features"][0] + (1 - out["pred_opacity"][0]) * GREY
        difference = (colour - view["image"].to(device)).abs().mean(-1)
        color = color_weight * (difference * mask).sum() / mask.sum()
    share = ramp(step, ramp_steps)
    return share * loss, share * color
