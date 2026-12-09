"""Carves the object masks of a training split into the object's refracted visual hull (RVH).

    python tools/carve_hull.py <scene> [--split train]

reads <scene>/masks/object/<frame>.png of the split's frames and writes <scene>/hull_<split>.ply, the centres of the
hull's voxels, and the margin training grows it by (splits.<split>.hull_margin of scene.json). Training then keeps
the container empty outside the hull (hull.weight).

A mask shows the object where the container displaces it, differently in every image, so the hull is carved along
the rays as they bend into the container, with the container and the IOR the scene is trained with. Each image votes
once on every voxel its rays cross: for the object if one of those rays is in the mask, against it otherwise. A voxel
is kept if the share `--vote` of its votes is for the object. Demanding all of them, as carving usually does, leaves
nothing: the masks, the container and the IOR are all slightly wrong.

    cleaning   (on by default) a glass wall mirrors the object, so a mask often has reflections beside it. Each mask
               keeps its largest piece and the pieces centred inside that piece's box, and a mask over twice the
               median area (a wall taken for the object) is left out
    --refine N rounds that shift every mask (by at most --shift pixels) to where it best overlaps the hull seen
               from its view, leave out the views that still overlap far worse than the others, and carve again
               with no tolerance at the share of votes that reproduces the masks best. The margin is then how far
               the masks reach beyond the hull. Without refining it is 0.02

--preset picks the settings the paper used for a kind of data (options given as well win):

    controlled    glass tanks photographed on a board (the default)
    jar           jars and ReNeuS-Real: --no-clean --tolerance 3 --vote 0.8 --refine 0
    synthetic60   synthetic scenes, 60 upper views: --no-clean
    synthetic     synthetic scenes, all views: --no-clean --downscale 1 --tolerance 4 --vote 0.9 --refine 0

An existing hull of the split is overwritten.
"""

import argparse
import math

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy import ndimage
from tqdm import tqdm

from vitro import HelpFormatter
from vitro.cameras import camera_rays
from vitro.container import largest_piece, load_container
from vitro.priors import DEFAULT_MARGIN
from vitro.renderer import SURFACE_OFFSET, face_forward, refract
from vitro.scene import load_scene, read_mask, update_scene

STEPS = 64  # samples of a chord handled at once
VOTES = (1.0, 0.95, 0.9, 0.85, 0.8)  # refine: the shares of votes tried
PRESETS = {  # --preset: the settings of each kind of data, as the paper carved it
    "controlled": {"clean": True, "downscale": 4, "tolerance": 1, "vote": 0.95, "refine": 5},
    "jar": {"clean": False, "downscale": 4, "tolerance": 3, "vote": 0.8, "refine": 0},
    "synthetic60": {"clean": False, "downscale": 4, "tolerance": 1, "vote": 0.95, "refine": 5},
    "synthetic": {"clean": False, "downscale": 1, "tolerance": 4, "vote": 0.9, "refine": 0},
}


def clean(masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The masks without the reflections beside the object, and without those over twice the median area."""
    median = np.median([mask.sum() for mask in masks.values() if mask.any()])
    kept = {}
    for name, mask in masks.items():
        if not mask.any() or mask.sum() > 2 * median:
            continue
        pieces, n = ndimage.label(mask)
        ys, xs = np.nonzero(pieces == 1 + np.argmax(ndimage.sum(mask, pieces, range(1, n + 1))))
        keep = np.zeros(n + 1, bool)
        for k, (cy, cx) in enumerate(ndimage.center_of_mass(mask, pieces, range(1, n + 1)), 1):
            keep[k] = ys.min() <= cy <= ys.max() and xs.min() <= cx <= xs.max()
        kept[name] = keep[pieces]
    return kept


def chords(container, origin, directions, ior: float):
    """Bend the rays into the container: which rays cross it, and the start, direction and length inside of those."""
    origins = origin.expand_as(directions).contiguous()
    enters, t, normals = container.intersect(origins, directions)
    eta = torch.full((len(directions),), 1 / ior, device=directions.device)
    inside, reflected = refract(directions, face_forward(directions, normals), eta)
    start = origins + t.nan_to_num(posinf=0)[:, None] * directions + SURFACE_OFFSET * inside
    leaves, length, _ = container.intersect(start, inside)
    crosses = enters & ~reflected & leaves
    return crosses, start[crosses], inside[crosses], length[crosses]


def voxels(start, direction, length, grid):
    """Walk the chords in steps of half a voxel. Yields (flat index of the voxel, valid), both [rays, STEPS]."""
    corner, pitch, size = grid
    limit = torch.tensor(size, device=start.device)
    for first in range(0, int(length.max() / (0.5 * pitch)) + 1, STEPS):
        t = 0.5 * pitch * torch.arange(first, first + STEPS, device=start.device)
        index = ((start[:, None] + t[None, :, None] * direction[:, None] - corner) / pitch).long()
        valid = (t[None] <= length[:, None]) & ((index >= 0) & (index < limit)).all(-1)
        index = torch.minimum(index.clamp(min=0), limit - 1)
        yield (index[..., 0] * size[1] + index[..., 1]) * size[2] + index[..., 2], valid


def widen(mask: torch.Tensor, tolerance: float) -> torch.Tensor:
    if not tolerance:
        return mask
    return torch.from_numpy(ndimage.distance_transform_edt(~mask.cpu().numpy()) <= tolerance).to(mask.device)


def carve(views, masks, grid, vote: float, tolerance: float) -> torch.Tensor:
    """The largest piece of the voxels that the share `vote` of the views crossing them see on their masks."""
    size = grid[2]
    votes = torch.zeros(math.prod(size), device=grid[0].device)
    votes_object = torch.zeros_like(votes)
    for (start, direction, length, crosses), mask in zip(views, masks):
        on_object = widen(mask, tolerance).view(-1)[crosses]
        seen = torch.zeros_like(votes, dtype=torch.bool)
        seen_object = torch.zeros_like(seen)
        for index, valid in voxels(start, direction, length, grid):
            seen[index[valid]] = True
            seen_object[index[valid & on_object[:, None]]] = True
        votes += seen
        votes_object += seen_object
    hull = ((votes > 0) & (votes_object >= vote * votes)).view(size)
    if not hull.any():
        raise SystemExit(
            "The hull is empty: the masks, the cameras and the container do not agree. Check the masks "
            "(sam_masks.py --overlays), or lower --vote or raise --tolerance"
        )
    # only the largest piece: training protects whatever the hull holds, and a stray voxel would shelter fog
    return torch.from_numpy(largest_piece(hull.cpu().numpy(), np.ones((3, 3, 3)))).to(grid[0].device)


def reproject(hull, view, shape, grid) -> torch.Tensor:
    """The image of the hull seen along a view's bent rays: [H, W], True where a ray crosses it."""
    start, direction, length, crosses = view
    on_hull = torch.zeros(len(start), dtype=torch.bool, device=start.device)
    for index, valid in voxels(start, direction, length, grid):
        on_hull |= (hull.view(-1)[index] & valid).any(1)
    image = torch.zeros(crosses.shape, dtype=torch.bool, device=start.device)
    image[crosses] = on_hull
    return image.view(shape)


def iou(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a & b).sum() / (a | b).sum().clamp(min=1)).item()


def align(image: torch.Tensor, mask: torch.Tensor, radius: int):
    """The shift (dy, dx) of the mask, within `radius` pixels, that best overlaps the image, and that IoU."""
    best = (iou(image, mask), 0, 0)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            score = iou(image, torch.roll(mask, (dy, dx), (0, 1)))
            if score > best[0] + 1e-4:
                best = (score, dy, dx)
    return best


def refine(views, masks, names, cameras, hull, grid, rounds: int, radius: int):
    """Rounds of shifting the masks onto the hull, dropping outlier views and carving again (see the top).
    Returns the hull, the views kept and the margin: the 95th percentile, over the masks' pixels, of their distance
    from the hull's image (0 on it), taken to the scene at the hull's depth. Changes the masks in place."""
    raw = [mask.clone() for mask in masks]
    shifts = [(0, 0)] * len(views)
    keep = list(range(len(views)))
    for round_ in range(rounds):
        scores, new = [], []
        for k, view in enumerate(views):
            score, dy, dx = align(reproject(hull, view, masks[k].shape, grid), raw[k], radius)
            scores.append(score)
            new.append((dy, dx))
        scores = np.array(scores)
        median = np.median(scores[keep])
        spread = 1.4826 * np.median(np.abs(scores[keep] - median))
        new_keep = [k for k in range(len(views)) if scores[k] >= median - 3 * spread]
        done = new == shifts and new_keep == keep
        shifts, keep = new, new_keep
        for k in range(len(views)):
            masks[k] = torch.roll(raw[k], shifts[k], (0, 1))
        best = None
        for vote in VOTES:
            candidate = carve([views[k] for k in keep], [masks[k] for k in keep], grid, vote, 0)
            fit = np.mean([iou(reproject(candidate, views[k], masks[k].shape, grid), masks[k]) for k in keep])
            if best is None or fit > best[0]:
                best = (fit, vote, candidate)
        fit, vote, hull = best
        moved = np.mean([abs(dy) + abs(dx) for dy, dx in shifts])
        print(
            f"round {round_ + 1}: IoU {scores[keep].mean():.3f} (median {median:.3f}), {len(keep)} views kept, "
            f"mean shift {moved:.2f} px, carved at vote {vote}: IoU {fit:.3f}, {int(hull.sum())} voxels"
        )
        if done:
            break
    dropped = [names[k] for k in range(len(views)) if k not in keep]
    print(f"Left out by refining: {', '.join(dropped) or 'none'}")

    corner, pitch, _ = grid
    centre = (torch.nonzero(hull).float().mean(0) + 0.5) * pitch + corner
    beyond = []
    for k in keep:
        image = reproject(hull, views[k], masks[k].shape, grid)
        distance = ndimage.distance_transform_edt(~image.cpu().numpy())[masks[k].cpu().numpy()]
        origin, focal = cameras[k]
        beyond.append(distance * (origin - centre).norm().item() / focal)
    return hull, keep, float(np.percentile(np.concatenate(beyond), 95)) + 0.5 * pitch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("scene", help="directory of the scene")
    parser.add_argument("--split", default="train", help="the training split whose masks to carve")
    parser.add_argument("--ior", type=float, help="default: the scene's")
    parser.add_argument("--pitch", type=float, default=0.006, help="size of a voxel, in scene units")
    parser.add_argument("--preset", choices=list(PRESETS), default="controlled", help="settings for a kind of data")
    parser.add_argument("--downscale", type=int, help="the masks are shrunk by this factor (preset)")
    parser.add_argument("--vote", type=float, help="share of the votes a voxel of the hull needs (preset)")
    parser.add_argument("--tolerance", type=float, help="widen the masks by this many (shrunk) pixels (preset)")
    parser.add_argument("--refine", type=int, help="rounds of refinement, 0 for none (preset)")
    parser.add_argument("--shift", type=int, default=4, help="refine: the largest shift of a mask, in (shrunk) pixels")
    parser.add_argument(
        "--no-clean", dest="clean", action="store_false", default=None, help="carve the masks as they are"
    )
    args = parser.parse_args()
    for key, value in PRESETS[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    scene = load_scene(args.scene)
    if args.split not in scene.splits or args.split == "video":
        raise SystemExit(f"No split {args.split} with images in {scene.root}: it has {', '.join(scene.splits)}")
    split = scene.splits[args.split]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ior = args.ior or scene.ior
    container = load_container(scene, device)

    frames = {frame.name: frame for frame in split.frames}
    full = {name: read_mask(path) for name in frames if (path := scene.mask("object", name)) is not None}
    if not full:
        raise SystemExit(f"No masks/object/<frame>.png of split {args.split}: run tools/sam_masks.py first")
    if args.clean:
        kept = clean(full)
        print(f"Cleaning kept {len(kept)} of {len(full)} masks (left out: empty or over twice the median area)")
        full = kept

    # per image: the paths of its rays inside the container (and which rays cross it), and its mask
    views, masks, names, cameras = [], [], [], []
    for name, mask in tqdm(full.items(), desc=f"Bending the rays of {args.split}"):
        image = Image.fromarray(mask.astype(np.uint8) * 255)
        image = image.resize((image.width // args.downscale, image.height // args.downscale), Image.Resampling.BOX)
        mask = np.asarray(image) > 127
        camera = split.camera.scaled(mask.shape[1], mask.shape[0])
        origin, directions = camera_rays(camera, frames[name].c2w, device)
        crosses, *paths = chords(container, origin, directions, ior)
        if crosses.any():
            views.append((*paths, crosses))
            masks.append(torch.from_numpy(mask).to(device))
            names.append(name)
            cameras.append((origin, camera.fx))
    if not views:
        raise SystemExit("No view's rays cross the container: are the container and the cameras of one scene?")

    bounds = trimesh.load(scene.container, force="mesh", process=False).bounds
    corner = torch.tensor(bounds[0] - 4 * args.pitch, dtype=torch.float32, device=device)
    size = tuple(int(n) for n in np.ceil((bounds[1] - bounds[0] + 8 * args.pitch) / args.pitch) + 1)
    grid = (corner, args.pitch, size)
    hull = carve(views, masks, grid, args.vote, args.tolerance)
    keep, margin = list(range(len(views))), DEFAULT_MARGIN
    if args.refine:
        hull, keep, margin = refine(views, masks, names, cameras, hull, grid, args.refine, args.shift)

    out_path = scene.root / f"hull_{args.split}.ply"
    centres = (torch.nonzero(hull) + 0.5) * args.pitch + corner
    out_path.unlink(missing_ok=True)  # a link into the source data is replaced, not written through
    trimesh.PointCloud(centres.cpu().numpy()).export(out_path)
    update_scene(scene.root, {"splits": {args.split: {"hull_margin": margin}}})
    print(f"{out_path}: {len(centres)} voxels from {len(keep)} of {len(views)} images, margin {margin:.4f}")

    # how well the hull, seen along the same rays, reproduces the masks it was carved from (not widened)
    scores = []
    for k in keep:
        on_hull = reproject(hull, views[k], masks[k].shape, grid)
        both = (on_hull & masks[k]).sum().item()
        scores.append([both / max(n.sum().item(), 1) for n in (on_hull, masks[k], on_hull | masks[k])])
    precision, recall, overlap = np.mean(scores, axis=0)
    print(
        f"Against the masks: precision {precision:.3f}, recall {recall:.3f}, IoU {overlap:.3f} "
        "(low precision: raise --vote. Low recall: lower --vote or raise --tolerance)"
    )


if __name__ == "__main__":
    main()
