"""Fits the container of a scene to its silhouettes in the training images and writes <scene>/container.ply.

    python tools/fit_container.py <scene> --shape cube [--ior 1.333]

The silhouette of the container in each training image comes from, by what the scene has:

    masks/container/    made by `tools/sam_masks.py <scene> --prompt "<the container>" --name container`
    image - background  where the image differs from the scene's env.exr

The silhouettes are carved into voxels, each image voting on the voxels it sees, and the shape is fitted to the
voxels that keep `--vote` of their votes: an oriented box (cube), a sphere, a cylinder, or their convex hull (mesh).
Carving leaves too much where few cameras look from, so the shape is then moved, turned and stretched until its own
silhouettes match the given ones best. Every shape is convex, and so is every silhouette made to be.

A tank that is not filled to the rim: `--water-level FRAC` moves the box's top face down to FRAC of its height (read
off side views), so that the container is the water only, and keeps the uncut box as container_full.ply. Run again
with another FRAC to cut container_full.ply anew without fitting again.
"""

import argparse

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from vitro import HelpFormatter
from vitro.cameras import camera_rays, pixel_lookup, project
from vitro.container import fit_sphere, largest_piece
from vitro.environment import Environment, linear_to_srgb
from vitro.scene import load_scene, read_mask, update_scene

RESOLUTION = 160  # voxels along each side of the carved volume
DIFFERENCE = 0.06  # a pixel shows the container if it differs from the background by more than this
TRIM = 99.5  # the faces of the box, and the radius of the sphere, leave this percentile of the voxels inside
FIT_SIZE = 256  # the silhouettes are compared at about this many pixels a side


def convex(points: np.ndarray, height: int, width: int) -> np.ndarray:
    """[H, W] bool, the convex hull of the (N, 2) points (x, y) drawn on an image."""
    hull = Image.new("L", (width, height), 0)
    ImageDraw.Draw(hull).polygon([tuple(p) for p in points[ConvexHull(points).vertices].tolist()], fill=1)
    return np.array(hull) > 0


def tidy(mask: np.ndarray) -> np.ndarray:
    """The convex hull of the mask's largest piece, after removing specks and closing gaps."""
    mask = ndimage.binary_closing(ndimage.binary_opening(mask, iterations=1), iterations=2)
    if not mask.any():
        return mask
    ys, xs = np.nonzero(largest_piece(mask))
    return convex(np.stack([xs, ys], axis=1), *mask.shape)


def silhouettes(scene, device) -> tuple[list, str]:
    """(camera, c2w, [H, W] bool mask) for each training image with a silhouette, and where they came from."""
    split = scene.splits["train"]
    paths = {frame.name: scene.mask("container", frame.name) for frame in split.frames}
    from_masks = any(paths.values())
    if not from_masks and scene.env_map is None:
        raise SystemExit(
            "The scene has neither container masks nor an env.exr to tell the container from. Segment it first:\n"
            f'    python tools/sam_masks.py {scene.root} --prompt "<the container>" --name container'
        )
    env = None if from_masks else Environment(scene.env_map, None, device)
    views = []
    for frame in tqdm(split.frames, desc="Reading the silhouettes"):
        if from_masks:
            if paths[frame.name] is None:
                continue  # removed in the review of the masks
            mask = read_mask(paths[frame.name])
        else:
            image = np.asarray(Image.open(frame.image).convert("RGB")) / 255
            _, directions = camera_rays(split.camera, frame.c2w, device)
            background = linear_to_srgb(env.radiance(directions)).clip(0, 1).view(*image.shape).cpu().numpy()
            mask = np.abs(image - background).max(-1) > DIFFERENCE
        if mask.any():
            camera = split.camera.scaled(mask.shape[1], mask.shape[0])  # a mask may be of another size than the image
            views.append((camera, frame.c2w, torch.from_numpy(tidy(mask)).to(device)))
    return views, "masks/container" if from_masks else "the difference from env.exr"


def carve(views, centre: torch.Tensor, half: torch.Tensor, vote: float) -> torch.Tensor:
    """The centres of the voxels of the box `centre` +- `half` that enough of the views see inside the silhouette."""
    axes = [torch.linspace(float(c - h), float(c + h), RESOLUTION, device=centre.device) for c, h in zip(centre, half)]
    voxels = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    inside = torch.zeros(len(voxels), device=centre.device)
    for camera, c2w, mask in views:
        height, width = mask.shape
        row, column, visible = pixel_lookup(camera, c2w, voxels, height, width)
        inside += visible & mask[row, column]  # off the image: not inside
    return voxels[inside >= vote * len(views)]


def cylinder_axis(extents: np.ndarray) -> int:
    """The axis of a cylinder of these box extents: the side whose other two are most alike."""
    return int(np.argmin([abs(extents[i - 1] - extents[i - 2]) / (extents[i - 1] + extents[i - 2]) for i in range(3)]))


def fit(voxels: np.ndarray, shape: str, spacing: float) -> trimesh.Trimesh:
    """The shape around the voxel centres, which lie about half a voxel inside the surface."""
    if shape in ("cube", "cylinder"):
        to_box, _ = trimesh.bounds.oriented_bounds(voxels)
        local = trimesh.transform_points(voxels, to_box)
        low, high = np.percentile(local, 100 - TRIM, axis=0), np.percentile(local, TRIM, axis=0)
        if shape == "cube":
            mesh = trimesh.creation.box(extents=high - low + spacing)
            mesh.apply_translation((low + high) / 2)
        else:
            axis, centre = cylinder_axis(high - low), (low + high) / 2
            across = [i for i in range(3) if i != axis]
            radius = np.percentile(np.linalg.norm(local[:, across] - centre[across], axis=1), TRIM) + spacing / 2
            mesh = trimesh.creation.cylinder(radius=radius, height=high[axis] - low[axis] + spacing, sections=256)
            mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], np.eye(3)[axis]))
            mesh.apply_translation(centre)
        return mesh.apply_transform(np.linalg.inv(to_box))
    if shape == "sphere":
        centre, _ = fit_sphere(voxels)
        radius = np.percentile(np.linalg.norm(voxels - centre, axis=1), TRIM) + spacing / 2
        return trimesh.creation.icosphere(subdivisions=4, radius=radius).apply_translation(centre)
    return trimesh.convex.convex_hull(voxels)


def refine(mesh: trimesh.Trimesh, views, shape: str) -> tuple[trimesh.Trimesh, float]:
    """Move, turn and stretch the shape until its silhouettes overlap the given ones most. Returns it with the mean IoU.

    A box is stretched along its own axes, a cylinder along and across its axis, a sphere evenly, a mesh along the
    axes of the scene.
    """
    to_local = trimesh.bounds.oriented_bounds(mesh.vertices)[0] if shape in ("cube", "cylinder") else np.eye(4)
    to_local[:3, 3] = -to_local[:3, :3] @ mesh.bounds.mean(0)  # the centre of the shape at the origin
    local, size = trimesh.transform_points(mesh.vertices, to_local), np.linalg.norm(mesh.extents)
    if shape == "cylinder":  # one stretch across the axis keeps it round: x[1] is unused
        axis = cylinder_axis(np.ptp(local, axis=0))
        stretch = [2 if i == axis else 0 for i in range(3)]
    small = []  # the views with their masks shrunk
    for camera, c2w, mask in views:
        step = max(1, max(mask.shape) // FIT_SIZE)
        shrunk = mask[::step, ::step].cpu().numpy()
        small.append((camera.scaled(shrunk.shape[1], shrunk.shape[0]), c2w, shrunk))

    def placed(x):  # x: the logarithm of the stretch, the shift in sizes of the shape, and a rotation vector
        scale = np.exp(x[0] if shape == "sphere" else x[stretch] if shape == "cylinder" else x[:3])
        turned = Rotation.from_rotvec(x[6:]).apply(local * scale) + size * x[3:6]
        return trimesh.transform_points(turned, np.linalg.inv(to_local))

    def miss(x):
        vertices, total = placed(x), 0.0
        for camera, c2w, mask in small:
            u, v, _ = project(camera, c2w, vertices)
            shown = convex(np.stack([u, v], axis=1), *mask.shape)
            total += (shown & mask).sum() / max((shown | mask).sum(), 1)
        return 1 - total / len(small)

    # the first steps are a tenth of the shape's size: the default ones are too small to leave the start
    options = {"initial_simplex": np.vstack([np.zeros(9), 0.1 * np.eye(9)]), "xatol": 1e-4, "fatol": 1e-5}
    options["maxiter"] = 3000
    with tqdm(total=options["maxiter"], desc="Fitting the silhouettes (stops when settled)") as bar:
        best = minimize(miss, np.zeros(9), method="Nelder-Mead", options=options, callback=lambda _: bar.update())
    return trimesh.Trimesh(placed(best.x), mesh.faces), 1 - best.fun


def cut_at_water(box: trimesh.Trimesh, fraction: float) -> trimesh.Trimesh:
    """The box with its top face (z up) moved down its vertical edges to `fraction` of its height."""
    vertices = np.asarray(box.vertices).copy()
    if len(vertices) != 8:
        raise SystemExit("--water-level cuts a box only (--shape cube)")
    top = vertices[:, 2] > np.median(vertices[:, 2])
    for i in np.flatnonzero(top):  # along the vertical edge, from the bottom corner under it
        j = np.flatnonzero(~top)[np.argmin(np.linalg.norm(vertices[~top, :2] - vertices[i, :2], axis=1))]
        vertices[i] = vertices[j] + fraction * (vertices[i] - vertices[j])
    return trimesh.Trimesh(vertices, box.faces, process=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("scene", help="directory of the scene")
    parser.add_argument(
        "--shape",
        choices=["cube", "sphere", "cylinder", "mesh"],
        required=True,
        help="cube: any box, mesh: any convex shape",
    )
    parser.add_argument("--ior", type=float, help="IOR of the medium inside, written to scene.json")
    parser.add_argument("--vote", type=float, default=0.9, help="share of the images a voxel must be inside of")
    parser.add_argument("--water-level", type=float, metavar="FRAC", help="cut the box at this fraction of its height")
    parser.add_argument("--force", action="store_true", help="replace the container the scene already has")
    args = parser.parse_args()

    scene = load_scene(args.scene)
    out_path, full_path = scene.root / "container.ply", scene.root / "container_full.ply"
    recut = args.water_level is not None and full_path.exists() and not args.force
    if out_path.exists() and not args.force and not recut:
        raise SystemExit(f"{out_path} exists: pass --force to replace it")

    if recut:
        mesh = trimesh.load(full_path, force="mesh", process=False)
        print(f"Cutting {full_path} again (--force fits a new box)")
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        views, source = silhouettes(scene, device)
        if not views:
            raise SystemExit("No training image has a silhouette of the container")
        # a first, coarse volume around the point the cameras look at; then one that fits what the first has found
        c2ws = torch.tensor(np.array([c2w for _, c2w, _ in views]), dtype=torch.float32, device=device)
        positions, forward = c2ws[:, :3, 3], -c2ws[:, :3, 2]
        across = torch.eye(3, device=device) - forward[:, :, None] * forward[:, None, :]  # closest to all axes
        centre = torch.linalg.solve(across.sum(0), (across @ positions[:, :, None]).sum(0))[:, 0]
        half = 0.5 * (positions - centre).norm(dim=1).mean().expand(3)
        for _ in range(2):
            voxels = carve(views, centre, half, args.vote)
            if len(voxels) < 4:
                raise SystemExit(
                    "Nothing is left of the volume: the silhouettes and the cameras do not agree. Check the masks "
                    "(sam_masks.py --overlays) or lower --vote"
                )
            low, high = voxels.min(0).values, voxels.max(0).values
            spacing = float(2 * half.max() / (RESOLUTION - 1))
            centre, half = (low + high) / 2, 0.6 * (high - low) + spacing
        mesh, iou = refine(fit(voxels.cpu().numpy(), args.shape, spacing), views, args.shape)
        full_path.unlink(missing_ok=True)  # an earlier fit's uncut box, or a link into the source data
        print(
            f"{args.shape} of extents {np.round(mesh.extents, 4)} from {len(views)} silhouettes ({source}): "
            f"its silhouettes overlap them with an IoU of {iou:.3f}"
        )

    if args.water_level is not None:
        if not recut:
            mesh.export(full_path)
        mesh = cut_at_water(mesh, args.water_level)
        print(f"Cut at {args.water_level:.0%} of the box's height, top at z = {mesh.vertices[:, 2].max():.4f}")
    out_path.unlink(missing_ok=True)  # a link into the source data is replaced, not written through
    mesh.export(out_path)
    update_scene(
        scene.root,
        {"container_shape": "sphere" if args.shape == "sphere" else "mesh"} | ({"ior": args.ior} if args.ior else {}),
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
