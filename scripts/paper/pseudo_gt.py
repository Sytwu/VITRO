"""Score a Controlled-scene reconstruction against its pseudo ground truth (the object captured without container).

    python scripts/paper/pseudo_gt.py CKPT CLEAN_SCENE --out DIR [--mesh object.ply] [--yaws 1] [--cut-below Z]

Geometry: the object mesh of the run (tools/extract_mesh.py, default <ckpt dir>/object.ply) is aligned to
pseudo_gt/object.ply. Both captures share the board's metric frame with z up, so the alignment is rigid and turns
only about z: centroids matched, then trimmed point-to-point ICP from --yaws starting headings (1: no turn, the
object sits at about the same place and heading in both captures). --cut-below drops the points of the run below
that height first (a stand under the object). Metrics are taken on the run's points inside the pseudo-GT box (+5%):
accuracy, completeness, chamfer (their mean, where vitro.metrics.chamfer takes their sum) and
fscore@0.01/0.02/0.05, in scene units (dm, so chamfer * 100 = mm).

Images: the objects of both checkpoints are rendered with straight rays at the clean capture's test views (moved
into the run's frame by the alignment). Inside the pseudo-GT object (opacity > 0.5):
    photo, photo_cc     run against the photo, raw and after one affine colour correction fitted over all views
    render, render_union  run against the pseudo-GT render (render_union: over both objects)
    gt_photo            pseudo-GT render against the photo
    obj, obj_cc, obj_gain  run against the photo cut out by the pseudo-GT alpha, over both objects (run: opacity >
                        0.1, so haze counts), in their box grown by 15%, obj_gain after a per-channel gain per view
    iou_alpha, excess_alpha, hollow_alpha  soft silhouette overlap of the run's opacity a and the pseudo-GT object g:
                        sum(ag) / (sum a + sum g - sum ag), sum(a(1-g)) / sum g, sum((1-a)g) / sum g
Writes everything into <out>/metrics.json. report.html shows it when <out> is <run>/pseudo_gt.
"""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from vitro import HelpFormatter
from vitro.cleanup import object_gaussians
from vitro.metrics import Scores, gain
from vitro.model import load_model
from vitro.scene import SceneDataset, load_scene
from vitro.tracer import trace

SAMPLES = 100_000  # points sampled on each surface
SUBSET = 20_000  # points of the run used to pick the best starting heading
TRIM = 0.8  # ICP fits this fraction of closest pairs
ITERATIONS = 60
THRESHOLDS = (0.01, 0.02, 0.05)  # of the F-score, scene units
BOX_MARGIN = 0.05  # of the pseudo-GT box, for the geometry metrics
PAD = 0.15  # of the object box, for the obj image metrics


def yaw(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The turn about z and the translation that move src onto dst in the least squares sense."""
    cs, cd = src.mean(0), dst.mean(0)
    a, b = src - cs, dst - cd
    rot = yaw(np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]).sum()))
    return rot, cd - rot @ cs


def icp(src: np.ndarray, tree: cKDTree, rot: np.ndarray, trans: np.ndarray):
    """Trimmed ICP from (rot, trans): the refined pair and the mean distance of the kept pairs."""
    for _ in range(ITERATIONS):
        dist, idx = tree.query(src @ rot.T + trans)
        keep = dist <= np.quantile(dist, TRIM)
        rot, trans = kabsch(src[keep], tree.data[idx[keep]])
    dist = tree.query(src @ rot.T + trans)[0]
    return rot, trans, dist[dist <= np.quantile(dist, TRIM)].mean()


def align(ours: np.ndarray, gt: np.ndarray, yaws: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(rot, trans) with gt ~ rot @ ours + trans: the best of `yaws` starting headings, refined on all points."""
    rng = np.random.default_rng(0)
    tree = cKDTree(gt)
    best = None
    for k in range(yaws):
        rot = yaw(2 * np.pi * k / yaws)
        start = gt.mean(0) - rot @ ours.mean(0)
        fit = icp(ours[rng.choice(len(ours), min(SUBSET, len(ours)), replace=False)], tree, rot, start)
        if best is None or fit[2] < best[2]:
            best = fit
    rot, trans, _ = icp(ours, tree, best[0], best[1])
    return rot, trans


def geometry(aligned: np.ndarray, gt: np.ndarray) -> dict:
    """Accuracy, completeness, chamfer and F-scores of the aligned points inside the pseudo-GT box."""
    low, high = gt.min(0), gt.max(0)
    margin = BOX_MARGIN * (high - low)
    inside = aligned[np.all((aligned >= low - margin) & (aligned <= high + margin), axis=1)]
    to_gt = cKDTree(gt).query(inside)[0]
    to_ours = cKDTree(inside).query(gt)[0]
    metrics = {
        "accuracy": float(to_gt.mean()),
        "completeness": float(to_ours.mean()),
        "chamfer": float((to_gt.mean() + to_ours.mean()) / 2),
        "inside_fraction": float(len(inside) / len(aligned)),
    }
    for t in THRESHOLDS:
        p, r = (to_gt < t).mean(), (to_ours < t).mean()
        metrics[f"fscore@{t}"] = float(2 * p * r / max(p + r, 1e-12))
    return metrics


def box(mask: torch.Tensor, pad: float = PAD) -> tuple[slice, slice]:
    """Slices of the box of mask [1, H, W, 1] > 0, grown by `pad` of its size."""
    ys, xs = torch.nonzero(mask[0, ..., 0] > 0, as_tuple=True)
    if len(ys) == 0:
        return slice(None), slice(None)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    dy, dx = int(pad * (y1 - y0)), int(pad * (x1 - x0))
    return slice(max(0, y0 - dy), y1 + dy + 1), slice(max(0, x0 - dx), x1 + dx + 1)


@torch.no_grad()
def image_metrics(ckpt: Path, scene, rot: np.ndarray, trans: np.ndarray, run_scene=None) -> dict:
    """The image and silhouette metrics of the module docstring at the clean capture's test views."""

    def load(path, **kw):
        model = load_model(path, **kw)[0]
        return model, object_gaussians(model)

    def render(model, keep, batch):
        out = trace(model, batch, visible=keep)
        return out["pred_features"].clip(0, 1), out["pred_opacity"]

    gt_model, gt_keep = load(scene.pseudo_gt / "ckpt.pt", scene=scene.root)
    ours_model, ours_keep = load(ckpt, scene=run_scene)
    device = gt_model.device
    rot_t, trans_t = torch.tensor(rot.tolist()), torch.tensor(trans.tolist())
    to_ours = torch.eye(4)  # inverse of x_gt = R x_ours + t
    to_ours[:3, :3], to_ours[:3, 3] = rot_t.T, -rot_t.T @ trans_t
    to_ours = to_ours.to(device)

    dataset = SceneDataset(scene, "test", device=device)
    scores = Scores(device)
    pixels, objs = [], []  # for the colour correction fitted over all views
    ag = a_sum = g_sum = 0.0
    for batch in torch.utils.data.DataLoader(dataset, batch_size=1):
        batch = dataset.get_gpu_batch_with_intrinsics(batch)
        photo = batch.rgb_gt[..., :3]
        gt, gt_alpha = render(gt_model, gt_keep, batch)
        moved = dataclasses.replace(batch, T_to_world=to_ours @ batch.T_to_world)
        ours, ours_alpha = render(ours_model, ours_keep, moved)
        region = (gt_alpha > 0.5).float()
        scores.add("photo", ours, photo, region)
        scores.add("render", ours, gt, region)
        scores.add("render_union", ours, gt, ((gt_alpha > 0.5) | (ours_alpha > 0.5)).float())
        scores.add("gt_photo", gt, photo, region)
        inside = region[0, ..., 0] > 0
        pixels.append((ours[0][inside], photo[0][inside], ours, photo, region))

        cover = ours_alpha.clamp(0, 1)
        obj = ((gt_alpha > 0.5) | (cover > 0.1)).float()
        ys, xs = box(obj)
        o, ref, m, c = (x[:, ys, xs] for x in (ours, photo * gt_alpha.clamp(0, 1), obj, cover))
        scores.add("obj", o, ref, m)
        objs.append((o, ref, m, c))
        sel = (gt_alpha[:, ys, xs] > 0.5)[..., 0]
        scores.add("obj_gain", (gain(o[sel], ref[sel]) * o).clip(0, 1), ref, m)

        a, g = cover.float(), (gt_alpha > 0.5).float()
        ag += (a * g).sum().item()
        a_sum += a.sum().item()
        g_sum += g.sum().item()

    # one affine colour correction per channel over all views: photo ~ a * ours + b
    src = torch.cat([p[0] for p in pixels]).cpu().numpy()
    dst = torch.cat([p[1] for p in pixels]).cpu().numpy()
    fit = [np.polyfit(src[:, k], dst[:, k], 1) for k in range(3)]
    a = torch.tensor([f[0] for f in fit], dtype=torch.float32, device=device)
    b = torch.tensor([f[1] for f in fit], dtype=torch.float32, device=device)
    for _, _, ours, photo, region in pixels:
        scores.add("photo_cc", (a * ours + b).clip(0, 1), photo, region)
    for o, ref, m, c in objs:  # o is colour times cover, so the affine map is a * o + b * cover
        scores.add("obj_cc", (a * o + b * c).clip(0, 1), ref, m)
    return scores.means() | {
        "colour_correction": {"gain": a.tolist(), "bias": b.tolist()},
        "iou_alpha": ag / (a_sum + g_sum - ag),
        "excess_alpha": (a_sum - ag) / g_sum,
        "hollow_alpha": (g_sum - ag) / g_sum,
        "views": len(dataset),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("scene", type=Path, help="the clean/ scene of the same object (data/controlled/SCENE/clean)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, help="object mesh of the run (default <ckpt dir>/object.ply)")
    parser.add_argument("--yaws", type=int, default=1, help="ICP starting headings, evenly spaced from 0")
    parser.add_argument("--cut-below", type=float, help="drop the run's points below this height")
    parser.add_argument("--run-scene", help="the scene CKPT was trained on, if it is no longer where it was")
    args = parser.parse_args()

    scene = load_scene(args.scene)
    if scene.pseudo_gt is None:
        raise SystemExit(f"{args.scene} has no pseudo_gt/: pass a clean/ scene")
    mesh_path = args.mesh or args.ckpt.parent / "object.ply"
    if not mesh_path.exists():
        raise SystemExit(f"{mesh_path} not found: run python tools/extract_mesh.py {args.ckpt}")
    mesh = trimesh.load(mesh_path)
    ours = mesh.sample(SAMPLES, seed=0) if hasattr(mesh, "faces") else np.asarray(mesh.vertices)
    gt = trimesh.load(scene.pseudo_gt / "object.ply").sample(SAMPLES, seed=1)
    if args.cut_below is not None:
        ours = ours[ours[:, 2] >= args.cut_below]

    rot, trans = align(ours, gt, args.yaws)
    metrics = geometry(ours @ rot.T + trans, gt) | {"rotation": rot.tolist(), "translation": trans.tolist()}
    metrics["pseudo_gt_mesh"] = str((scene.pseudo_gt / "object.ply").resolve())  # for the 3D tab of report.html
    metrics |= image_metrics(args.ckpt, scene, rot, trans, args.run_scene)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, (list, dict))}, indent=2))


if __name__ == "__main__":
    main()
