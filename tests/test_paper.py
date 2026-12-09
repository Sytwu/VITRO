"""CPU checks of the paper scripts: scoring formulas, pseudo-GT alignment, hull Gaussians, table collection."""

import json

import numpy as np
import torch

import trimesh

from scripts.paper import baselines, collect, pseudo_gt, rvh_color, score_renders
from vitro.scene import Camera


def test_gain_recovers_tint_and_keeps_black():
    torch.manual_seed(0)
    clean = torch.rand(1, 16, 16, 3)
    clean[:, :4] = 0  # black background
    tint = torch.tensor([0.5, 0.8, 1.2])
    render = clean / tint
    sel = clean.sum(-1) > 0
    a = score_renders.gain(render[sel], clean[sel])
    assert torch.allclose(a, tint, atol=1e-5)
    assert torch.all(a * render[:, :4] == 0)


def test_affine_only_on_mask():
    torch.manual_seed(0)
    gt = torch.rand(1, 8, 8, 3)
    pred = 0.5 * gt + 0.1
    mask = torch.zeros(1, 8, 8, 1)
    mask[:, 2:6, 2:6] = 1
    out = score_renders.affine(pred, gt, mask)
    inside = mask[..., 0] > 0
    assert torch.allclose(out[inside], gt[inside], atol=1e-5)
    assert torch.equal(out[~inside], pred[~inside])


def test_icp_recovers_yaw_and_translation():
    rng = np.random.default_rng(0)
    gt = rng.normal(size=(3000, 3)) * [1.0, 0.4, 0.2]  # anisotropic, so the heading is defined
    rot, trans = pseudo_gt.yaw(np.radians(10)), np.array([0.05, -0.03, 0.02])
    ours = (gt - trans) @ rot  # gt = rot @ ours + trans
    found_rot, found_trans = pseudo_gt.align(ours[rng.permutation(len(ours))], gt)
    assert np.allclose(found_rot, rot, atol=1e-6) and np.allclose(found_trans, trans, atol=1e-6)
    metrics = pseudo_gt.geometry(ours @ found_rot.T + found_trans, gt)
    assert metrics["chamfer"] < 1e-6 and metrics["fscore@0.01"] == 1.0 and metrics["inside_fraction"] == 1.0


def test_rvh_color_tiles_the_hull_surface():
    axis = np.arange(-0.1, 0.1001, 0.01)
    centres = np.stack(np.meshgrid(axis, axis, axis), -1).reshape(-1, 3)  # a solid cube of voxel centres
    vertices = rvh_color.hull_gaussians(centres)
    assert len(vertices) == rvh_color.MIN_GAUSSIANS
    xyz = np.stack([vertices[k] for k in "xyz"], -1)
    assert np.abs(xyz).max(1).min() > 0.09  # all on the surface, none inside
    assert np.allclose(1 / (1 + np.exp(-vertices["opacity"])), rvh_color.OPACITY)


def test_collect_means_and_counts(tmp_path):
    def run(dataset, variant, scene, psnr=None, haze=None):
        out = tmp_path / dataset / variant / scene
        (out / "history" / "step_15000").mkdir(parents=True)
        (out / "history" / "step_15000" / "metrics.json").write_text(json.dumps({"mean_psnr_container": 0.0}))
        if psnr is not None:
            (out / "metrics.json").write_text(json.dumps({"mean_psnr_container": psnr}))
        if haze is not None:
            (out / "haze_held").mkdir()
            (out / "haze_held" / "haze.json").write_text(json.dumps(haze))

    run("wild", "system", "a", psnr=20.0, haze=[0.2, 0.4])
    run("wild", "system", "b", psnr=22.0)
    run("wild", "full", "a", psnr=float("nan"))
    lines = collect.table(tmp_path, "4").splitlines()
    assert lines[0].startswith("| Method | ReNeuS-Real PSNR_refr")
    system, full = ([c.strip() for c in line.strip("|").split("|")] for line in lines[2:4])
    assert system == ["VITRO w/o priors", "--", "--", "21.00", "0.300 (1/2)"]
    assert full == ["VITRO", "--", "--", "--", "--"]  # NaN is no value, and step_15000 is not the last evaluation


def test_container_silhouette():
    box = trimesh.creation.box((1.0, 1.0, 1.0))
    camera = Camera(width=64, height=48, fx=40.0, fy=40.0, cx=32.0, cy=24.0)
    c2w = np.eye(4)
    c2w[2, 3] = 4.5  # looking along -z at the box, its front face 4 units away
    mask = baselines.silhouette(np.asarray(box.vertices), np.asarray(box.faces), camera, c2w)
    ys, xs = np.nonzero(mask)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (27, 36, 19, 28)  # +-0.5 / 4 * 40 px = 10 px around the centre
