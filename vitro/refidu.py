"""Ref-IDU: iterative dataset update with references.

Cameras the capture lacks see the object alone, FLUX.2 repairs what they see (shown the nearest photographs as
references), and the silhouettes SAM3 cuts from the repairs supervise the rest of the run through the mask loss.

Each round looks from the `refidu.views` directions of GRID whose render is the haziest, among those within
FRONTIER degrees of a photograph or of a direction already repaired, so the rounds spread out from the capture.
Haze is the mean of 4a(1-a) over the object's pixels, a its opacity: it measures semi-transparent Gaussians,
whatever their colour. A repair is kept when its silhouette stays inside the render's own (grown by DILATE px):
removing haze only shrinks the silhouette, a redrawn pose or a bigger object reaches outside it. How much of it
must stay inside is `refidu.keep_inside` (vitro/configs/vitro.yaml).
"""

import gc
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy import ndimage

from vitro.cameras import angles, camera_batch, look_at, scene_axes, unit
from vitro.cleanup import object_gaussians
from vitro.environment import GREY
from vitro.scene import Camera, Scene, read_mask
from vitro.tracer import trace

SIZE = 1024  # side of the renders, in pixels
FILL = 0.7  # share of the render the hull's diagonal spans
DILATE = 8  # pixels the render's silhouette grows by before a repair is checked against it
FRONTIER = 30  # degrees a new direction may lie from the photographs and the directions done
FLUX_ATTEMPTS = 3  # FLUX.2 runs again after a crash, skipping the repairs it has written
GRID = [(e, a) for e in (0, 15, 30, 45, 60) for a in range(-180, 180, 12)]  # (elevation, azimuth), degrees
HELD = [(e + 7.5, a + 6) for e in (0, 15, 30, 45) for a in range(-180, 180, 12)]  # half a step off GRID: haze only


class Rig:
    """Cameras around the framing hull, at the photographs' mean distance from it, framing it at FILL.

    Directions are (elevation, azimuth) in degrees about the scene's up, azimuth 0 along x (along y if x is up).
    """

    def __init__(self, scene: Scene, split: str, hull_path):
        self.scene = scene
        hull = trimesh.load(hull_path)
        self.centre, extent = hull.bounds.mean(0), float(np.linalg.norm(hull.extents))
        self.frames = sorted(scene.splits[split].frames, key=lambda frame: frame.name)
        poses = np.array([frame.c2w for frame in self.frames])
        eyes = poses[:, :3, 3] - self.centre
        self.radius = float(np.linalg.norm(eyes, axis=1).mean())
        self.eyes = eyes / np.linalg.norm(eyes, axis=1)[:, None]
        self.axes = scene_axes(poses)
        fov = 2 * math.atan(extent / FILL / 2 / self.radius)
        focal = 0.5 * SIZE / math.tan(0.5 * fov)
        self.camera = Camera(SIZE, SIZE, focal, focal, 0.5 * SIZE, 0.5 * SIZE)

    def photographs(self) -> list[tuple[float, float]]:
        """(elevation, azimuth) of each photograph of the split, seen from the hull's centre."""
        return [angles(self.axes.T @ eye) for eye in self.eyes]

    def direction(self, elevation: float, azimuth: float) -> np.ndarray:
        return self.axes @ unit(elevation, azimuth)

    def frame(self, elevation: float, azimuth: float) -> np.ndarray:
        """(4, 4) camera-to-world of the camera looking at the hull's centre from that direction."""
        eye = self.centre + self.radius * self.direction(elevation, azimuth)
        return look_at(eye, self.centre, self.axes[:, 2])

    def render(self, model, keep: torch.Tensor, c2w: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """The Gaussians of the (N,) bool `keep` alone, straight rays: image on GREY [S, S, 3], opacity [S, S, 1]."""
        out = trace(model, camera_batch(self.camera, c2w, model.device), visible=keep)
        opacity = out["pred_opacity"][0]
        return (out["pred_features"][0].clip(0, 1) + (1 - opacity) * GREY).clip(0, 1), opacity

    def write(self, model, keep: torch.Tensor, directions, out_dir, references: int = 3) -> None:
        """The inputs of vitro.flux and vitro.sam: <out>/<i:03d>/{render,opacity,ref<k>}.png and <out>/transforms.json.

        ref<k>.png are the photographs nearest to the direction that have a non-empty object mask, cropped about the
        mask so that the object fills them as it fills the render.
        """
        out_dir = Path(out_dir)
        frames = []
        for index, (elevation, azimuth) in enumerate(directions):
            folder = out_dir / f"{index:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            c2w = self.frame(elevation, azimuth)
            frames.append({"name": folder.name, "elevation": elevation, "azimuth": azimuth, "c2w": c2w.tolist()})
            image, opacity = self.render(model, keep, c2w)
            save(image, folder / "render.png")
            save(opacity[..., 0], folder / "opacity.png")

            for k, (i, mask) in enumerate(self.nearest_references(elevation, azimuth, references)):
                ys, xs = np.nonzero(mask)
                side = int(max(ys.max() - ys.min(), xs.max() - xs.min()) / FILL) // 2
                y, x = int(ys.mean()), int(xs.mean())
                photo = Image.open(self.scene.root / "images" / f"{self.frames[i].name}.png").convert("RGB")
                photo = photo.crop((x - side, y - side, x + side, y + side))
                photo.resize((SIZE, SIZE), Image.LANCZOS).save(folder / f"ref{k}.png")
        with open(out_dir / "transforms.json", "w") as f:
            json.dump({"camera": asdict(self.camera), "frames": frames}, f, indent=1)

    def nearest_references(self, elevation: float, azimuth: float, k: int) -> list[tuple[int, np.ndarray]]:
        """(frame index, object mask) of the k photographs nearest to the direction whose object mask is not empty."""
        found = []
        for i in np.argsort(-self.eyes @ self.direction(elevation, azimuth)):
            if len(found) == k:
                break
            path = self.scene.mask("object", self.frames[i].name)
            if path is not None and (mask := read_mask(path)).any():
                found.append((i, mask))
        return found


def save(image: torch.Tensor, path) -> None:
    """An image in [0, 1], [H, W] or [H, W, 3], as an 8-bit PNG."""
    Image.fromarray((image * 255).round().byte().cpu().numpy()).save(path, compress_level=1)


def haze(opacity: torch.Tensor) -> float:
    """Mean of 4a(1-a) over the opacities a > 0.05: 0 for a crisp object, 1 for an evenly half-transparent one."""
    a = opacity[opacity > 0.05]
    return float((4 * a * (1 - a)).mean()) if a.numel() else 0.0


def haze_views(model, keep, scene: Scene, hull_path, directions, split: str, save_dir=None) -> list[float]:
    """Haze of the object seen from each direction by the Rig of `hull_path` (+ <save_dir>/<i:03d>/opacity.png)."""
    rig = Rig(scene, split, hull_path)
    scores = []
    with torch.no_grad():
        for index, direction in enumerate(directions):
            _, opacity = rig.render(model, keep, rig.frame(*direction))
            if save_dir is not None:
                folder = Path(save_dir) / f"{index:03d}"
                folder.mkdir(parents=True, exist_ok=True)
                save(opacity[..., 0], folder / "opacity.png")
            scores.append(haze(opacity))
    return scores


def pick(scores, done, k: int) -> list[tuple[float, float]]:
    """The k haziest directions of GRID (scores in GRID order) not done yet, within FRONTIER degrees of one that is."""
    grid = np.stack([unit(*g) for g in GRID])
    gap = np.degrees(np.arccos(np.clip(grid @ np.stack([unit(*d) for d in done]).T, -1, 1))).min(1)
    eligible = (gap > 1) & (gap <= FRONTIER)
    return [GRID[i] for i in np.argsort(-np.asarray(scores)) if eligible[i]][:k]


def keep_inside(folder, share: float) -> tuple[list, list]:
    """The packed views of <folder>/edit_masks.pt whose silhouette has `share` of it inside the render's (0 keeps
    all), and per camera (name, share inside, or None where SAM3 found nothing)."""
    folder = Path(folder)
    frames = json.loads((folder / "transforms.json").read_text())["frames"]
    pack, views, log = iter(torch.load(folder / "edit_masks.pt")), [], []
    for frame in frames:  # vitro.sam packs the cameras in this order, leaving out the empty ones
        camera = folder / frame["name"]
        mask = read_mask(camera / "edit_mask.png")
        if not mask.any():
            log.append((frame["name"], None))
            continue
        view = next(pack)
        render = read_mask(camera / "opacity.png")
        inside = float((mask & ndimage.binary_dilation(render, iterations=DILATE)).sum() / mask.sum())
        log.append((frame["name"], inside))
        if inside >= share:
            views.append(view)
    if next(pack, None) is not None:
        raise RuntimeError(f"{folder}/edit_masks.pt does not match its edit masks")
    return views, log


def run_round(model, scene: Scene, conf, hull_path, out_dir, done) -> tuple[list[dict], list, float]:
    """One Ref-IDU round in out_dir: (kept silhouettes, directions repaired, mean GRID haze).

    done: the directions repaired by earlier rounds (the caller adds the returned ones). FLUX.2 and SAM3 run as
    subprocesses so that their memory is gone when training resumes. Writes <out_dir>/round.json.
    """
    out_dir, c = Path(out_dir), conf.refidu
    shutil.rmtree(out_dir, ignore_errors=True)  # a run trained again into the same out: no stale repairs
    rig = Rig(scene, conf.train.split, hull_path)
    with torch.no_grad():
        model.build_acc(rebuild=True)
        keep = object_gaussians(model)
        scores = [haze(rig.render(model, keep, rig.frame(*g))[1]) for g in GRID]
        directions = pick(scores, rig.photographs() + list(done), c.views)
        if not directions:  # every direction near the capture is repaired already
            return [], [], float(np.mean(scores))
        rig.write(model, keep, directions, out_dir, references=c.ref_photos)
    gc.collect()
    torch.cuda.empty_cache()  # FLUX.2 needs nearly all of a 24 GB GPU

    flux = [sys.executable, "-m", "vitro.flux", str(out_dir), "--object", scene.object_prompt]
    flux += ["--container", scene.container_prompt]
    # FLUX.2 fills a 24 GB card to within a few MB: expandable segments, so that memory freed between views is reusable
    env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", **os.environ}
    if not any(subprocess.run(flux, env=env).returncode == 0 for _ in range(FLUX_ATTEMPTS)):
        raise RuntimeError(f"vitro.flux failed {FLUX_ATTEMPTS} times on {out_dir}")
    sam = [sys.executable, "-m", "vitro.sam", str(out_dir), "--prompt", scene.object_prompt]
    if subprocess.run(sam).returncode != 0:
        raise RuntimeError(f"vitro.sam failed on {out_dir}")

    views, inside = keep_inside(out_dir, c.keep_inside)
    with open(out_dir / "round.json", "w") as f:
        json.dump({"directions": directions, "inside": inside}, f)
    return views, directions, float(np.mean(scores))
