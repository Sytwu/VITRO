"""Scores a model on the test frames of its scene, and renders its videos.

The test frames are rendered in two modes, saved under <out>/renders/: in_container (mode "full", the scene as
trained) and extracted (mode "object", the object alone without its container, on black). Each image metric
compares a mode with a set of images over a region (see metrics.Scores):

    overall        mode "full"     the test images          valid pixels (masks/valid)
    container      mode "full"     the test images          valid pixels showing the container
    clean_overall  mode "object"   clean/ (RGBA, on black)  valid pixels
    clean_object   mode "object"   clean/                   valid pixels, weighted by the object's alpha

The container's pixels come from masks/matte (the true container) if the frame has one, else from tracing the
model's container. Geometry, against the object's true mesh (object.ply):

    chamfer_*          the centres of the object's Gaussians (cleanup.py) against points spread over the mesh.
                       Centres also fill the inside of the object, which counts against them.
    surface_chamfer_*  the surface the "object" mode shows, located by its depth, against the points where the
                       same camera rays meet the mesh. Needs clean/ (its alpha says where the object is).
"""

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
import trimesh
from torchvision.io import ImageReadMode, read_image

from vitro.cleanup import object_gaussians
from vitro.container import MeshContainer
from vitro.environment import Environment
from vitro.metrics import Scores, chamfer
from vitro.renderer import world_rays
from vitro.scene import SceneDataset, read_mask
from vitro.tracer import surface_depth

RENDERS = {"in_container": "full", "extracted": "object"}  # the test renders: their folder and render mode
# medium_on_white: the mode is not used, the name is special-cased (no_object over a white environment)
VIDEOS = {"in_container": "full", "medium_on_white": "no_object", "extracted": "object"}
VIDEO_FPS = 30
MESH_SAMPLES = 200_000  # points on the object's mesh, for chamfer
SURFACE_SAMPLES = 10_000  # points kept per test frame and per cloud, for surface_chamfer
SOLID = 0.9  # a pixel shows a surface if it is at least this opaque. Below, its depth is a blend


def _batches(dataset: SceneDataset):
    for batch in torch.utils.data.DataLoader(dataset, batch_size=1):
        yield dataset.get_gpu_batch_with_intrinsics(batch)


def _subsample(points: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """SURFACE_SAMPLES of the points, drawn at random."""
    return points[torch.randperm(len(points), device=points.device, generator=generator)[:SURFACE_SAMPLES]]


def _surface_points(batch, render: dict, alpha: torch.Tensor, surface, generator) -> tuple:
    """Sampled points of the surface an "object" render shows (where it is SOLID and the clean alpha has the
    object), and of the true mesh where the same rays meet it, with how many of each there were."""
    rays_o, rays_d = world_rays(batch)
    opacity = render["pred_opacity"].view(-1, 1)
    solid = ((opacity >= SOLID) & (alpha.view(-1, 1) > 0.5))[:, 0]
    shown = rays_o + surface_depth(render).view(-1, 1) * rays_d
    hit, t, _ = surface.intersect(rays_o, rays_d)
    true = rays_o + t[:, None] * rays_d
    return _subsample(shown[solid], generator), _subsample(true[hit], generator), int(solid.sum()), int(hit.sum())


def medium_on_white(model, batch) -> dict:
    """The medium alone in front of a white background: mode no_object with a white environment."""
    env, model.env = model.env, Environment(None, (1.0, 1.0, 1.0), model.device)
    try:
        return model(batch, mode="no_object")
    finally:
        model.env = env


def _timed(model, batch, mode: str) -> tuple[dict, float]:
    torch.cuda.synchronize()
    start = time.perf_counter()
    render = model(batch, mode=mode)
    torch.cuda.synchronize()
    return render, 1000 * (time.perf_counter() - start)


@torch.no_grad()
def evaluate(model, out_dir) -> dict:
    """Render the test frames into <out_dir>/renders/<in_container|extracted>/<name>.png and write the metrics, the
    means and those of each view (`views`), to <out_dir>/metrics.json."""
    out_dir, scene = Path(out_dir), model.scene
    for folder in RENDERS:
        (out_dir / "renders" / folder).mkdir(parents=True, exist_ok=True)

    model.keep = keep = object_gaussians(model)
    object_mesh = trimesh.load(scene.object_mesh, force="mesh") if scene.object_mesh else None
    surface = MeshContainer(object_mesh, model.device) if object_mesh is not None else None  # a ray-mesh intersector
    surface_sampler = torch.Generator(model.device).manual_seed(0)

    dataset = SceneDataset(scene, "test", device=model.device)
    scores, views, frame_ms = Scores(model.device), {}, {mode: [] for mode in RENDERS.values()}
    shown, true, n_shown, n_true = [], [], 0, 0  # surface points: of the "object" mode, and of the object mesh
    for i, (frame, batch) in enumerate(zip(dataset.frames, _batches(dataset))):
        renders = {}
        for folder, mode in RENDERS.items():
            renders[mode], ms = _timed(model, batch, mode)
            if i > 0:  # the first frame also pays for lazy initialisations
                frame_ms[mode].append(ms)
            image = renders[mode]["pred_features"][0].permute(2, 0, 1)
            torchvision.utils.save_image(image, out_dir / "renders" / folder / f"{frame.name}.png")

        full = renders["full"]["pred_features"]
        valid = batch.mask if batch.mask is not None else torch.ones_like(batch.rgb_gt[..., :1])
        view = views[frame.name] = scores.add("overall", full, batch.rgb_gt, valid)
        if (matte := scene.mask("matte", frame.name)) is not None:
            on_container = torch.from_numpy(read_mask(matte)).to(valid)[None, ..., None]
        else:
            on_container = model.container.intersect(*world_rays(batch))[0].view(valid.shape).float()
        view |= scores.add("container", full, batch.rgb_gt, valid * on_container)

        if (clean_path := scene.clean_image(frame.name)) is None:
            continue
        clean = read_image(str(clean_path), ImageReadMode.RGB_ALPHA).to(model.device).permute(1, 2, 0)[None] / 255
        alpha = clean[..., 3:]
        reference = clean[..., :3] * alpha  # on black, as the object mode is rendered
        view |= scores.add("clean_overall", renders["object"]["pred_features"], reference, valid)
        view |= scores.add("clean_object", renders["object"]["pred_features"], reference, valid * alpha)
        if surface is not None:
            render_points, mesh_points, count_render, count_mesh = _surface_points(
                batch, renders["object"], alpha, surface, surface_sampler
            )
            shown.append(render_points)
            true.append(mesh_points)
            n_shown, n_true = n_shown + count_render, n_true + count_mesh

    results = scores.means()
    if object_mesh is not None:
        # the tolerance of precision and recall: 1% of the object's size
        tolerance = 0.01 * float(np.linalg.norm(object_mesh.bounds[1] - object_mesh.bounds[0]))
        on_mesh = np.asarray(trimesh.sample.sample_surface(object_mesh, MESH_SAMPLES, seed=0)[0])
        results |= chamfer(model.positions[keep].cpu().numpy(), on_mesh, tolerance)
        shown, true = (torch.cat(c).cpu().numpy() if c else np.empty((0, 3)) for c in (shown, true))
        if len(shown) and len(true):
            results |= chamfer(shown, true, tolerance, "surface_chamfer")
            results["surface_chamfer_coverage"] = n_shown / n_true  # how much of the object shows as a surface
    results |= {"num_gaussians": model.num_gaussians, "num_gaussians_kept": int(keep.sum())}
    if frame_ms["full"]:
        for key, mode in (("", "full"), ("_extracted", "object")):
            ms = float(np.mean(frame_ms[mode]))
            results |= {f"mean_inference_time_ms{key}": ms, f"fps{key}": 1000 / ms}
    (out_dir / "metrics.json").write_text(json.dumps(results | {"views": views}, indent=2))
    model.keep = None  # it describes the Gaussians as they are now, and training changes them
    return results


@torch.no_grad()
def render_videos(model, out_dir, fps=VIDEO_FPS) -> None:
    """Render the scene's `video` cameras into <out_dir>/renders/video/<name>.mp4 for each of VIDEOS, all with
    the same cameras so that they play in sync (needs ffmpeg). Without a medium, medium_on_white is left out."""
    scene = model.scene
    if "video" not in scene.splits:
        print("The scene has no video split: skipping the video")
        return
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("the video needs ffmpeg on PATH")
    dataset = SceneDataset(scene, "video", device=model.device)
    out_dir = Path(out_dir) / "renders" / "video"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.keep = object_gaussians(model)
    for name, mode in VIDEOS.items():
        if name == "medium_on_white" and not model.conf.medium.enabled:
            continue
        # raw frames in through a pipe. The padding makes both sides even, as the pixel format requires
        encoder = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
            + ["-s", f"{dataset.image_w}x{dataset.image_h}", "-r", str(fps), "-i", "-"]
            + ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", str(out_dir / f"{name}.mp4")],
            stdin=subprocess.PIPE,
        )
        try:
            for batch in _batches(dataset):
                render = medium_on_white(model, batch) if name == "medium_on_white" else model(batch, mode=mode)
                image = render["pred_features"][0]
                encoder.stdin.write((image.clip(0, 1) * 255).round().byte().cpu().numpy().tobytes())
            encoder.stdin.close()
        except BrokenPipeError:
            pass  # ffmpeg stopped: its exit code says so below
        finally:
            if encoder.poll() is None and not encoder.stdin.closed:
                encoder.kill()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed to write {name}.mp4 (exit code {encoder.returncode})")
    model.keep = None
