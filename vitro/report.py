"""report.html: one page to look at a run, beside its metrics.

    python -m vitro.report RUN_DIR     # builds the page again from the run's files, e.g. after pseudo_gt.py

The left side shows the test views in groups (Compare, Layers, Extracted, Video, 3D, and Ref-IDU when the run had
rounds), the right side cards of numbers (Appearance, Geometry, Run, Medium, Cameras, Curves). Every number comes
from the run's own files: metrics.json (vitro.evaluate), tensorboard/, refidu/, and when they were made
pseudo_gt/metrics.json (scripts/paper/pseudo_gt.py) and haze_held/haze.json (scripts/paper/haze.py).

`write` renders what needs the model (the layers, the extracted Gaussians, the medium) into <run>/report/, then
`build` writes report.html from the files.
"""

import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf
from PIL import Image
from scipy import ndimage

from vitro.cleanup import object_gaussians
from vitro.config import from_upstream, rename_scene, scene_dir
from vitro.evaluate import _batches, medium_on_white
from vitro.scene import SceneDataset, load_scene

ASSETS = "report"  # the folder of the page's images and scripts, beside report.html
TEMPLATE = Path(__file__).with_name("report_template.html")
WIDTH = 800  # of the images on the page
LAYERS = {"no_medium": "No medium", "medium_on_white": "Medium on white", "no_object": "No object"}  # rendered here
VIRIDIS = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], float)
SPLAT_SCALE = 1.404  # the tracer's kernel exp(-r^4/18) drawn as the viewer's exp(-r^2/2): about this much wider
MEDIUM_GRID = (64, 128)  # directions (polar angle, azimuth) of the Medium card's maps
GT_POINTS = 6000


@torch.no_grad()
def write(model, out_dir) -> Path:
    """Render the layers of the test views, export the extracted Gaussians and map the medium, then build the page."""
    out_dir = Path(out_dir)
    assets = out_dir / ASSETS
    assets.mkdir(parents=True, exist_ok=True)
    medium = model.conf.medium.enabled
    dataset = SceneDataset(model.scene, "test", device=model.device)
    for frame, batch in zip(dataset.frames, _batches(dataset)):
        for layer in LAYERS if medium else ["no_object"]:
            render = medium_on_white(model, batch) if layer == "medium_on_white" else model(batch, mode=layer)
            image = (render["pred_features"][0].clip(0, 1) * 255).round().byte().cpu().numpy()
            _save(_resize(Image.fromarray(image)), assets / f"{frame.name}_l_{layer}.jpg")

    _write_splat(model, object_gaussians(model), assets / "splat.js")
    run = {"config": OmegaConf.to_container(from_upstream(model.conf), resolve=True), "ior": model.ior.item()}
    if medium:
        run["medium"] = _map_medium(model, assets)
    (assets / "run.json").write_text(json.dumps(run))
    return build(out_dir)


def build(out_dir) -> Path:
    """Write <out_dir>/report.html from the run's files and from <out_dir>/report/ (made by `write`)."""
    out_dir = Path(out_dir)
    assets = out_dir / ASSETS
    run = json.loads((assets / "run.json").read_text())
    conf = OmegaConf.create(run["config"])
    conf.scene = rename_scene(conf.scene)  # a run made before the data folders were renamed
    scene = load_scene(scene_dir(conf))
    metrics = json.loads((out_dir / "metrics.json").read_text())
    pgt_path = out_dir / "pseudo_gt" / "metrics.json"
    pgt = json.loads(pgt_path.read_text()) if pgt_path.exists() else None
    has_gt = scene.object_mesh is not None

    views = []
    for name, scores in sorted(metrics["views"].items()):
        photo = _resize(Image.open(scene.root / "images" / f"{name}.png").convert("RGB"))
        full = _resize(Image.open(out_dir / "renders" / "in_container" / f"{name}.png").convert("RGB"))
        extracted = _resize(Image.open(out_dir / "renders" / "extracted" / f"{name}.png").convert("RGB"))
        images = {"photo": photo, "full": full, "error": _error(photo, full), "object": extracted}
        if has_gt and (clean := scene.clean_image(name)) is not None:
            clean = np.asarray(_resize(Image.open(clean).convert("RGBA")), float)
            images["gt"] = Image.fromarray((clean[..., :3] * clean[..., 3:] / 255).astype(np.uint8))  # on black
            images["xerror"] = _error(images["gt"], extracted)
        for key, image in images.items():
            _save(image, assets / f"{name}_{key}.jpg")
        views.append({"name": name, "rpsnr": scores["psnr_container"], "xpsnr": scores.get("psnr_clean_object")})
    _write_gt_points(scene, pgt, assets / "gt_points.js")

    events = _events(out_dir / "tensorboard")
    rounds = _rounds(out_dir / "refidu", conf.refidu.keep_inside, events, assets)
    video = out_dir / "renders" / "video"
    medium = "medium" in run
    layers = [["full", "Full"], *([f"l_{k}", v] for k, v in LAYERS.items() if medium or k == "no_object")]
    tabs = [
        ["Compare", [["photo", "Photo"], ["full", "In container"], ["error", "Error"]]],
        ["Layers", [*layers, ["object", "Object only"]]],
        ["Extracted", [["object", "Extracted"]] + ([["gt", "GT"], ["xerror", "Error"]] if has_gt else [])],
    ]
    if (video / "in_container.mp4").exists():
        tabs.append(["Video", [["video", "Video"]]])
    tabs.append(["3D", [["splat", "Extracted Gaussians"]]])
    if rounds:
        tabs.append(["Ref-IDU", [["ri_render", "Render (extracted, before repair)"], ["ri_edit", "FLUX.2 repair"],
                                 ["ri_sil", "SAM3 silhouette over the render"]]])  # fmt: skip
    frames = len(scene.splits["video"].frames) if "video" in scene.splits else 0
    data = {
        "title": f"{Path(conf.scene).name} / {conf.recipe} / seed {conf.seed}",
        "steps": conf.train.steps,
        "views": views,
        "tabs": tabs,
        "tables": _tables(metrics, pgt, has_gt, events, rounds, out_dir),
        "medium": run.get("medium"),
        "ior": run["ior"],
        "scene_ior": scene.ior,
        "learn_ior": conf.refraction.learn_ior,
        "gt": has_gt,
        "gtlabel": "GT surface points" if has_gt else "Pseudo-GT surface points",
        "rounds": rounds,
        "inside": conf.refidu.keep_inside,
        "vnote": f"{frames} frames, 30 fps",
        "medium_video": (video / "medium_on_white.mp4").exists(),
        **_curves(events, conf, rounds),
        **_cameras(scene, conf.train.split),
    }
    page = out_dir / "report.html"
    page.write_text(TEMPLATE.read_text().replace("__DATA__", json.dumps(_finite(data))))
    return page


def _tables(m: dict, pgt: dict | None, has_gt: bool, events: dict, rounds: list, out_dir: Path) -> list:
    """The Appearance, Geometry and Run cards: per card rows of [name, value or None, tooltip]."""

    def f(value, spec):
        return None if value is None or not np.isfinite(value) else f"{value:{spec}}"

    obj = ("mean_{}_clean_object", "Extracted against the clean ground truth")
    if pgt is not None:
        m = m | {k: v for k, v in pgt.items() if k.endswith("_obj_gain")}
        obj = ("mean_{}_obj_gain", "Extracted against the pseudo-GT photos (the object without its container), "
                                   "after one gain per colour channel")  # fmt: skip
    elif not has_gt:
        obj = ("", "No ground truth of the object for this scene")
    appearance = [
        [["PSNR_refr", f(m.get("mean_psnr_container"), ".2f"), "In container against the photos, inside the "
          "container's silhouette (dB)"], ["SSIM_refr", f(m.get("mean_ssim_container"), ".3f"), ""],
         ["LPIPS_refr", f(m.get("mean_lpips_container"), ".3f"), ""]],
        [[f"{k}_obj", f(m.get(obj[0].format(k.lower())), s), obj[1]] for k, s in
         (("PSNR", ".2f"), ("SSIM", ".3f"), ("LPIPS", ".3f"))],
    ]  # fmt: skip
    if pgt is not None:  # scene units are dm: x100 is mm
        geometry = [
            [["CD (mm)", f(pgt["chamfer"] * 100, ".2f"), "Chamfer distance of the extracted mesh to the pseudo-GT "
              "mesh, the mean of Acc and Comp"], ["Acc (mm)", f(pgt["accuracy"] * 100, ".2f"), "Mean distance from "
              "the extracted mesh to the pseudo-GT mesh"], ["F1@5mm", f(pgt["fscore@0.05"], ".3f"), "F-score at 5 mm"]],
            [["Comp (mm)", f(pgt["completeness"] * 100, ".2f"), "Mean distance from the pseudo-GT mesh to the "
              "extracted mesh"], ["IoU_alpha", f(pgt["iou_alpha"], ".3f"), "Soft silhouette overlap of the extracted "
              "object's opacity and the pseudo-GT object, on the pseudo-GT test views"]],
        ]  # fmt: skip
    else:
        tau = m.get("surface_chamfer_tau")
        none = "No ground-truth geometry for this scene"
        geometry = [[
            ["CD", f(m.get("surface_chamfer"), ".4f"), "Chamfer distance of the surface the Extracted render shows "
             "(from its depth) to the GT mesh, in scene units (sum of the two mean distances)" if tau else none],
            ["Acc", f(m.get("surface_chamfer_accuracy"), ".4f"), "Mean distance from the shown surface to the GT "
             "mesh, scene units" if tau else none],
            ["F1", f(m.get("surface_chamfer_f1"), ".3f"), f"F-score at tau = {tau:.4f} scene units" if tau else none],
        ]]  # fmt: skip
    minutes = events.get("time/train_minutes")
    run = [[
        ["Gaussians (all / extracted)", f"{m['num_gaussians'] / 1e3:.0f}k / {m['num_gaussians_kept'] / 1e3:.1f}k", ""],
        ["Train time", f"{minutes[-1][1]:.0f} min" if minutes else None, "The training alone, without the "
         "evaluations and the Ref-IDU rounds"],
        ["FPS (all / extracted)", f"{m['fps']:.0f} / {m['fps_extracted']:.0f}" if "fps_extracted" in m else None,
         "Frames per second of the In container and of the Extracted render of a test view"],
    ]]  # fmt: skip
    extra = []
    if (haze := out_dir / "haze_held" / "haze.json").exists():
        extra.append(["Haze (held-out)", f(float(np.mean(json.loads(haze.read_text()))), ".3f"),
                      "Mean haze of the extracted object over held-out directions (scripts/paper/haze.py)"])  # fmt: skip
    if rounds:
        extra += [
            ["Ref-IDU kept (last)", f"{rounds[-1]['kept']} / {rounds[-1]['total']}", "Repairs kept in the last round"],
            ["Rounds", str(len(rounds)), "Ref-IDU rounds at steps " + ", ".join(str(r["step"]) for r in rounds)],
        ]
    if extra:
        run.append(extra)
    return [["Appearance", appearance], ["Geometry (pseudo GT)" if pgt else "Geometry", geometry], ["Run", run]]


def _curves(events: dict, conf, rounds: list) -> dict:
    """The Curves card: plots of the logged scalars, and the expected tags this run did not log."""

    def series(*pairs):
        return [[label, events[tag]] for label, tag in pairs if tag in events]

    densify = conf.gaussians.densify
    plots = [
        {"name": "Loss", "series": series(("L1", "loss/l1/train"), ("SSIM", "loss/ssim/train"), ("hull", "loss/hull"),
                                          ("mask", "loss/mask"), ("color", "loss/color"))},
        {"name": "Train PSNR", "series": series(("PSNR", "train/psnr"))},
        {"name": "Gaussians", "series": series(("all", "train/num_GS")), "band": [densify.start, densify.stop],
         "bandlabel": "densify"},
        {"name": "Medium (mean)", "series": series(("sigma_attn", "medium/sigma_attn"), ("sigma_bs", "medium/sigma_bs"))},
        {"name": "Ref-IDU haze per round", "series": series(("haze", "refidu/haze")), "dots": True},
        {"name": "Ref-IDU kept per round", "series": series(("kept", "refidu/kept")), "dots": True},
    ]  # fmt: skip
    if conf.refraction.learn_ior:
        plots.append({"name": "IOR", "series": series(("IOR", "refraction/ior"))})
    wanted = ["loss/l1/train", "train/psnr", "train/num_GS", "time/train_minutes"]
    wanted += ["medium/sigma_attn"] * conf.medium.enabled + ["loss/hull"] * (conf.hull.weight > 0)
    wanted += ["loss/mask", "refidu/haze"] * bool(conf.refidu.rounds)
    return {
        "plots": [p for p in plots if p["series"]],
        "missing": [tag for tag in wanted if tag not in events],
        "vlines": [r["step"] for r in rounds],
    }


def _events(folder: Path, points=150) -> dict:
    """Scalars of the run's tensorboard log: tag -> [[step, value], ...], thinned to about `points` each."""
    if not folder.is_dir():
        return {}
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    log = EventAccumulator(str(folder), size_guidance={"scalars": 0})
    log.Reload()
    out = {}
    for tag in log.Tags()["scalars"]:
        scalars = log.Scalars(tag)
        scalars = scalars[:: max(1, len(scalars) // points)] if len(scalars) > 2 * points else scalars
        out[tag] = [[s.step, round(s.value, 5)] for s in scalars if np.isfinite(s.value)]
    return out


def _rounds(folder: Path, keep_inside: float, events: dict, assets: Path) -> list:
    """The Ref-IDU rounds in <run>/refidu/<step>/ (vitro.refidu): per view its render, repair and silhouette."""
    steps = sorted(int(p.parent.name) for p in folder.glob("*/round.json"))
    haze = {step: value for step, value in events.get("refidu/haze", [])}
    rounds = []
    for r, step in enumerate(steps):
        views = []
        for name, inside in json.loads((folder / str(step) / "round.json").read_text())["inside"]:
            view = folder / str(step) / name
            render = _resize(Image.open(view / "render.png").convert("RGB"), 512)
            mask = np.asarray(_resize(Image.open(view / "edit_mask.png").convert("L"), 512)) > 127
            edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
            overlay = np.asarray(render, float).copy()
            overlay[mask] = overlay[mask] * 0.6 + np.array([47, 95, 208]) * 0.4
            overlay[edge] = [255, 220, 40]
            _save(render, assets / f"r{r}_{name}_render.jpg")
            _save(_resize(Image.open(view / "edit.png").convert("RGB"), 512), assets / f"r{r}_{name}_edit.jpg")
            _save(Image.fromarray(overlay.astype(np.uint8)), assets / f"r{r}_{name}_sil.jpg")
            views.append({"name": name, "inside": inside, "kept": inside is not None and inside >= keep_inside})
        kept = sum(v["kept"] for v in views)
        rounds.append({"step": step, "haze": haze.get(step), "kept": kept, "total": len(views), "views": views})
    return rounds


def _cameras(scene, train_split: str) -> dict:
    """The Cameras card and the 3D tab: train and test cameras, the container's edges, the intrinsics."""
    container = trimesh.load(scene.container, process=False)
    edges = []
    if len(container.faces) < 200_000:  # feature edges only (dihedral angle > 20 degrees): a cube is 12 lines
        edges = container.vertices[container.face_adjacency_edges[container.face_adjacency_angles > 0.35]]
        edges = edges[:: max(1, len(edges) // 3000)].round(4).tolist()
    if not edges:  # the bottom and top diagonals of the bounding box
        (x0, y0, z0), (x1, y1, z1) = container.bounds.tolist()
        edges = [[[x0, y0, z0], [x1, y1, z0]], [[x0, y0, z1], [x1, y1, z1]]]

    def frustums(split):  # name, position, right, up, forward (a camera looks along -z of its c2w)
        return [[f.name] + [round(float(f.c2w[r][c]) * (-1 if c == 2 else 1), 3) for c in (3, 0, 1, 2) for r in range(3)]
                for f in scene.splits[split].frames]  # fmt: skip

    test, train = frustums("test"), frustums(train_split)
    reach = float(np.abs(np.array([c[1:4] for c in test + train])).max())
    return {
        "cams": {"test3": test, "train3": train, "edges": edges,
                 "test_c2w": {f.name: np.asarray(f.c2w).tolist() for f in scene.splits["test"].frames}},
        "cam": json.loads((scene.root / "scene.json").read_text())["camera"],
        "d0": round(1.8 * reach, 2),
    }  # fmt: skip


def _write_splat(model, keep, path: Path) -> None:
    """The extracted Gaussians as a .splat (32 bytes each: position, scale, RGBA, rotation), base64 in a script: a
    page opened from disk may load scripts, but not fetch files."""
    positions = model.positions[keep].float().cpu().numpy()
    scales = (torch.exp(model.scale[keep]) * SPLAT_SCALE).float().cpu().numpy()
    rgb = 0.5 + 0.2820948 * model.features_albedo[keep].float().cpu().numpy()  # SH degree 0: no view dependence
    alpha = torch.sigmoid(model.density[keep]).float().cpu().numpy()
    q = torch.nn.functional.normalize(model.rotation[keep], dim=-1).float().cpu().numpy()
    colour = np.clip(np.concatenate([rgb, alpha], 1) * 255, 0, 255).astype(np.uint8)
    rotation = np.clip(q * 128 + 128, 0, 255).astype(np.uint8)
    order = np.argsort(-(scales.prod(1) * alpha[:, 0]))  # big and opaque first
    packed = np.concatenate([positions[order].astype("<f4").view(np.uint8), scales[order].astype("<f4").view(np.uint8),
                             colour[order], rotation[order]], 1)  # fmt: skip
    path.write_text(f"SPLAT={json.dumps(base64.b64encode(packed.tobytes()).decode())};\n")


def _write_gt_points(scene, pgt: dict | None, path: Path) -> None:
    """Points on the object's true surface for the 3D tab: of the synthetic mesh, or of the pseudo-GT mesh moved into
    the run's frame (pseudo_gt.py aligns the run to it by x_gt = R x + t)."""
    if scene.object_mesh is not None:
        points = trimesh.load(scene.object_mesh, force="mesh").sample(GT_POINTS, seed=0)
    elif pgt is not None and pgt.get("pseudo_gt_mesh") and Path(pgt["pseudo_gt_mesh"]).exists():
        points = trimesh.load(pgt["pseudo_gt_mesh"], force="mesh").sample(GT_POINTS, seed=0)
        points = (points - np.array(pgt["translation"])) @ np.array(pgt["rotation"])
    else:
        path.unlink(missing_ok=True)
        return
    path.write_text(f"GT_POINTS={json.dumps(base64.b64encode(points.astype('<f4').tobytes()).decode())};\n")


def _map_medium(model, assets: Path) -> dict:
    """The medium over all directions of travel: maps of colour, sigma_attn and sigma_bs, and their statistics."""
    rows, cols = MEDIUM_GRID
    polar = (np.arange(rows) + 0.5) / rows * np.pi  # from +z
    azimuth = (np.arange(cols) + 0.5) / cols * 2 * np.pi - np.pi
    p, a = np.meshgrid(polar, azimuth, indexing="ij")
    d = torch.tensor(np.stack([np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), np.cos(p)], -1), dtype=torch.float32)
    colour, attenuation, backscatter = (x.cpu().numpy() for x in model.medium(d.to(model.device)))

    def save(image, name):
        image = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
        image.resize((cols * 4, rows * 4), Image.NEAREST).save(assets / name)

    def stats(x):
        return [[round(float(x[..., c].mean()), 3), round(float(x[..., c].min()), 3), round(float(x[..., c].max()), 3)]
                for c in range(3)]  # fmt: skip

    save(colour, "medium_color.png")
    lum = {}
    for key, sigma in (("sa", attenuation), ("sb", backscatter)):
        mean = sigma.mean(-1)
        lum[key] = [float(mean.min()), float(mean.max())]
        save(_viridis((mean - mean.min()) / ((mean.max() - mean.min()) or 1)) / 255, f"medium_{key}.png")
    down = model.medium(torch.tensor([[0.0, 0.0, -1.0]], device=model.device))[1][0].tolist()
    centre = np.asarray(model.container.bounds).mean(0)
    dirs = []  # where each train camera looks through the container's centre, on the maps (0..1)
    for frame in model.scene.splits[model.conf.train.split].frames:
        v = centre - np.asarray(frame.c2w)[:3, 3]
        v /= np.linalg.norm(v)
        dirs.append(
            [round(float(np.arctan2(v[1], v[0]) / (2 * np.pi) + 0.5), 4), round(float(np.arccos(v[2]) / np.pi), 4)]
        )
    return {"color": stats(colour), "sigma_attn": stats(attenuation), "sigma_bs": stats(backscatter), "lum": lum,
            "down": [round(x, 2) for x in down], "dirs": dirs}  # fmt: skip


def _resize(image: Image.Image, width=WIDTH) -> Image.Image:
    return image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)


def _save(image: Image.Image, path: Path) -> None:
    image.save(path, quality=82)


def _error(a: Image.Image, b: Image.Image) -> Image.Image:
    """Mean absolute difference per pixel in viridis, saturated at 96 of 255."""
    return Image.fromarray(_viridis(np.abs(np.asarray(a, float) - np.asarray(b, float)).mean(2) / 96))


def _viridis(t: np.ndarray) -> np.ndarray:
    """uint8 RGB of t (clipped to 0..1) in viridis."""
    e = np.clip(t, 0, 1) * 4
    i = np.minimum(e.astype(int), 3)
    f = (e - i)[..., None]
    return (VIRIDIS[i] * (1 - f) + VIRIDIS[i + 1] * f).astype(np.uint8)


def _finite(x):
    """NaN and infinity as None: JSON has neither."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_finite(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


if __name__ == "__main__":
    print(build(sys.argv[1]))
