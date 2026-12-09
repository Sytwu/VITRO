"""Score rendered PNGs of a synthetic scene: the refracted view and the extracted object.

    python scripts/paper/score_renders.py SCENE --run RUN_DIR
    python scripts/paper/score_renders.py SCENE --renders DIR --clean DIR

--run takes the last evaluation of a VITRO run (renders/in_container and renders/extracted). --renders and --clean take any
method's renders of the test frames: renders/ with the container, clean/ the object alone on black (RGB, or RGBA
composited on black), named by frame name or by position in the test split (00000.png ...).

Both are scored inside the ground-truth container matte (masks/matte) and the valid mask:
    mean_{psnr,ssim,lpips}_container      refracted view against the test image
    {psnr,ssim,lpips}_obj_container       extracted object against the clean image (premultiplied)
    {psnr,ssim,lpips}_objgain_container   the same after a per-channel gain per view, fitted on the clean object's
                                          pixels (no offset, so black stays black and haze still counts)
Keys ending in _cc add a per-view affine colour correction fitted on the scored pixels.
Writes <run>/scores.json (or scores.json next to --renders) unless --out is given.
"""

import argparse
import json
from pathlib import Path

import torch
from torchvision.io import ImageReadMode, read_image

from vitro import HelpFormatter
from vitro.metrics import Scores, gain
from vitro.scene import load_scene, read_mask


def affine(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """pred with a per-channel affine a * pred + b ~ gt fitted and applied on the mask > 0 pixels (multinerf)."""
    sel = (mask > 0).squeeze(-1)
    out = pred.clone()
    if sel.any():
        x, y = pred[sel], gt[sel]
        x_mean, y_mean = x.mean(0), y.mean(0)
        var = torch.clamp((x * x).mean(0) - x_mean * x_mean, min=1e-8)
        a = ((y * x).mean(0) - y_mean * x_mean) / var
        out[sel] = torch.clip(a * x + (y_mean - a * x_mean), 0, 1)
    return out


def load(path: Path, device: str) -> torch.Tensor:
    """8-bit PNG -> [1, H, W, 4] in [0, 1], alpha 1 for an RGB file."""
    return read_image(str(path), ImageReadMode.RGB_ALPHA).to(device).float().div(255.0).permute(1, 2, 0)[None]


def premultiplied(path: Path, device: str) -> torch.Tensor:
    rgba = load(path, device)
    return rgba[..., :3] * rgba[..., 3:]


def find(folder: Path, name: str, index: int) -> Path:
    for path in (folder / f"{name}.png", folder / f"{index:05d}.png"):
        if path.exists():
            return path
    raise SystemExit(f"no render of test frame {name} in {folder}")


@torch.no_grad()
def score(scene, renders: Path, clean: Path, device: str) -> dict:
    """The metrics of the module docstring over the scene's test frames."""

    def mask(path, like):
        if path is None:
            return torch.ones_like(like[..., :1])
        return torch.from_numpy(read_mask(path)).to(device).float()[None, ..., None]

    refracted, extracted = Scores(device), Scores(device)
    for i, frame in enumerate(scene.splits["test"].frames):
        name = frame.name
        clean_gt = scene.clean_image(name)
        if scene.mask("matte", name) is None or clean_gt is None:
            raise SystemExit(f"{scene.root}: test frame {name} needs masks/matte and clean/ (synthetic scenes only)")
        gt = load(scene.root / "images" / f"{name}.png", device)[..., :3]
        pred = premultiplied(find(renders, name, i), device)
        if pred.shape != gt.shape:
            raise SystemExit(f"{name}: render is {tuple(pred.shape[1:3])}, the test image {tuple(gt.shape[1:3])}")
        valid = mask(scene.mask("valid", name), gt)
        container = valid * mask(scene.mask("matte", name), gt)
        refracted.add("container", pred, gt, container)

        rgba = load(clean_gt, device)
        object_gt = rgba[..., :3] * rgba[..., 3:]
        object_pred = premultiplied(find(clean, name, i), device)
        sel = (rgba[..., 3:] > 0.5)[..., 0] & (valid[..., 0] > 0)
        gained = torch.clip(gain(object_pred[sel], object_gt[sel]) * object_pred, 0, 1)
        for region, image in (("obj_container", object_pred), ("objgain_container", gained)):
            extracted.add(region, image, object_gt, container)
            extracted.add(f"{region}_cc", affine(image, object_gt, container), object_gt, container)
    return {k.removeprefix("mean_"): v for k, v in extracted.means().items()} | refracted.means()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("scene")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="a VITRO run dir")
    source.add_argument("--renders", type=Path, help="renders with the container")
    parser.add_argument("--clean", type=Path, help="renders of the object alone (with --renders)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.renders and not args.clean:
        raise SystemExit("--renders needs --clean")

    if args.run:
        renders, clean = args.run / "renders" / "in_container", args.run / "renders" / "extracted"
        out = args.run / "scores.json"
    else:
        renders, clean, out = args.renders, args.clean, args.renders.parent / "scores.json"
    out = args.out or out
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scores = score(load_scene(args.scene), renders, clean, device)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2), f"\n-> {out}")


if __name__ == "__main__":
    main()
