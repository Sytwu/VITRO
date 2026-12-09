"""SAM3 text-prompt segmentation, and the silhouettes of a Ref-IDU round.

    python -m vitro.sam <round dir> --prompt "lego model"

segments the object in each <round dir>/<i>/edit.png (vitro.flux), writes <i>/edit_mask.png and packs the non-empty
silhouettes, every STEP pixels, as <round dir>/edit_masks.pt: a list of {origins, directions, mask, image}.
The weights are the gated `facebook/sam3` of the Hugging Face hub.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vitro import HelpFormatter
from vitro.cameras import camera_rays
from vitro.scene import Camera, write_mask

REPO = "facebook/sam3"  # the weights SAM3 loads
STEP = 4  # the packed silhouettes keep every STEP-th pixel in both directions


def load_processor(confidence: float = 0.5):
    """The SAM3 image model, ignoring instances below `confidence`."""
    from sam3.model.sam3_image_processor import Sam3Processor  # optional dependency: bash install.sh --idu
    from sam3.model_builder import build_sam3_image_model

    return Sam3Processor(build_sam3_image_model(), confidence_threshold=confidence)


def segment(processor, image: np.ndarray, region: np.ndarray, prompt: str, pad=0.2, max_cover=0.7) -> np.ndarray:
    """[H, W] bool: every instance of the prompt in the [H, W, 3] uint8 image, inside the [H, W] bool region.

    SAM3 works at a fixed resolution, so it sees the region's bounding box grown by `pad` of its size, not the whole
    image. An instance covering more than `max_cover` of the region is the container itself and is dropped.
    """
    mask = np.zeros_like(region)
    ys, xs = np.nonzero(region)
    if len(ys) == 0:
        return mask
    pad_y, pad_x = int(pad * (ys.max() - ys.min())), int(pad * (xs.max() - xs.min()))
    y0, y1 = max(ys.min() - pad_y, 0), ys.max() + pad_y + 1
    x0, x1 = max(xs.min() - pad_x, 0), xs.max() + pad_x + 1
    state = processor.set_text_prompt(prompt, processor.set_image(Image.fromarray(image[y0:y1, x0:x1])))
    crop = region[y0:y1, x0:x1]
    for instance in (state["masks"].squeeze(1) > 0).cpu().numpy():
        if (instance & crop).sum() <= max_cover * crop.sum():
            mask[y0:y1, x0:x1] |= instance
    return mask & region


def pack(image: np.ndarray, mask: np.ndarray, camera: Camera, c2w) -> dict:
    """A silhouette for the mask loss: rays, mask and image colours [0, 1] of every STEP-th pixel."""
    height, width = mask.shape
    origin, directions = camera_rays(camera.scaled(width, height), c2w, "cpu")
    directions = directions.view(height, width, 3)[::STEP, ::STEP].contiguous()
    return {
        "origins": origin.expand_as(directions).contiguous(),
        "directions": directions,
        "mask": torch.from_numpy(mask[::STEP, ::STEP].copy()),
        "image": torch.from_numpy(image[::STEP, ::STEP].copy()).float() / 255,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("dir", type=Path, help="a Ref-IDU round directory")
    parser.add_argument("--prompt", required=True, help="what the object is, the scene's prompts.object")
    args = parser.parse_args()

    processor = load_processor()
    header = json.loads((args.dir / "transforms.json").read_text())
    camera = Camera(**header["camera"])
    views = []
    for frame in header["frames"]:
        folder = args.dir / frame["name"]
        image = np.array(Image.open(folder / "edit.png").convert("RGB"))
        mask = segment(processor, image, np.ones(image.shape[:2], dtype=bool), args.prompt)
        if not mask[::STEP, ::STEP].any():  # too thin to pack: would make the mask loss 0 / 0
            mask[:] = False
        write_mask(folder / "edit_mask.png", mask)
        if mask.any():
            views.append(pack(image, mask, camera, np.array(frame["c2w"])))
    torch.save(views, args.dir / "edit_masks.pt")
    print(f"{args.dir}/edit_masks.pt: {len(views)} of {len(header['frames'])} silhouettes")


if __name__ == "__main__":
    main()
