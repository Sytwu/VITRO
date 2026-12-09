"""Segment something in every image of a scene's splits with SAM3, from a text prompt.

    python tools/sam_masks.py <scene> --prompt "glass tank" --name container    for fit_container.py
    python tools/sam_masks.py <scene> --prompt "lego model"                     for carve_hull.py and Ref-IDU

writes <scene>/masks/<name>/<frame>.png for every frame where SAM3 finds the prompt (and, with --overlays,
<scene>/masks/<name>_overlay/<frame>.jpg to review), replacing those of an earlier run. Delete the masks that are
wrong: the tools use the ones left.
The prompt is kept as prompts.<name> in scene.json, where Ref-IDU (recipe=full) reads it.

The object is searched for inside the container only: within masks/matte where a frame has one, else within
masks/container if those were made first. Its mask is the object as the photo shows it, displaced by the container:
carve_hull.py undoes the refraction. The weights are the gated `facebook/sam3` of the Hugging Face hub.
"""

import argparse

import numpy as np
from PIL import Image

from vitro import HelpFormatter
from vitro.sam import load_processor, segment
from vitro.scene import load_scene, read_mask, update_scene, write_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("scene", help="scene directory")
    parser.add_argument("--prompt", required=True, help="what to segment, e.g. 'lego model'")
    parser.add_argument("--name", choices=["object", "container"], default="object", help="what the masks are of")
    parser.add_argument("--splits", nargs="+", default=["train"])
    parser.add_argument("--min-score", type=float, default=0.5, help="SAM3 confidence threshold")
    parser.add_argument("--overlays", action="store_true", help="also write the masks drawn over the images")
    args = parser.parse_args()

    scene = load_scene(args.scene)
    names = list(dict.fromkeys(frame.name for split in args.splits for frame in scene.splits[split].frames))
    out, overlays = scene.root / "masks" / args.name, scene.root / "masks" / f"{args.name}_overlay"
    out.mkdir(parents=True, exist_ok=True)
    if args.overlays:
        overlays.mkdir(exist_ok=True)
    processor = load_processor(args.min_score)

    found = 0
    for name in names:
        image = np.array(Image.open(scene.root / "images" / f"{name}.png").convert("RGB"))
        region = scene.mask("matte", name) or (scene.mask("container", name) if args.name == "object" else None)
        within = read_mask(region) if region else np.ones(image.shape[:2], dtype=bool)
        mask = segment(processor, image, within, args.prompt)
        if not mask.any():
            (out / f"{name}.png").unlink(missing_ok=True)  # a mask of an earlier run would be taken as this one's
            continue
        found += 1
        write_mask(out / f"{name}.png", mask)
        if args.overlays:
            overlay = image.astype(np.float32)
            overlay[mask] = 0.6 * overlay[mask] + 0.4 * np.array([255, 40, 40])
            Image.fromarray(overlay.astype(np.uint8)).save(overlays / f"{name}.jpg")
    update_scene(scene.root, {"prompts": {args.name: args.prompt}})
    print(f"{found} of {len(names)} masks in {out}. Review them before going on.")


if __name__ == "__main__":
    main()
