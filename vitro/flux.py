"""FLUX.2 repairs of the renders of a Ref-IDU round, shown the photographs beside each as references.

    python -m vitro.flux <round dir> --object "lego model" --container "glass tank"

writes <round dir>/<i>/edit.png from <i>/render.png and <i>/ref*.png (vitro.refidu.Rig.write). The text encoder runs
first and is dropped before the transformer is loaded, so that the two fit a 24 GB GPU one after the other. The
weights are the gated `diffusers/FLUX.2-dev-bnb-4bit` of the Hugging Face hub.
"""

import argparse
import gc
import time
from pathlib import Path

import torch
from PIL import Image

from vitro import HelpFormatter

REPO = "diffusers/FLUX.2-dev-bnb-4bit"


def prompt(references: int, thing: str, container: str) -> str:
    """What FLUX.2 is asked, shown the render and then `references` photographs."""
    if references == 0:
        return (
            f"Image 1 is a rough 3D rendering, on a plain grey background, of the {thing} that was embedded in the "
            f"{container}. Redraw image 1 as a clean, sharp photograph of that {thing} alone on the same plain grey "
            "background. Keep its position, size, pose and outline exactly as in image 1. Replace the blurry streaks, "
            f"haze and floating specks with thin, sharp parts. No {container}, no reflections, no shadow."
        )
    images = ", ".join(map(str, range(2, references + 1)))
    shown = "image 2 shows" if references == 1 else f"images {images} and {references + 1} show"
    return (
        f"Image 1 is a rough 3D rendering, on a plain grey background, of the {thing} that {shown} embedded in the "
        f"{container}, seen from nearly the same direction as image 2. Redraw image 1 as a clean, sharp photograph of "
        f"that {thing} alone on the same plain grey background. Keep its position, size, pose and outline exactly as "
        "in image 1. Replace the blurry streaks, haze and floating specks with the thin, sharp parts the reference "
        f"images show. No {container}, no reflections, no shadow."
    )


def edit(round_dir, thing: str, container: str, steps: int = 28, guidance: float = 4.0, seed: int = 0) -> None:
    """Write edit.png in every camera folder of the round that lacks one (a retry resumes)."""
    from diffusers import Flux2Pipeline  # optional dependency: bash install.sh --idu

    folders = sorted(path for path in Path(round_dir).iterdir() if path.is_dir())
    references = {folder: sorted(folder.glob("ref*.png")) for folder in folders}
    pipe = Flux2Pipeline.from_pretrained(
        REPO, transformer=None, vae=None, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    with torch.no_grad():  # one prompt per number of references
        embeds = {
            n: pipe.encode_prompt(prompt=prompt(n, thing, container), device="cuda")[0]
            for n in {len(paths) for paths in references.values()}
        }
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    pipe = Flux2Pipeline.from_pretrained(
        REPO, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    for folder in folders:
        if (folder / "edit.png").exists():
            continue
        images = [Image.open(folder / "render.png")]
        images += [Image.open(path).resize((512, 512)) for path in references[folder]]
        start = time.time()
        result = pipe(
            prompt_embeds=embeds[len(references[folder])],
            image=images,
            height=images[0].height,
            width=images[0].width,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).images[0]
        result.save(folder / "edit.png")
        print(f"{folder.name}  {time.time() - start:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("dir", help="a Ref-IDU round directory")
    parser.add_argument("--object", required=True, help="what the object is, the scene's prompts.object")
    parser.add_argument("--container", required=True, help="what it is in, the scene's prompts.container")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    edit(args.dir, args.object, args.container, args.steps, args.guidance, args.seed)


if __name__ == "__main__":
    main()
