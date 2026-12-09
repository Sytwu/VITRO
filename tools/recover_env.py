"""Recovers a far background from the training images: writes <scene>/env.exr and drops background_color.

    python tools/recover_env.py <scene>

For a background infinitely far away, a pixel that does not show the container shows the background along its ray,
whatever the camera's position. Each direction of the equirectangular map is looked up in every training image that
sees it outside the container, and the colours found are averaged. Directions no image saw are filled from the
nearest ones seen. The images are clipped at white, so no light of the map is brighter than that: what shines
through the container comes out darker than it was.
"""

import argparse

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from tqdm import tqdm

from vitro import HelpFormatter
from vitro.cameras import camera_rays, pixel_lookup
from vitro.container import load_container
from vitro.environment import equirect_directions, srgb_to_linear, write_exr
from vitro.scene import load_scene, read_mask, update_scene

MARGIN = 0.02  # pixels this close to the container, as a fraction of the image's width, are left out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("scene", help="directory of the scene")
    parser.add_argument("--height", type=int, default=512, help="rows of the map, which is twice as wide")
    parser.add_argument("--force", action="store_true", help="replace the env.exr the scene already has")
    args = parser.parse_args()

    scene = load_scene(args.scene)
    out_path = scene.root / "env.exr"
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} exists: pass --force to replace it")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    container = load_container(scene, device)
    height, width = args.height, 2 * args.height
    texels = torch.from_numpy(equirect_directions(height, width)).reshape(-1, 3).float().to(device)
    total = torch.zeros(len(texels), 3, device=device)
    count = torch.zeros(len(texels), device=device)

    split = scene.splits["train"]
    for frame in tqdm(split.frames, desc="Reading the background"):
        image = torch.from_numpy(np.array(Image.open(frame.image).convert("RGB"))).to(device) / 255
        rows, columns = image.shape[:2]
        origin, rays = camera_rays(split.camera, frame.c2w, device)
        on_container = container.intersect(origin.expand_as(rays).contiguous(), rays)[0].view(rows, columns)
        # the edge of the container is a few pixels wide in the image: keep clear of it
        reach = max(1, round(MARGIN * columns))
        background = ~ndimage.binary_dilation(on_container.cpu().numpy(), iterations=reach)
        valid = scene.mask("valid", frame.name)
        if valid is not None:
            background &= read_mask(valid)
        background = torch.from_numpy(background).to(device)

        # a direction of the map, seen from the camera, is a point infinitely far along it
        row, column, seen = pixel_lookup(split.camera, frame.c2w, origin + texels, rows, columns)
        seen &= background[row, column]
        total[seen] += srgb_to_linear(image[row[seen], column[seen]])
        count[seen] += 1

    seen = (count > 0).view(height, width).cpu().numpy()
    if not seen.any():
        raise SystemExit("No pixel of the training images shows the background")
    env = (total / count.clamp(min=1)[:, None]).view(height, width, 3).cpu().numpy()
    nearest = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
    out_path.unlink(missing_ok=True)  # a link into the source data is replaced, not written through
    write_exr(out_path, env[tuple(nearest)].astype(np.float32))
    update_scene(scene.root, {"background_color": None})
    # the share of the sphere seen: a texel's area goes with the cosine of its elevation
    weight = (1 - texels[:, 2].cpu().numpy() ** 2).clip(0) ** 0.5
    print(f"{out_path}: the images show {(weight * seen.ravel()).sum() / weight.sum():.1%} of the directions")


if __name__ == "__main__":
    main()
