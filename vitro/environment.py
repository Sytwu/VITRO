"""Light from infinitely far away, and the conversion between radiance and image colours.

Radiance is scene-linear and unbounded. Images (the photos, the Gaussians' colours) are sRGB in [0, 1]. Light is
combined and attenuated as radiance and converted to sRGB once, at the end, with Blender's "Standard" view
transform (clamp, then the sRGB curve) that the synthetic data was rendered with.
"""

import math
from pathlib import Path

import numpy as np
import torch

GREY = 0.5  # background of the object seen alone (Ref-IDU's renders and repairs, the viewer's unrefracted modes)


def linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(0, 1)
    # the base of the power is clamped because `where` differentiates both branches, and x^(1/2.4) has an infinite
    # slope at 0. The clamped values belong to the other branch, so the result is unchanged.
    return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * c.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)


def srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    # base clamped for the same reason: a negative base gives nan, also in the gradient of the unused branch
    return torch.where(c <= 0.04045, c / 12.92, ((c.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4)


def read_exr(path) -> np.ndarray:
    """(H, W, 3) float32 linear RGB of an OpenEXR file."""
    import OpenEXR

    with OpenEXR.File(str(path)) as exr:
        channels = exr.channels()
        pixels = channels["RGBA"].pixels if "RGBA" in channels else channels["RGB"].pixels
    return np.ascontiguousarray(pixels[..., :3], dtype=np.float32)


def write_exr(path, image: np.ndarray) -> None:
    """Write (H, W, 3) linear RGB as a float32 OpenEXR file."""
    import OpenEXR

    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {"RGB": np.ascontiguousarray(image[..., :3], dtype=np.float32)}) as exr:
        exr.write(str(path))


class Environment:
    """An equirectangular HDR map if there is one, otherwise a constant sRGB colour."""

    def __init__(self, env_map: Path | None, env_color, device: str = "cuda"):
        self.map, self.color = None, None
        if env_map:
            self.map = torch.from_numpy(read_exr(env_map)).to(device)  # (Eh, Ew, 3) radiance
        else:
            self.color = srgb_to_linear(torch.tensor(env_color, dtype=torch.float32, device=device))

    @staticmethod
    def black(device: str = "cuda") -> "Environment":
        return Environment(None, (0.0, 0.0, 0.0), device)

    def radiance(self, directions: torch.Tensor) -> torch.Tensor:
        """Radiance (..., 3) arriving along rays that travel in `directions` (..., 3)."""
        if self.map is None:
            return self.color.expand(directions.shape)
        return equirect_lookup(self.map, directions)


def equirect_lookup(env: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Bilinear lookup in (Eh, Ew, 3) `env`, Blender's z-up equirectangular layout: row 0 is +z, longitude wraps."""
    Eh, Ew = env.shape[:2]
    x, y, z = torch.nn.functional.normalize(directions.reshape(-1, 3), dim=-1).unbind(-1)
    u = -torch.atan2(y, x) / (2 * math.pi) + 0.5
    u = u - torch.floor(u)  # longitude in [0, 1)
    v = (0.5 - torch.asin(z.clamp(-1, 1)) / math.pi).clamp(0, 1)  # latitude, 0 at +z

    # texel centres: columns at (i + 0.5) / Ew, so that the seam interpolates, rows at i / (Eh - 1)
    col = u * Ew - 0.5
    row = (v * (Eh - 1)).clamp(0, Eh - 1)
    col0, row0 = torch.floor(col), torch.floor(row)
    w_col, w_row = (col - col0).unsqueeze(-1), (row - row0).clamp(0, 1).unsqueeze(-1)
    c0 = col0.long() % Ew
    c1 = (c0 + 1) % Ew
    r0 = row0.long().clamp(0, Eh - 1)
    r1 = (r0 + 1).clamp(0, Eh - 1)

    top = env[r0, c0] * (1 - w_col) + env[r0, c1] * w_col
    bottom = env[r1, c0] * (1 - w_col) + env[r1, c1] * w_col
    return (top * (1 - w_row) + bottom * w_row).reshape(directions.shape)


def equirect_directions(height: int, width: int) -> np.ndarray:
    """(height, width, 3) unit directions of the texel centres, where `equirect_lookup` returns each texel."""
    longitude = (0.5 - (np.arange(width) + 0.5) / width) * 2 * np.pi
    latitude = (0.5 - np.arange(height) / (height - 1)) * np.pi
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
