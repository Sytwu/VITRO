"""The medium filling the container: its colour and how strongly it absorbs and scatters light.

The tracer integrates it along each ray segment (tracer/include/vitro/medium.cuh). A segment sees one homogeneous
medium, which depends on the direction of the ray.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN_DIM, NUM_LAYERS, SH_DEGREE = 128, 2, 3


def sh_encoding(d: torch.Tensor, degree: int) -> torch.Tensor:
    """Real spherical harmonics up to `degree` (at most 3) of unit directions (..., 3) -> (..., (degree + 1)^2)."""
    x, y, z = d[..., 0:1], d[..., 1:2], d[..., 2:3]
    bands = [
        [torch.full_like(x, 0.28209479177387814)],
        [0.4886025119029199 * y, 0.4886025119029199 * z, 0.4886025119029199 * x],
        [
            1.0925484305920792 * x * y,
            1.0925484305920792 * y * z,
            0.31539156525252005 * (3 * z * z - 1),
            1.0925484305920792 * x * z,
            0.5462742152960396 * (x * x - y * y),
        ],
        [
            0.5900435899266435 * y * (3 * x * x - y * y),
            2.890611442640554 * x * y * z,
            0.4570457994644658 * y * (5 * z * z - 1),
            0.3731763325901154 * z * (5 * z * z - 3),
            0.4570457994644658 * x * (5 * z * z - 1),
            1.445305721320277 * z * (x * x - y * y),
            0.5900435899266435 * x * (x * x - 3 * y * y),
        ],
    ]
    return torch.cat([term for band in bands[: degree + 1] for term in band], dim=-1)


class Medium(nn.Module):
    """An MLP from the SH encoding of the ray direction to colour, sigma_attn and sigma_bs (3 channels each)."""

    def __init__(self):
        super().__init__()
        widths = [(SH_DEGREE + 1) ** 2] + [HIDDEN_DIM] * NUM_LAYERS
        layers = [m for i, o in zip(widths, widths[1:]) for m in (nn.Linear(i, o), nn.ReLU(inplace=True))]
        self.net = nn.Sequential(*layers, nn.Linear(widths[-1], 9))
        # The last layer starts at zero, so every direction sees a mid-grey colour (sigmoid) and sigmas of 0.69
        # (softplus): dense enough to be seen, and where both activations pass gradient well.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, directions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unit ray directions (..., 3) -> colour in [0, 1], sigma_attn >= 0, sigma_bs >= 0, each (..., 3)."""
        raw = self.net(sh_encoding(directions, SH_DEGREE))
        return torch.sigmoid(raw[..., :3]), F.softplus(raw[..., 3:6]), F.softplus(raw[..., 6:])
