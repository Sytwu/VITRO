"""Image metrics over a region (PSNR, SSIM, LPIPS), a colour gain, and the chamfer distance between point clouds."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


METRICS = ("psnr", "ssim", "lpips")


class Scores:
    """PSNR, SSIM and LPIPS of image pairs restricted to a region, averaged over the pairs by `means`.

    PSNR is taken over the region's pixels only, on the unclipped render. SSIM and LPIPS see the whole frame with
    everything outside the region set to zero. A pair whose region is empty scores NaN and is left out of the mean.
    """

    def __init__(self, device):
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(device)
        self.values = {}  # "<metric>_<region>" -> one value per pair, the region is left out for "overall"

    def add(self, region: str, image, reference, mask) -> dict:
        """image, reference: [1, H, W, 3]. mask: [1, H, W, 1], the weight of each pixel. Returns the pair's scores."""
        image, reference = (image * mask).permute(0, 3, 1, 2), (reference * mask).permute(0, 3, 1, 2)
        if mask.sum() < 1:
            values = [float("nan")] * 3
        else:
            mse = ((image - reference) ** 2).sum() / (3 * mask.sum())
            values = [
                -10 * torch.log10(mse + 1e-8).item(),
                self.ssim(image, reference).item(),
                self.lpips(image.clip(0, 1), reference).item(),
            ]
        scores = {metric if region == "overall" else f"{metric}_{region}": v for metric, v in zip(METRICS, values)}
        for key, value in scores.items():
            self.values.setdefault(key, []).append(value)
        return scores

    def means(self) -> dict:
        return {f"mean_{k}": float(np.nanmean(v)) for k, v in self.values.items()}


def gain(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-channel least-squares gain a of y ~ a x, x and y [N, 3]."""
    return (x * y).mean(0) / torch.clamp((x * x).mean(0), min=1e-8)


def chamfer(points: np.ndarray, reference: np.ndarray, tolerance: float, name: str = "chamfer") -> dict:
    """Distances between the (N, 3) `points` and the (M, 3) `reference`, each to the nearest point of the other.

    Keys, all prefixed by `name`: the sum of the two mean distances, and of the two mean squared distances (`_l2`),
    the mean distance from the points (`_accuracy`) and to them (`_completeness`); the share of each within
    `tolerance` (`_precision`, `_recall`), their harmonic mean (`_f1`), and the tolerance (`_tau`).
    """
    from_points = cKDTree(reference).query(points)[0]
    from_reference = cKDTree(points).query(reference)[0]
    precision, recall = float((from_points < tolerance).mean()), float((from_reference < tolerance).mean())
    return {
        name: float(from_points.mean() + from_reference.mean()),
        f"{name}_l2": float((from_points**2).mean() + (from_reference**2).mean()),
        f"{name}_accuracy": float(from_points.mean()),
        f"{name}_completeness": float(from_reference.mean()),
        f"{name}_precision": precision,
        f"{name}_recall": recall,
        f"{name}_f1": 2 * precision * recall / max(precision + recall, 1e-9),
        f"{name}_tau": tolerance,
    }
