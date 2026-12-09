import math

import numpy as np
import pytest
import torch

from vitro.metrics import Scores, chamfer


@pytest.fixture(scope="module")
def scores_factory():
    return lambda: Scores("cpu")


def test_psnr_is_masked_and_unclipped(scores_factory):
    scores = scores_factory()
    reference = torch.full((1, 64, 64, 3), 0.5)
    image = reference.clone()
    image[:, :, :32] += 0.1  # error only in the left half...
    image[:, :, 32:] = 7.0  # ...and a huge, unclipped one in the right half, outside the mask
    mask = torch.zeros(1, 64, 64, 1)
    mask[:, :, :32] = 1
    scores.add("container", image, reference, mask)
    means = scores.means()
    assert means["mean_psnr_container"] == pytest.approx(-10 * math.log10(0.01 + 1e-8), abs=1e-4)
    assert {"mean_ssim_container", "mean_lpips_container"} <= means.keys()

    scores.add("overall", image, reference, torch.ones_like(mask))  # overall has no suffix
    expected = 0.5 * 0.01 + 0.5 * 6.5**2
    assert scores.means()["mean_psnr"] == pytest.approx(-10 * math.log10(expected + 1e-8), abs=1e-4)


def test_empty_region_is_nan_and_left_out(scores_factory):
    scores = scores_factory()
    reference = torch.full((1, 64, 64, 3), 0.5)
    scores.add("clean_object", reference + 0.1, reference, torch.ones(1, 64, 64, 1))
    scores.add("clean_object", reference, reference, torch.zeros(1, 64, 64, 1))
    assert np.isnan(scores.values["psnr_clean_object"][1])
    assert scores.means()["mean_psnr_clean_object"] == pytest.approx(20.0, abs=1e-4)


def test_chamfer():
    points = np.array([[0.0, 0, 0], [1, 0, 0]])
    reference = np.array([[0.0, 0, 0], [1, 0, 0], [3, 0, 0]])
    result = chamfer(points, reference, tolerance=0.5, name="c")
    assert result["c_accuracy"] == 0 and result["c_completeness"] == pytest.approx(2 / 3)
    assert result["c"] == pytest.approx(2 / 3) and result["c_l2"] == pytest.approx(4 / 3)
    assert result["c_precision"] == 1 and result["c_recall"] == pytest.approx(2 / 3)
    assert result["c_f1"] == pytest.approx(0.8) and result["c_tau"] == 0.5
