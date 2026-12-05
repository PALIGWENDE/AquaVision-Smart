import math

import numpy as np

from aquavision.metrics import bootstrap_ci, psnr, ssim, uciqe, uiqm
from aquavision.restorers import GrayWorldClaheRestorer, IdentityRestorer, gray_world


def test_psnr_identical_is_infinite(rgb_image):
    assert math.isinf(psnr(rgb_image, rgb_image))


def test_psnr_decreases_with_noise(rgb_image):
    rng = np.random.default_rng(0)
    small = np.clip(rgb_image + rng.normal(0, 5, rgb_image.shape), 0, 255).astype(np.uint8)
    big = np.clip(rgb_image + rng.normal(0, 30, rgb_image.shape), 0, 255).astype(np.uint8)
    assert psnr(small, rgb_image) > psnr(big, rgb_image)


def test_ssim_bounds(rgb_image):
    assert abs(ssim(rgb_image, rgb_image) - 1.0) < 1e-6
    assert ssim(255 - rgb_image, rgb_image) < 0.5


def test_no_reference_metrics_are_finite(rgb_image):
    assert math.isfinite(uiqm(rgb_image))
    assert math.isfinite(uciqe(rgb_image))


def test_uciqe_higher_for_colourful_than_flat(rgb_image):
    flat = np.full_like(rgb_image, 120)
    assert uciqe(rgb_image) > uciqe(flat)


def test_bootstrap_ci_contains_mean():
    vals = np.random.default_rng(0).normal(10, 1, 200)
    mean, lo, hi = bootstrap_ci(vals)
    assert lo < mean < hi
    assert hi - lo < 1.0


def test_gray_world_balances_channel_means():
    img = np.zeros((32, 32, 3), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 40, 160, 120  # dominante verte
    means = gray_world(img).reshape(-1, 3).mean(0)
    assert means.max() - means.min() < 3


def test_restorers_keep_shape_and_dtype(rgb_image):
    for r in (IdentityRestorer(), GrayWorldClaheRestorer()):
        out = r.restore(rgb_image)
        assert out.shape == rgb_image.shape
        assert out.dtype == np.uint8
