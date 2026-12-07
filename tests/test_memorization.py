import numpy as np
import torch

from aquavision.memorization import (
    duplicate_rate,
    duplicate_threshold,
    embed,
    images_to_batch,
    nearest_neighbours,
)


def _mean_colour_features(batch: torch.Tensor) -> torch.Tensor:
    v = torch.cat([batch.mean((2, 3)), batch.std((2, 3))], 1)
    return torch.nn.functional.normalize(v, dim=1)


def test_images_to_batch_shape_and_range():
    imgs = [np.full((40, 60, 3), 255, np.uint8), np.zeros((50, 50, 3), np.uint8)]
    b = images_to_batch(imgs, size=32)
    assert b.shape == (2, 3, 32, 32)
    assert b.max() == 1.0 and b.min() == 0.0


def test_exact_copy_is_detected_as_duplicate():
    rng = np.random.default_rng(0)
    gallery = [rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for _ in range(10)]
    queries = [gallery[3].copy(), rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)]
    g = embed(gallery, _mean_colour_features)
    q = embed(queries, _mean_colour_features)
    sims, idx = nearest_neighbours(q, g)
    assert idx[0] == 3
    assert sims[0] > 0.9999


def test_exclude_self_skips_diagonal():
    x = torch.nn.functional.normalize(torch.randn(5, 8), dim=1)
    sims, idx = nearest_neighbours(x, x, exclude_self=True)
    assert all(i != k for k, i in enumerate(idx))
    assert (sims < 1.0).all()


def test_threshold_and_rate():
    ref = np.linspace(0, 1, 101)
    thr = duplicate_threshold(ref, 0.99)
    assert np.isclose(thr, 0.99)
    assert duplicate_rate(np.array([0.5, 0.995, 1.0, 0.2]), thr) == 0.5
