"""Fixtures : mini-jeu UIEB synthétique (pas besoin des vraies données pour les tests)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def fake_uieb(tmp_path: Path) -> dict[str, Path]:
    raw, ref = tmp_path / "raw", tmp_path / "ref"
    raw.mkdir()
    ref.mkdir()
    rng = np.random.default_rng(0)
    for i in range(20):
        img = rng.integers(0, 255, (40, 48, 3), dtype=np.uint8)
        greenish = img.copy()
        greenish[..., 0] //= 3  # dominante bleu-vert typique sous l'eau
        Image.fromarray(greenish).save(raw / f"{i}_img_.png")
        Image.fromarray(img).save(ref / f"{i}_img_.png")
    return {"raw": raw, "ref": ref, "root": tmp_path}


@pytest.fixture
def rgb_image() -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
