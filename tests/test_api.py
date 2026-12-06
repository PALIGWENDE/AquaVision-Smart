"""Tests d'intégration de l'API (sans GPU ni modèle entraîné : méthodes classiques)."""

import io

import numpy as np
import pytest
from PIL import Image

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from aquavision.api.app import app  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AQUAVISION_MODELS_DIR", str(tmp_path))  # aucun modèle CycleGAN
    return TestClient(app)


def _png(h=40, w=60) -> bytes:
    arr = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["methods"] == ["original", "grayworld_clahe"]


def test_restore_returns_png_of_same_size(client):
    files = {"file": ("x.png", _png(), "image/png")}
    r = client.post("/restore?method=grayworld_clahe", files=files)
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert float(r.headers["X-Inference-Ms"]) >= 0
    assert Image.open(io.BytesIO(r.content)).size == (60, 40)


def test_unknown_or_missing_model_is_404(client):
    r = client.post("/restore?method=C", files={"file": ("x.png", _png(), "image/png")})
    assert r.status_code == 404


def test_invalid_image_is_400(client):
    files = {"file": ("x.png", b"pas une image", "image/png")}
    r = client.post("/restore?method=original", files=files)
    assert r.status_code == 400
