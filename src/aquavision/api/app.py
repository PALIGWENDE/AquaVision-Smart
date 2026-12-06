"""API de restauration d'images sous-marines.

    uvicorn aquavision.api.app:app --host 0.0.0.0 --port 8000

Variables d'environnement :
    AQUAVISION_MODELS_DIR  dossier contenant <nom>/final.pt (défaut : outputs)
    AQUAVISION_WORK_SIZE   côté court de travail du générateur (défaut : 128)
"""

from __future__ import annotations

import io
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from aquavision import __version__
from aquavision.restorers import (
    CycleGANRestorer,
    GrayWorldClaheRestorer,
    IdentityRestorer,
    Restorer,
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_SIDE = 2048
MODEL_DIRS = {"A": "A_baseline", "B": "B_edge", "C": "C_edge_color"}

app = FastAPI(
    title="AquaVision Smart",
    version=__version__,
    description="Restauration d'images sous-marines (CycleGAN non apparié, modèles A/B/C).",
)


def models_dir() -> Path:
    return Path(os.environ.get("AQUAVISION_MODELS_DIR", "outputs"))


def available_methods() -> list[str]:
    methods = ["original", "grayworld_clahe"]
    methods += [m for m, d in MODEL_DIRS.items() if (models_dir() / d / "final.pt").exists()]
    return methods


@lru_cache(maxsize=8)
def get_restorer(method: str) -> Restorer:
    """Chargement paresseux et mis en cache : un modèle n'est chargé qu'une fois."""
    if method == "original":
        return IdentityRestorer()
    if method == "grayworld_clahe":
        return GrayWorldClaheRestorer()
    ckpt = models_dir() / MODEL_DIRS[method] / "final.pt"
    work = int(os.environ.get("AQUAVISION_WORK_SIZE", "128"))
    return CycleGANRestorer(ckpt, name=method, work_size=work)


def decode_image(data: bytes) -> np.ndarray:
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image trop volumineuse (10 Mo max).")
    try:
        with Image.open(io.BytesIO(data)) as img:
            img = img.convert("RGB")
            if max(img.size) > MAX_SIDE:
                img.thumbnail((MAX_SIDE, MAX_SIDE))
            return np.asarray(img)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, "Fichier image illisible.") from exc


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "methods": available_methods()}


@app.get("/methods")
def methods() -> dict:
    return {"methods": available_methods()}


@app.post("/restore", response_class=Response)
async def restore(
    file: Annotated[UploadFile, File(description="image JPEG ou PNG")],
    method: Annotated[str, Query(description="original | grayworld_clahe | A | B | C")] = "C",
) -> Response:
    if method not in available_methods():
        raise HTTPException(404, f"Méthode inconnue ou modèle absent : {method}")
    image = decode_image(await file.read())
    t0 = time.perf_counter()
    out = get_restorer(method).restore(image)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    return Response(
        buf.getvalue(), media_type="image/png",
        headers={"X-Method": method, "X-Inference-Ms": f"{elapsed_ms:.1f}"},
    )
