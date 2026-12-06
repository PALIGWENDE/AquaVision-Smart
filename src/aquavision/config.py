"""Chargement des configurations YAML (une config par modèle A / B / C)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "experiment": "A_baseline",
    "seed": 0,
    "data": {
        "raw_dir": "data/raw/uieb/raw-890",
        "ref_dir": "data/raw/uieb/reference-890",
        "splits_dir": "data/splits",
        "image_size": 128,
        "num_workers": 4,
    },
    "model": {"ngf": 64, "ndf": 64, "n_blocks": 6, "n_layers_d": 3},
    "train": {
        "epochs": 200,
        "epochs_decay": 100,  # décroissance linéaire du lr sur les N dernières époques
        "batch_size": 4,
        "lr": 2.0e-4,
        "beta1": 0.5,
        "pool_size": 50,
        "amp": True,
        "checkpoint_minutes": 30,
        "sample_every_epochs": 10,
        "out_dir": "outputs",
    },
    "loss": {
        "lambda_cycle": 10.0,
        "lambda_identity": 0.5,  # multiplié par lambda_cycle, comme dans l'implémentation d'origine
        "lambda_edge": 0.0,  # (B) constance des contours
        "lambda_color": 0.0,  # (C) régularisation colorimétrique faible
    },
    "mlflow": {"enabled": True, "tracking_uri": "sqlite:///mlflow.db"},
}


def deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Path | str | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path, encoding="utf-8") as f:
            cfg = deep_update(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg
