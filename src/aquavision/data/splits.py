"""Partitions UIEB figées avant toute génération.

Règles imposées par la fiche projet :
- partitionnement **par image** (une scène UIEB = une image brute + sa référence) ;
- un test réservé (≈150 paires) qui ne sert jamais à l'entraînement ni aux choix d'hyperparamètres ;
- sur le train, les domaines A (brut) et B (référence) proviennent de **scènes disjointes**,
  car les références UIEB sont des versions améliorées des mêmes scènes.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class UIEBSplits:
    """Noms de fichiers de chaque partition (identiques dans raw/ et reference/)."""

    train_a: list[str]  # images brutes (domaine A, dégradé)
    train_b: list[str]  # références (domaine B, amélioré) — scènes disjointes de train_a
    val: list[str]
    test: list[str]

    def as_dict(self) -> dict[str, list[str]]:
        return {
            "train_A": self.train_a, "train_B": self.train_b, "val": self.val, "test": self.test
        }


def list_paired_images(raw_dir: Path, ref_dir: Path) -> list[str]:
    """Liste triée des noms présents à la fois dans raw_dir et ref_dir."""
    raw = {p.name for p in raw_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
    ref = {p.name for p in ref_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
    return sorted(raw & ref)


def make_uieb_splits(
    names: list[str], n_test: int = 150, n_val: int = 90, seed: int = 42
) -> UIEBSplits:
    """Découpe déterministe des scènes en test / val / train_A / train_B."""
    if n_test + n_val >= len(names):
        raise ValueError("Pas assez d'images pour les partitions demandées.")
    shuffled = sorted(names)
    random.Random(seed).shuffle(shuffled)

    test = sorted(shuffled[:n_test])
    val = sorted(shuffled[n_test : n_test + n_val])
    train = shuffled[n_test + n_val :]
    half = len(train) // 2
    return UIEBSplits(
        train_a=sorted(train[:half]), train_b=sorted(train[half:]), val=val, test=test
    )


def save_splits(splits: UIEBSplits, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, files in splits.as_dict().items():
        (out_dir / f"uieb_{name}.txt").write_text("\n".join(files) + "\n", encoding="utf-8")


def load_split(split_file: Path) -> list[str]:
    lines = split_file.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def check_no_leakage(splits: UIEBSplits) -> None:
    """Lève une erreur si deux partitions partagent une scène."""
    parts = splits.as_dict()
    keys = list(parts)
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1 :]:
            overlap = set(parts[k1]) & set(parts[k2])
            if overlap:
                raise AssertionError(f"Fuite entre {k1} et {k2} : {sorted(overlap)[:5]}")
