"""Datasets PyTorch : non apparié (entraînement CycleGAN) et apparié (évaluation uniquement)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL RGB -> tenseur (3,H,W) dans [-1, 1]."""
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    """Tenseur (3,H,W) dans [-1, 1] -> tableau uint8 (H,W,3)."""
    arr = ((t.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5).round()
    return arr.permute(1, 2, 0).numpy().astype(np.uint8)


def train_transform(img: Image.Image, size: int, rng=random) -> Image.Image:
    """Redimensionnement à ~1.125×size, recadrage aléatoire et flip horizontal."""
    load = int(round(size * 1.125))
    img = img.resize((load, load), Image.BICUBIC)
    x, y = rng.randint(0, load - size), rng.randint(0, load - size)
    img = img.crop((x, y, x + size, y + size))
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return img


def eval_transform(img: Image.Image, size: int) -> Image.Image:
    return img.resize((size, size), Image.BICUBIC)


class UnpairedDataset(Dataset):
    """Échantillonne indépendamment une image du domaine A et une du domaine B.

    Les deux listes proviennent de scènes disjointes (voir ``splits.make_uieb_splits``).
    """

    def __init__(
        self, dir_a: Path, files_a: list[str], dir_b: Path, files_b: list[str],
        size: int = 128,
    ) -> None:
        if not files_a or not files_b:
            raise ValueError("Les deux domaines doivent contenir au moins une image.")
        self.paths_a = [Path(dir_a) / f for f in files_a]
        self.paths_b = [Path(dir_b) / f for f in files_b]
        self.size = size
        # Module `random` global : PyTorch le ré-ensemence dans chaque worker du DataLoader,
        # ce qui évite des augmentations identiques entre workers.
        self.rng = random

    def __len__(self) -> int:
        return max(len(self.paths_a), len(self.paths_b))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        path_a = self.paths_a[idx % len(self.paths_a)]
        path_b = self.paths_b[self.rng.randrange(len(self.paths_b))]
        img_a = train_transform(load_rgb(path_a), self.size, self.rng)
        img_b = train_transform(load_rgb(path_b), self.size, self.rng)
        return {"A": pil_to_tensor(img_a), "B": pil_to_tensor(img_b)}


class PairedEvalDataset(Dataset):
    """Paires (brut, référence) **pour l'évaluation uniquement** (PSNR/SSIM).

    Ne jamais utiliser comme cible d'une perte : la comparaison non appariée serait invalide.
    """

    def __init__(self, raw_dir: Path, ref_dir: Path, files: list[str], size: int = 128) -> None:
        self.raw_dir, self.ref_dir = Path(raw_dir), Path(ref_dir)
        self.files = list(files)
        self.size = size

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        name = self.files[idx]
        raw = eval_transform(load_rgb(self.raw_dir / name), self.size)
        ref = eval_transform(load_rgb(self.ref_dir / name), self.size)
        return {"raw": pil_to_tensor(raw), "ref": pil_to_tensor(ref), "name": name}
