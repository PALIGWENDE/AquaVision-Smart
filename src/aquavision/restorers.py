"""Interface commune de restauration (principes SOLID : DIP / LSP).

Toutes les méthodes comparées (brut, gray-world + CLAHE, CycleGAN A/B/C) exposent le même
contrat ``restore(image_rgb_uint8) -> image_rgb_uint8``. Les scripts d'évaluation et l'API
dépendent de cette abstraction, pas des implémentations concrètes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np
import torch


class Restorer(ABC):
    name: str = "base"

    @abstractmethod
    def restore(self, image: np.ndarray) -> np.ndarray:
        """image : (H,W,3) uint8 RGB -> (H,W,3) uint8 RGB."""


class IdentityRestorer(Restorer):
    """Référence « sans amélioration »."""

    name = "original"

    def restore(self, image: np.ndarray) -> np.ndarray:
        return image.copy()


def gray_world(image: np.ndarray) -> np.ndarray:
    """Balance des blancs gray world : chaque canal est ramené à la moyenne globale."""
    img = image.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0)
    gain = means.mean() / np.maximum(means, 1e-6)
    return np.clip(img * gain, 0, 255).astype(np.uint8)


def clahe_lab(image: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE appliqué au canal L de l'espace Lab."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


class GrayWorldClaheRestorer(Restorer):
    """Référence classique imposée : gray world + CLAHE."""

    name = "grayworld_clahe"

    def __init__(self, clip_limit: float = 2.0, tile: int = 8) -> None:
        self.clip_limit, self.tile = clip_limit, tile

    def restore(self, image: np.ndarray) -> np.ndarray:
        return clahe_lab(gray_world(image), self.clip_limit, self.tile)


class CycleGANRestorer(Restorer):
    """Applique le générateur G_AB (dégradé -> restauré) d'un checkpoint."""

    def __init__(
        self, checkpoint: Path, device: str | None = None, name: str = "cyclegan",
        work_size: int | None = None,
    ) -> None:
        """work_size : si défini, mode « transfert basse résolution » (voir restore)."""
        from aquavision.models import ResnetGenerator

        self.name = name
        self.work_size = work_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(checkpoint, map_location=self.device, weights_only=False)
        cfg = state["config"]["model"]
        self.generator = ResnetGenerator(ngf=cfg["ngf"], n_blocks=cfg["n_blocks"]).to(self.device)
        self.generator.load_state_dict(state["G_AB"])
        self.generator.eval()

    def restore(self, image: np.ndarray) -> np.ndarray:
        if self.work_size is None:
            return self._apply(image)
        # Transfert basse résolution : le générateur voit la scène à l'échelle de l'entraînement
        # (côté court = work_size), puis la correction (sortie - entrée, basse fréquence) est
        # suréchantillonnée et ajoutée à l'image pleine résolution, dont les détails sont gardés.
        h, w = image.shape[:2]
        scale = self.work_size / min(h, w)
        size = (round(w * scale), round(h * scale))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        delta = self._apply(small).astype(np.float32) - small.astype(np.float32)
        delta = cv2.resize(delta, (w, h), interpolation=cv2.INTER_CUBIC)
        return np.clip(image.astype(np.float32) + delta, 0, 255).astype(np.uint8)

    @torch.no_grad()
    def _apply(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        # Le générateur réduit la taille par 4 : on complète par réflexion jusqu'à un multiple de 4.
        ph, pw = (-h) % 4, (-w) % 4
        padded = cv2.copyMakeBorder(image, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        x = torch.from_numpy(padded).float().div(127.5).sub(1.0).permute(2, 0, 1)[None]
        y = self.generator(x.to(self.device))[0]
        out = ((y.clamp(-1, 1) + 1.0) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        return out[:h, :w]
