"""Contrôle de mémorisation : plus proche voisin dans un espace de caractéristiques.

Idée : si le générateur recopiait des images d'entraînement, ses sorties sur le test seraient
anormalement proches d'une image de `train_B`. On mesure la similarité cosinus au plus proche
voisin, et on fixe le seuil « quasi-doublon » sur la validation (images réellement distinctes).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

FeatureFn = Callable[[torch.Tensor], torch.Tensor]


def alexnet_features(device: str = "cpu") -> FeatureFn:
    """Extracteur AlexNet ImageNet (conv5, pooling moyen + max), vecteurs L2-normalisés."""
    from torchvision.models import AlexNet_Weights, alexnet

    net = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).features.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract(batch: torch.Tensor) -> torch.Tensor:
        x = (batch.to(device) - mean) / std
        f = net(x)
        v = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
        return torch.nn.functional.normalize(v, dim=1).cpu()

    return extract


def images_to_batch(images: list[np.ndarray], size: int = 128) -> torch.Tensor:
    """Liste d'images uint8 RGB -> tenseur float [0, 1] redimensionné (N, 3, size, size)."""
    import cv2

    arr = np.stack([cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) for im in images])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0


def embed(images: list[np.ndarray], feature_fn: FeatureFn, batch: int = 64) -> torch.Tensor:
    """Vecteurs de caractéristiques normalisés pour une liste d'images."""
    out = [feature_fn(images_to_batch(images[i : i + batch])) for i in range(0, len(images), batch)]
    return torch.cat(out)


def nearest_neighbours(
    queries: torch.Tensor, gallery: torch.Tensor, exclude_self: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Similarité cosinus et indice du plus proche voisin de chaque requête dans la galerie."""
    sim = queries @ gallery.T
    if exclude_self:
        sim.fill_diagonal_(-1.0)
    best, idx = sim.max(1)
    return best.numpy(), idx.numpy()


def duplicate_threshold(reference_sims: np.ndarray, quantile: float = 0.99) -> float:
    """Seuil de quasi-doublon : quantile des similarités entre images réellement distinctes."""
    return float(np.quantile(reference_sims, quantile))


def duplicate_rate(sims: np.ndarray, threshold: float) -> float:
    """Proportion de requêtes dont le plus proche voisin dépasse le seuil."""
    return float((np.asarray(sims) > threshold).mean())
