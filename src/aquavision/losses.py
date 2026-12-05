"""Pertes du CycleGAN et des variantes B (contours) et C (couleur).

Aucune perte n'utilise les références appariées UIEB : l'apprentissage reste non apparié.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
_SOBEL_Y = _SOBEL_X.t()
_LUMA = (0.299, 0.587, 0.114)


class LSGANLoss(nn.Module):
    """Perte adversariale moindres carrés (stable, utilisée dans CycleGAN)."""

    def forward(self, pred: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
        return F.mse_loss(pred, target)


def to_gray(x: torch.Tensor) -> torch.Tensor:
    """(N,3,H,W) -> (N,1,H,W) luminance."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return _LUMA[0] * r + _LUMA[1] * g + _LUMA[2] * b


def sobel_magnitude(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Magnitude du gradient de Sobel sur la luminance."""
    gray = to_gray(x)
    kx = _SOBEL_X.to(x.device, x.dtype).view(1, 1, 3, 3)
    ky = _SOBEL_Y.to(x.device, x.dtype).view(1, 1, 3, 3)
    padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(padded, kx)
    gy = F.conv2d(padded, ky)
    return torch.sqrt(gx**2 + gy**2 + eps)


def edge_consistency_loss(source: torch.Tensor, translated: torch.Tensor) -> torch.Tensor:
    """(B) Constance des contours : L1 entre cartes de Sobel normalisées (entrée vs sortie).

    La normalisation par image (division par la moyenne) rend la perte insensible
    au rehaussement global de contraste, qui est justement souhaité.
    """
    e_src = sobel_magnitude(source)
    e_out = sobel_magnitude(translated)
    e_src = e_src / (e_src.mean(dim=(2, 3), keepdim=True) + 1e-6)
    e_out = e_out / (e_out.mean(dim=(2, 3), keepdim=True) + 1e-6)
    return F.l1_loss(e_out, e_src)


def color_balance_loss(x: torch.Tensor) -> torch.Tensor:
    """(C) Régularisation colorimétrique faible, inspirée de l'hypothèse « gray world ».

    Pénalise l'écart entre la moyenne de chaque canal et la moyenne des trois canaux.
    """
    means = x.mean(dim=(2, 3))  # (N,3)
    return ((means - means.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).mean()
