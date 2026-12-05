"""Métriques de restauration et intervalles de confiance.

- PSNR / SSIM : contre les références UIEB, **évaluation seulement** (ce ne sont pas
  une vérité terrain physique).
- UIQM (Panetta et al., 2016) et UCIQE (Yang & Sowmya, 2015) : sans référence,
  à interpréter avec prudence (faciles à « tricher » par sursaturation).
"""

from __future__ import annotations

import cv2
import numpy as np


def psnr(img: np.ndarray, ref: np.ndarray) -> float:
    mse = np.mean((img.astype(np.float64) - ref.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(255.0**2 / mse))


def ssim(img: np.ndarray, ref: np.ndarray) -> float:
    """SSIM (Wang et al., 2004), fenêtre gaussienne 11×11, σ=1.5, moyenne sur les canaux RGB."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    scores = []
    for c in range(img.shape[2]):
        x = img[..., c].astype(np.float64)
        y = ref[..., c].astype(np.float64)

        def blur(a: np.ndarray) -> np.ndarray:
            return cv2.GaussianBlur(a, (11, 11), 1.5)

        mu_x, mu_y = blur(x), blur(y)
        sxx = blur(x * x) - mu_x**2
        syy = blur(y * y) - mu_y**2
        sxy = blur(x * y) - mu_x * mu_y
        num = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
        den = (mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2)
        scores.append(np.mean(num / den))
    return float(np.mean(scores))


# --------------------------------------------------------------------------- UCIQE
def uciqe(img: np.ndarray) -> float:
    """UCIQE = c1·σ_chroma + c2·contraste_luminance + c3·μ_saturation (espace CIELab)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float64)
    lum = lab[..., 0] * 100.0 / 255.0
    a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
    chroma = np.sqrt(a**2 + b**2)
    sigma_c = chroma.std()
    lo, hi = np.percentile(lum, [1, 99])
    con_l = hi - lo
    sat = chroma / np.maximum(np.sqrt(chroma**2 + lum**2), 1e-6)
    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * sat.mean())


# --------------------------------------------------------------------------- UIQM
def _trimmed_stats(x: np.ndarray, alpha: float = 0.1) -> tuple[float, float]:
    s = np.sort(x.ravel())
    k = int(alpha * s.size)
    t = s[k : s.size - k] if s.size - 2 * k > 0 else s
    mu = float(t.mean())
    return mu, float(np.mean((s - mu) ** 2))


def _uicm(img: np.ndarray) -> float:
    r, g, b = (img[..., i].astype(np.float64) for i in range(3))
    rg, yb = r - g, 0.5 * (r + g) - b
    mu_rg, var_rg = _trimmed_stats(rg)
    mu_yb, var_yb = _trimmed_stats(yb)
    return -0.0268 * np.sqrt(mu_rg**2 + mu_yb**2) + 0.1586 * np.sqrt(var_rg + var_yb)


def _eme(channel: np.ndarray, block: int = 8) -> float:
    h, w = channel.shape
    h, w = h - h % block, w - w % block
    if h == 0 or w == 0:
        return 0.0
    blocks = channel[:h, :w].reshape(h // block, block, w // block, block)
    mx = blocks.max(axis=(1, 3))
    mn = blocks.min(axis=(1, 3))
    valid = (mn > 0) & (mx > 0)
    vals = np.zeros_like(mx, dtype=np.float64)
    vals[valid] = np.log(mx[valid] / mn[valid])
    return float(2.0 / vals.size * vals.sum())


def _uism(img: np.ndarray) -> float:
    total = 0.0
    for i, coef in enumerate((0.299, 0.587, 0.114)):
        ch = img[..., i].astype(np.float64)
        gx = cv2.Sobel(ch, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_64F, 0, 1, ksize=3)
        edge = np.sqrt(gx**2 + gy**2) * ch / 255.0
        total += coef * _eme(edge)
    return total


def _plip_amee(gray: np.ndarray, block: int = 8) -> float:
    h, w = gray.shape
    h, w = h - h % block, w - w % block
    if h == 0 or w == 0:
        return 0.0
    blocks = gray[:h, :w].reshape(h // block, block, w // block, block)
    mx = blocks.max(axis=(1, 3))
    mn = blocks.min(axis=(1, 3))
    num, den = mx - mn, mx + mn
    valid = (num > 0) & (den > 0)
    ratio = num[valid] / den[valid]
    if ratio.size == 0:
        return 0.0
    return float(-1.0 / (mx.size) * np.sum(ratio * np.log(ratio)))


def _uiconm(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64)
    return _plip_amee(gray)


def uiqm(img: np.ndarray) -> float:
    """UIQM = 0.0282·UICM + 0.2953·UISM + 3.5753·UIConM."""
    return float(0.0282 * _uicm(img) + 0.2953 * _uism(img) + 3.5753 * _uiconm(img))


# --------------------------------------------------------------------------- Bootstrap
def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Moyenne et intervalle de confiance (1-alpha) par bootstrap percentile."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(values.mean()), float(lo), float(hi)
