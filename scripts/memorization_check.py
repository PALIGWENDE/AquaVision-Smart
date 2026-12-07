"""Contrôle de mémorisation et de fuite (consigne : plus proche voisin en caractéristiques).

Pour chaque sortie restaurée du test UIEB, on cherche l'image d'entraînement la plus proche
(cosinus sur des caractéristiques AlexNet ImageNet, réseau d'évaluation jamais utilisé dans une
perte). Le seuil de quasi-doublon est fixé sur la VALIDATION : quantile 99 % des similarités
entre références de validation et train_B, c'est-à-dire entre images réellement distinctes.

    python scripts/memorization_check.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from aquavision.config import load_config
from aquavision.data.datasets import eval_transform, load_rgb
from aquavision.data.splits import load_split
from aquavision.memorization import (
    alexnet_features,
    duplicate_rate,
    duplicate_threshold,
    embed,
    nearest_neighbours,
)

METHODS = ["original", "grayworld_clahe", "A_baseline", "B_edge", "C_edge_color"]


def load_set(folder: Path, names: list[str], size: int) -> list[np.ndarray]:
    return [np.asarray(eval_transform(load_rgb(folder / n), size)) for n in names]


def neighbour_grid(queries, gallery, idx, sims, order, out: Path, n: int = 8) -> None:
    """Grille : ligne du haut = sorties test, ligne du bas = plus proche voisin d'entraînement."""
    import cv2

    tiles_top = [queries[i] for i in order[:n]]
    tiles_bot = [gallery[idx[i]].copy() for i in order[:n]]
    for t, i in zip(tiles_bot, order[:n], strict=True):
        cv2.putText(t, f"{sims[i]:.3f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    grid = np.vstack([np.hstack(tiles_top), np.hstack(tiles_bot)])
    Image.fromarray(grid).save(out, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("reports/restoration/images"))
    parser.add_argument("--out", type=Path, default=Path("reports/memorization"))
    parser.add_argument("--quantile", type=float, default=0.99)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    cfg = load_config()
    size = cfg["data"]["image_size"]
    raw_dir, ref_dir = Path(cfg["data"]["raw_dir"]), Path(cfg["data"]["ref_dir"])
    splits = Path(cfg["data"]["splits_dir"])
    train_a = load_split(splits / "uieb_train_A.txt")
    train_b = load_split(splits / "uieb_train_B.txt")
    val, test = load_split(splits / "uieb_val.txt"), load_split(splits / "uieb_test.txt")

    feat = alexnet_features(args.device)
    gal_b_img = load_set(ref_dir, train_b, size)
    gal_a_img = load_set(raw_dir, train_a, size)
    gal_b, gal_a = embed(gal_b_img, feat), embed(gal_a_img, feat)

    # Seuil fixé sur la validation (jamais sur le test)
    val_sims, _ = nearest_neighbours(embed(load_set(ref_dir, val, size), feat), gal_b)
    thr = duplicate_threshold(val_sims, args.quantile)

    args.out.mkdir(parents=True, exist_ok=True)
    rows, details = [], {"threshold": thr, "quantile": args.quantile, "methods": {}}
    queries = {"test_reference (témoin)": load_set(ref_dir, test, size)}
    for m in METHODS:
        queries[m] = load_set(args.images / m, test, size)

    for name, imgs in queries.items():
        q = embed(imgs, feat)
        sb, ib = nearest_neighbours(q, gal_b)
        sa, _ = nearest_neighbours(q, gal_a)
        rows.append({
            "requete": name,
            "sim_moy_trainB": round(float(sb.mean()), 4),
            "sim_max_trainB": round(float(sb.max()), 4),
            "taux_quasi_doublons_trainB": round(duplicate_rate(sb, thr), 4),
            "sim_moy_trainA": round(float(sa.mean()), 4),
            "taux_quasi_doublons_trainA": round(duplicate_rate(sa, thr), 4),
        })
        details["methods"][name] = {
            "nn_trainB": [train_b[i] for i in ib], "sim_trainB": sb.round(4).tolist(),
        }
        if name == "B_edge":
            order = np.argsort(-sb)
            neighbour_grid(imgs, gal_b_img, ib, sb, order, args.out / "nn_grid_B_top.jpg")
            rng = np.random.default_rng(0)
            neighbour_grid(imgs, gal_b_img, ib, sb, rng.permutation(len(imgs)),
                           args.out / "nn_grid_B_random.jpg")

    with open(args.out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "nearest_neighbours.json").write_text(json.dumps(details, indent=1))
    print(f"seuil (val, q{args.quantile:.2f}) = {thr:.4f}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
