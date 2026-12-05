"""Évalue les méthodes de restauration sur le **test UIEB** (PSNR, SSIM, UIQM, UCIQE + IC 95 %).

    python scripts/evaluate_restoration.py --checkpoints outputs/A_baseline/final.pt ...

À lancer uniquement une fois les modèles figés : le test ne sert jamais aux choix.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from aquavision.data.datasets import eval_transform, load_rgb
from aquavision.data.splits import load_split
from aquavision.metrics import bootstrap_ci, psnr, ssim, uciqe, uiqm
from aquavision.restorers import (
    CycleGANRestorer,
    GrayWorldClaheRestorer,
    IdentityRestorer,
    Restorer,
)

METRICS = {"psnr": psnr, "ssim": ssim}
NO_REF_METRICS = {"uiqm": uiqm, "uciqe": uciqe}


def evaluate(restorer: Restorer, raw_dir: Path, ref_dir: Path, files: list[str], size: int,
             save_dir: Path | None) -> dict[str, list[float]]:
    per_image: dict[str, list[float]] = {k: [] for k in (*METRICS, *NO_REF_METRICS)}
    for name in files:
        raw = np.asarray(eval_transform(load_rgb(raw_dir / name), size))
        ref = np.asarray(eval_transform(load_rgb(ref_dir / name), size))
        out = restorer.restore(raw)
        for k, fn in METRICS.items():
            per_image[k].append(fn(out, ref))
        for k, fn in NO_REF_METRICS.items():
            per_image[k].append(fn(out))
        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(out).save(save_dir / Path(name).with_suffix(".png").name)
    return per_image


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw/uieb/raw-890"))
    p.add_argument("--ref-dir", type=Path, default=Path("data/raw/uieb/reference-890"))
    p.add_argument("--split", type=Path, default=Path("data/splits/uieb_test.txt"))
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--checkpoints", nargs="*", default=[], type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/restoration"))
    p.add_argument("--save-images", action="store_true")
    args = p.parse_args()

    restorers: list[Restorer] = [IdentityRestorer(), GrayWorldClaheRestorer()]
    restorers += [CycleGANRestorer(c, name=c.parent.name) for c in args.checkpoints]
    files = load_split(args.split)
    args.out.mkdir(parents=True, exist_ok=True)

    rows, raw_scores = [], {}
    for r in restorers:
        save = args.out / "images" / r.name if args.save_images else None
        scores = evaluate(r, args.raw_dir, args.ref_dir, files, args.size, save)
        raw_scores[r.name] = scores
        row = {"method": r.name}
        for k, v in scores.items():
            mean, lo, hi = bootstrap_ci(np.array(v))
            row[k] = f"{mean:.4f} [{lo:.4f}, {hi:.4f}]"
        rows.append(row)
        print(row)

    with open(args.out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "per_image.json").write_text(json.dumps(raw_scores), encoding="utf-8")


if __name__ == "__main__":
    main()
