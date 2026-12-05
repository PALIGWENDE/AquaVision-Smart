"""Crée et fige les partitions UIEB (à lancer une seule fois, puis versionner data/splits/)."""

from __future__ import annotations

import argparse
from pathlib import Path

from aquavision.data.splits import (
    check_no_leakage,
    list_paired_images,
    make_uieb_splits,
    save_splits,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw/uieb/raw-890"))
    p.add_argument("--ref-dir", type=Path, default=Path("data/raw/uieb/reference-890"))
    p.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    p.add_argument("--n-test", type=int, default=150)
    p.add_argument("--n-val", type=int, default=90)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="écraser des partitions existantes")
    args = p.parse_args()

    if (args.out_dir / "uieb_test.txt").exists() and not args.force:
        raise SystemExit("Partitions déjà figées : --force seulement en connaissance de cause.")

    names = list_paired_images(args.raw_dir, args.ref_dir)
    splits = make_uieb_splits(names, args.n_test, args.n_val, args.seed)
    check_no_leakage(splits)
    save_splits(splits, args.out_dir)
    for k, v in splits.as_dict().items():
        print(f"{k:8s}: {len(v)} images")


if __name__ == "__main__":
    main()
