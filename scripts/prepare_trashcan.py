"""Prépare TrashCan par méthode de restauration (mêmes labels YOLO, seules les images changent).

    python scripts/prepare_trashcan.py --methods original grayworld_clahe A B C

Les partitions par vidéo sont figées au premier lancement dans data/splits/trashcan_*.txt.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from aquavision.detection import trashcan as tc
from aquavision.restorers import CycleGANRestorer, GrayWorldClaheRestorer, Restorer

ROOT = Path("data/raw/trashcan/dataset/instance_version")
CHECKPOINTS = {
    "A": Path("outputs/A_baseline/final.pt"),
    "B": Path("outputs/B_edge/final.pt"),
    "C": Path("outputs/C_edge_color/final.pt"),
}


RELEASE = Path("models/release")


def checkpoint_for(method: str) -> Path:
    """Local training checkpoint if present, otherwise the released G_AB weights (GitHub v1.0)."""
    local = CHECKPOINTS[method]
    return local if local.exists() else RELEASE / f"cyclegan_{local.parent.name}_G_AB.pt"


def make_restorer(method: str, work_size: int) -> Restorer | None:
    if method == "original":
        return None
    if method == "grayworld_clahe":
        return GrayWorldClaheRestorer()
    return CycleGANRestorer(checkpoint_for(method), name=method, work_size=work_size)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methods", nargs="+", default=["original", "grayworld_clahe", "A", "B", "C"])
    p.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    p.add_argument("--out-root", type=Path, default=Path("data/processed"))
    p.add_argument("--work-size", type=int, default=128)
    args = p.parse_args()

    images, names = tc.load_coco([ROOT / "instances_train_trashcan.json",
                                  ROOT / "instances_val_trashcan.json"])
    if (args.splits_dir / "trashcan_test.txt").exists():
        splits = tc.load_splits(args.splits_dir)
    else:
        splits = tc.split_by_video(images)
        tc.save_splits(splits, args.splits_dir)
    tc.check_video_disjoint(splits)
    print({k: len(v) for k, v in splits.items()})
    paths = tc.find_image_paths(ROOT, [i.file_name for i in images])

    for method in args.methods:
        restorer = make_restorer(method, args.work_size)
        total = sum(len(v) for v in splits.values())
        bar = tqdm(total=total, desc=method)

        def transform(img, r=restorer, b=bar):
            b.update(1)
            return r.restore(img)

        yaml = tc.build_yolo_dataset(
            images, names, splits, paths, args.out_root / f"trashcan_{method}",
            transform=None if restorer is None else transform,
        )
        bar.close()
        print(f"{method}: {yaml}")


if __name__ == "__main__":
    main()
