"""Préparation de TrashCan 1.0 (version « instance », 22 classes) au format YOLO.

Le découpage officiel train/val partage 113 vidéos sur 115 : des images quasi identiques
(trames consécutives) se retrouvent des deux côtés. On re-partitionne donc **par vidéo**
l'ensemble des 7 212 images en train / val / test disjoints.
"""

from __future__ import annotations

import json
import random
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

TRASH_PREFIX = "trash_"
_VIDEO_RE = re.compile(r"^(vid_\d+)")


@dataclass
class CocoImage:
    file_name: str
    width: int
    height: int
    boxes: list[tuple[int, float, float, float, float]]  # (classe 0-based, x, y, w, h) en pixels


def video_id(file_name: str) -> str:
    m = _VIDEO_RE.match(file_name)
    return m.group(1) if m else Path(file_name).stem


def load_coco(json_paths: list[Path]) -> tuple[list[CocoImage], list[str]]:
    """Fusionne plusieurs fichiers COCO ; renvoie les images et la liste ordonnée des classes."""
    images: dict[str, CocoImage] = {}
    names: list[str] | None = None
    for path in json_paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cats = sorted(data["categories"], key=lambda c: c["id"])
        cat_names = [c["name"] for c in cats]
        if names is None:
            names = cat_names
        elif names != cat_names:
            raise ValueError("Catégories différentes entre fichiers COCO.")
        id_to_idx = {c["id"]: i for i, c in enumerate(cats)}
        by_id = {}
        for img in data["images"]:
            ci = CocoImage(img["file_name"], img["width"], img["height"], [])
            images[img["file_name"]] = ci
            by_id[img["id"]] = ci
        for ann in data["annotations"]:
            x, y, w, h = ann["bbox"]
            if w > 1 and h > 1:
                by_id[ann["image_id"]].boxes.append((id_to_idx[ann["category_id"]], x, y, w, h))
    return sorted(images.values(), key=lambda i: i.file_name), names or []


def split_by_video(
    images: list[CocoImage], test_frac: float = 0.15, val_frac: float = 0.10, seed: int = 42
) -> dict[str, list[str]]:
    """Partition par vidéo (aucune vidéo partagée entre partitions)."""
    videos = sorted({video_id(i.file_name) for i in images})
    random.Random(seed).shuffle(videos)
    n_test = round(len(videos) * test_frac)
    n_val = round(len(videos) * val_frac)
    groups = {
        "test": set(videos[:n_test]),
        "val": set(videos[n_test : n_test + n_val]),
        "train": set(videos[n_test + n_val :]),
    }
    return {
        split: sorted(i.file_name for i in images if video_id(i.file_name) in vids)
        for split, vids in groups.items()
    }


def check_video_disjoint(splits: dict[str, list[str]]) -> None:
    sets = {k: {video_id(f) for f in v} for k, v in splits.items()}
    keys = list(sets)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if sets[a] & sets[b]:
                raise AssertionError(f"Vidéos partagées entre {a} et {b}")


def yolo_label_lines(img: CocoImage) -> list[str]:
    lines = []
    for cls, x, y, w, h in img.boxes:
        cx = min(max((x + w / 2) / img.width, 0.0), 1.0)
        cy = min(max((y + h / 2) / img.height, 0.0), 1.0)
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w / img.width:.6f} {h / img.height:.6f}")
    return lines


def build_yolo_dataset(
    images: list[CocoImage],
    class_names: list[str],
    splits: dict[str, list[str]],
    image_paths: dict[str, Path],
    out_root: Path,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Path:
    """Écrit images/{split}, labels/{split} et data.yaml. ``transform`` : restauration."""
    by_name = {i.file_name: i for i in images}
    for split, files in splits.items():
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for name in files:
            dst = out_root / "images" / split / name
            if not dst.exists():
                if transform is None:
                    shutil.copy2(image_paths[name], dst)
                else:
                    with Image.open(image_paths[name]) as im:
                        arr = np.asarray(im.convert("RGB"))
                    Image.fromarray(transform(arr)).save(dst, quality=95)
            label = out_root / "labels" / split / f"{Path(name).stem}.txt"
            label.write_text("\n".join(yolo_label_lines(by_name[name])), encoding="utf-8")
    yaml_lines = [
        f"path: {out_root.resolve().as_posix()}",
        "train: images/train", "val: images/val", "test: images/test", "names:",
    ]
    yaml_lines += [f"  {i}: {n}" for i, n in enumerate(class_names)]
    data_yaml = out_root / "data.yaml"
    data_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return data_yaml


def find_image_paths(root: Path, names: list[str]) -> dict[str, Path]:
    """Associe chaque nom de fichier à son chemin (les images sont dans train/ ou val/)."""
    index = {p.name: p for p in Path(root).rglob("*.jpg")}
    missing = [n for n in names if n not in index]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images introuvables, ex. {missing[:3]}")
    return {n: index[n] for n in names}


def save_splits(splits: dict[str, list[str]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in splits.items():
        (out_dir / f"trashcan_{k}.txt").write_text("\n".join(v) + "\n", encoding="utf-8")


def load_splits(out_dir: Path) -> dict[str, list[str]]:
    return {
        k: (out_dir / f"trashcan_{k}.txt").read_text(encoding="utf-8").split()
        for k in ("train", "val", "test")
    }


def trash_class_ids(class_names: list[str]) -> list[int]:
    return [i for i, n in enumerate(class_names) if n.startswith(TRASH_PREFIX)]
