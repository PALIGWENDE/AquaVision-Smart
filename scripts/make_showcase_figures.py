"""Figures for the paper and the presentation.

    python scripts/make_showcase_figures.py --lang en      # -> reports/figures/en/
    python scripts/make_showcase_figures.py --lang fr      # -> reports/figures/fr/

Reads outputs that already exist (reports/restoration/images, data/processed/trashcan_*,
outputs/detection, reports/*/summary.csv); no training is run.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from aquavision.data.datasets import eval_transform, load_rgb  # noqa: E402
from aquavision.data.splits import load_split  # noqa: E402
from aquavision.metrics import psnr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "reports" / "restoration" / "images"
RAW_DIR = ROOT / "data" / "raw" / "uieb" / "raw-890"
REF_DIR = ROOT / "data" / "raw" / "uieb" / "reference-890"
SPLITS = ROOT / "data" / "splits"
TRASHCAN = ROOT / "data" / "processed"
METHODS = ["original", "grayworld_clahe", "A_baseline", "B_edge", "C_edge_color"]

TEXT = {
    "en": {
        "methods": ["Raw", "Gray world + CLAHE", "A", "B (selected)", "C"],
        "methods_short": ["Raw", "Gray world\n+ CLAHE", "A", "B", "C"],
        "reference": "UIEB reference",
        "success": "Success", "failure": "Failure",
        "sf_title": "UIEB test: the 3 largest gains of B and its 3 worst images (PSNR below)",
        "ba_title": "UIEB test set: raw input, classical baseline, CycleGAN A/B/C and reference",
        "det_cols": ["Original images\n(i) detector trained on original",
                     "Restored by B\n(i) same detector, frozen",
                     "Restored by B\n(ii) detector retrained on B"],
        "det_title": "TrashCan test - white: ground truth; orange: detected debris; "
                     "blue: other detected object (seed 0, threshold chosen on validation)",
        "psnr": "PSNR on UIEB test (dB) ↑", "ssim": "SSIM on UIEB test ↑",
        "map": "TrashCan detection: mAP@50 ↑",
        "frozen": "(i) frozen detector", "retrained": "(ii) retrained detector",
        "orig_line": "original", "bars": "Bars: mean; whiskers: 95% bootstrap confidence interval",
        "ds_rows": ["train_A: raw images\n(325, scenes S1)",
                    "train_B: references\n(325, scenes S2)",
                    "test: raw | reference\n(150 pairs)", "TrashCan train\n(split by video)"],
        "ds_title": "Data: UIEB split into disjoint unpaired domains; TrashCan re-split by video",
        "modes": ["Original TrashCan image", "B applied at full resolution",
                  "B with low-resolution transfer (used)"],
        "dec": ".",
    },
    "fr": {
        "methods": ["Brute", "Gray world + CLAHE", "A", "B (retenu)", "C"],
        "methods_short": ["Brute", "Gray world\n+ CLAHE", "A", "B", "C"],
        "reference": "Référence UIEB",
        "success": "Réussite", "failure": "Échec",
        "sf_title": "Test UIEB : les 3 plus fortes améliorations de B et ses 3 pires images "
                    "(PSNR sous chaque image)",
        "ba_title": "Test UIEB : image brute, méthode classique, CycleGAN A/B/C et référence",
        "det_cols": ["Originales\n(i) détecteur entraîné sur originales",
                     "Restaurées par B\n(i) même détecteur, gelé",
                     "Restaurées par B\n(ii) détecteur réentraîné sur B"],
        "det_title": "TrashCan (test) - blanc : vérité terrain ; orange : déchet détecté ; "
                     "bleu : autre objet détecté (graine 0, seuil choisi sur la validation)",
        "psnr": "PSNR sur le test UIEB (dB) ↑", "ssim": "SSIM sur le test UIEB ↑",
        "map": "Détection TrashCan : mAP@50 ↑",
        "frozen": "(i) détecteur gelé", "retrained": "(ii) détecteur réentraîné",
        "orig_line": "originales",
        "bars": "Barres : moyenne ; traits : intervalle de confiance à 95 % (bootstrap)",
        "ds_rows": ["train_A : images brutes\n(325, scènes S1)",
                    "train_B : références\n(325, scènes S2 ≠ S1)",
                    "test : brute | référence\n(150 paires)",
                    "TrashCan (train)\n(partition par vidéo)"],
        "ds_title": "Données : UIEB en domaines disjoints, TrashCan re-partitionné par vidéo",
        "modes": ["Image TrashCan originale", "B appliqué en pleine résolution",
                  "B avec transfert basse résolution (retenu)"],
        "dec": ",",
    },
}


def read_rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def test_names() -> list[str]:
    return load_split(SPLITS / "uieb_test.txt")


def ref_image(name: str) -> np.ndarray:
    return np.asarray(eval_transform(load_rgb(REF_DIR / name), 128))


def restored(method: str, name: str) -> np.ndarray:
    return read_rgb(IMG / method / Path(name).with_suffix(".png").name)


def _off(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])


def before_after(t: dict, out_dir: Path, n: int = 5, seed: int = 7) -> Path:
    names = test_names()
    idx = np.random.default_rng(seed).choice(len(names), n, replace=False)
    fig, axes = plt.subplots(n, len(METHODS) + 1, figsize=(2.0 * (len(METHODS) + 1), 2.0 * n))
    for r, i in enumerate(idx):
        for c, m in enumerate(METHODS):
            axes[r, c].imshow(restored(m, names[i]))
            _off(axes[r, c])
        axes[r, -1].imshow(ref_image(names[i]))
        _off(axes[r, -1])
    for c, title in enumerate([*t["methods"], t["reference"]]):
        axes[0, c].set_title(title, fontsize=10, fontweight="bold")
    fig.suptitle(t["ba_title"], fontsize=11)
    fig.tight_layout()
    out = out_dir / "before_after_uieb.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def uieb_success_failure(t: dict, out_dir: Path, n: int = 3) -> Path:
    names = test_names()
    per = json.loads((ROOT / "reports" / "restoration" / "per_image.json").read_text())
    b = np.array(per["B_edge"]["psnr"])
    gain = b - np.array(per["original"]["psnr"])
    # sanity check: per_image.json follows the order of the test list
    assert abs(psnr(restored("B_edge", names[0]), ref_image(names[0])) - b[0]) < 0.05
    rows = [(i, "success") for i in np.argsort(-gain)[:n]] + \
           [(i, "failure") for i in np.argsort(b)[:n]]
    fig, axes = plt.subplots(len(rows), len(METHODS) + 1,
                             figsize=(2.1 * (len(METHODS) + 1), 2.25 * len(rows)))
    for r, (i, kind) in enumerate(rows):
        for c, m in enumerate(METHODS):
            ax = axes[r, c]
            ax.imshow(restored(m, names[i]))
            _off(ax)
            ax.set_xlabel(f"{per[m]['psnr'][i]:.1f} dB".replace(".", t["dec"]), fontsize=9)
        axes[r, -1].imshow(ref_image(names[i]))
        _off(axes[r, -1])
        color = "#1a7f37" if kind == "success" else "#c0392b"
        axes[r, 0].set_ylabel(t[kind], fontsize=11, fontweight="bold", color=color)
    for c, title in enumerate([*t["methods"], t["reference"]]):
        axes[0, c].set_title(title, fontsize=10, fontweight="bold")
    fig.suptitle(t["sf_title"], fontsize=12)
    fig.tight_layout()
    out = out_dir / "uieb_success_failure.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _yolo_boxes(label: Path, w: int, h: int) -> list[tuple[int, np.ndarray]]:
    boxes = []
    if label.exists():
        for line in label.read_text().split("\n"):
            if line.strip():
                c, x, y, bw, bh = map(float, line.split())
                boxes.append((int(c), np.array([(x - bw / 2) * w, (y - bh / 2) * h,
                                                (x + bw / 2) * w, (y + bh / 2) * h])))
    return boxes


def _draw(img: np.ndarray, gt, preds, names: list[str], show_conf: bool = True) -> np.ndarray:
    img = img.copy()
    t = max(2, img.shape[1] // 300)
    for _, b in gt:
        cv2.rectangle(img, tuple(b[:2].astype(int)), tuple(b[2:].astype(int)), (255, 255, 255), t)
    for c, b, conf in preds:
        col = (255, 140, 0) if names[c].startswith("trash") else (0, 200, 255)
        p1 = tuple(b[:2].astype(int))
        cv2.rectangle(img, p1, tuple(b[2:].astype(int)), col, t)
        label = names[c].replace("trash_", "") + (f" {conf:.2f}" if show_conf else "")
        cv2.putText(img, label, (p1[0], max(15, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3 * t, col, max(1, t // 2))
    return img


def class_names() -> list[str]:
    names = yaml.safe_load((TRASHCAN / "trashcan_original" / "data.yaml").read_text())["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else names


def trashcan_detections(t: dict, out_dir: Path, n: int = 3, seed: int = 0) -> Path:
    from ultralytics import YOLO

    names = class_names()
    runs = json.loads((ROOT / "reports" / "detection" / "runs.json").read_text())
    conf = {(r["protocol"], r["train"], r["test"]): r["conf_from_val"]
            for r in runs if r["seed"] == seed}
    det = ROOT / "outputs" / "detection"
    settings = [("original", "original", "i"), ("original", "B", "i"), ("B", "B", "ii")]
    # test images with several debris objects, each from a different video
    lab_dir = TRASHCAN / "trashcan_original" / "labels" / "test"
    trash_ids = {i for i, nm in enumerate(names) if nm.startswith("trash")}
    cands = []
    for lab in sorted(lab_dir.glob("*.txt")):
        cls = [int(float(ln.split()[0])) for ln in lab.read_text().split("\n") if ln.strip()]
        k = sum(c in trash_ids for c in cls)
        if k >= 2:
            cands.append((k, lab.stem))
    rng = np.random.default_rng(seed)
    picked, videos = [], set()
    for _, stem in sorted(cands, key=lambda x: (-x[0], rng.random())):
        vid = stem.split("_frame")[0]
        if vid not in videos:
            picked.append(stem)
            videos.add(vid)
        if len(picked) == n:
            break

    models = {}
    fig, axes = plt.subplots(n, len(settings), figsize=(5.2 * len(settings), 3.4 * n))
    for c, (train, test, proto) in enumerate(settings):
        weights = det / f"{train}_s{seed}" / "weights" / "best.pt"
        model = models.setdefault(train, YOLO(str(weights)))
        thr = conf[(proto, train, test)]  # threshold chosen on validation for this condition
        for r, stem in enumerate(picked):
            img_path = next((TRASHCAN / f"trashcan_{test}" / "images" / "test").glob(stem + ".*"))
            img = read_rgb(img_path)
            h, w = img.shape[:2]
            res = model.predict(str(img_path), imgsz=480, conf=thr, verbose=False)[0]
            preds = [(int(b.cls), b.xyxy[0].cpu().numpy(), float(b.conf)) for b in res.boxes]
            gt = _yolo_boxes(lab_dir / f"{stem}.txt", w, h)
            axes[r, c].imshow(_draw(img, gt, preds, names))
            _off(axes[r, c])
        axes[0, c].set_title(t["det_cols"][c], fontsize=11, fontweight="bold")
    fig.suptitle(t["det_title"], fontsize=12)
    fig.tight_layout()
    out = out_dir / "trashcan_detections.jpg"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def _parse(cell: str) -> tuple[float, float, float]:
    """'m [lo, hi]' or 'm ± s [lo, hi]' -> (m, lo, hi)."""
    mean = float(cell.split(" ")[0])
    lo, hi = (float(x) for x in cell.split("[")[1].rstrip("]").split(","))
    return mean, lo, hi


def summary_chart(t: dict, out_dir: Path) -> Path:
    with (ROOT / "reports" / "restoration" / "summary.csv").open(encoding="utf-8") as f:
        rest = {r["method"]: r for r in csv.DictReader(f)}
    with (ROOT / "reports" / "detection" / "summary.csv").open(encoding="utf-8") as f:
        det = list(csv.DictReader(f))
    labels = t["methods_short"]
    colors = ["#9aa5ab", "#c9a227", "#5b8fb9", "#0b5d7a", "#2a9d8f"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, metric in [(axes[0], "psnr"), (axes[1], "ssim")]:
        vals = [_parse(rest[k][metric]) for k in METHODS]
        m = [v[0] for v in vals]
        err = [[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]]
        ax.bar(labels, m, yerr=err, color=colors, capsize=4)
        ax.set_title(t[metric], fontweight="bold")
        ax.set_ylim(min(m) * 0.9, max(m) * 1.04)
        fmt = "{:.2f}" if metric == "psnr" else "{:.3f}"
        for i, v in enumerate(m):
            ax.annotate(fmt.format(v).replace(".", t["dec"]), (i, v), ha="center", va="bottom",
                        fontsize=8, xytext=(-14, 3), textcoords="offset points")
        ax.spines[["top", "right"]].set_visible(False)

    ax = axes[2]
    tests = ["original", "grayworld_clahe", "A", "B", "C"]
    x = np.arange(len(tests))
    base = None
    for off, proto, name, col in [(-0.2, "i", t["frozen"], "#9aa5ab"),
                                  (0.2, "ii", t["retrained"], "#0b5d7a")]:
        vals = []
        for test in tests:
            row = next((r for r in det if r["protocol"] == proto and r["test"] == test), None)
            if row is None:  # under (ii) the 'original' condition is the same detector as (i)
                row = next(r for r in det if r["protocol"] == "i" and r["test"] == "original")
            vals.append(_parse(row["all_mAP50"]))
        base = vals[0][0]
        m = [v[0] for v in vals]
        err = [[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]]
        ax.bar(x + off, m, width=0.4, yerr=err, color=col, capsize=3, label=name)
    ax.axhline(base, color="#c0392b", ls="--", lw=1)
    ax.text(4.45, base + 0.002, t["orig_line"], color="#c0392b", fontsize=8, ha="right",
            va="bottom")
    ax.set_xticks(x, labels)
    ax.set_title(t["map"], fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_ylim(0, 0.23)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(t["bars"], fontsize=10, color="#555")
    fig.tight_layout()
    out = out_dir / "results_summary.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def dataset_overview(t: dict, out_dir: Path, seed: int = 3) -> Path:
    rng = np.random.default_rng(seed)
    a = [load_split(SPLITS / "uieb_train_A.txt")[i] for i in rng.choice(325, 3, replace=False)]
    b = [load_split(SPLITS / "uieb_train_B.txt")[i] for i in rng.choice(325, 3, replace=False)]
    te = [test_names()[i] for i in rng.choice(150, 3, replace=False)]
    data = TRASHCAN / "trashcan_original"
    names = class_names()
    labels = [lb for lb in sorted((data / "labels" / "train").glob("*.txt"))
              if len(lb.read_text().split("\n")) > 3]
    tc = [labels[i] for i in rng.choice(len(labels), 3, replace=False)]

    fig, axes = plt.subplots(4, 3, figsize=(10, 12.5))
    for c in range(3):
        axes[0, c].imshow(np.asarray(eval_transform(load_rgb(RAW_DIR / a[c]), 128)))
        axes[1, c].imshow(ref_image(b[c]))
        pair = [np.asarray(eval_transform(load_rgb(d / te[c]), 128)) for d in (RAW_DIR, REF_DIR)]
        axes[2, c].imshow(np.concatenate(pair, axis=1))
        img_path = next((data / "images" / "train").glob(tc[c].stem + ".*"))
        img = read_rgb(img_path)
        gt = _yolo_boxes(tc[c], img.shape[1], img.shape[0])
        axes[3, c].imshow(_draw(img, [], [(k, bx, 1.0) for k, bx in gt], names, False))
        for r in range(4):
            _off(axes[r, c])
    for r, title in enumerate(t["ds_rows"]):
        axes[r, 0].set_ylabel(title, fontsize=10, fontweight="bold")
    fig.suptitle(t["ds_title"], fontsize=12)
    fig.tight_layout()
    out = out_dir / "dataset_overview.jpg"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def restore_modes(t: dict, out_dir: Path, n: int = 3, seed: int = 1) -> Path:
    """Generator B applied directly at full resolution vs low-resolution delta transfer."""
    from aquavision.restorers import CycleGANRestorer

    ckpt = ROOT / "models" / "release" / "cyclegan_B_edge_G_AB.pt"
    if not ckpt.exists():
        ckpt = ROOT / "outputs" / "B_edge" / "final.pt"
    direct = CycleGANRestorer(ckpt)
    transfer = CycleGANRestorer(ckpt, work_size=128)
    imgs = sorted((TRASHCAN / "trashcan_original" / "images" / "test").glob("*.jpg"))
    picks = [imgs[i] for i in np.random.default_rng(seed).choice(len(imgs), n, replace=False)]
    fig, axes = plt.subplots(n, 3, figsize=(13, 2.9 * n))
    for r, path in enumerate(picks):
        img = read_rgb(path)
        for c, out in enumerate([img, direct.restore(img), transfer.restore(img)]):
            axes[r, c].imshow(out)
            _off(axes[r, c])
    for c, title in enumerate(t["modes"]):
        axes[0, c].set_title(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    out = out_dir / "trashcan_restore_modes.jpg"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lang", choices=list(TEXT), default="en")
    p.add_argument("--skip-detection", action="store_true", help="no YOLO inference")
    args = p.parse_args()
    t = TEXT[args.lang]
    out_dir = ROOT / "reports" / "figures" / args.lang
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = [dataset_overview, before_after, uieb_success_failure, summary_chart, restore_modes]
    if not args.skip_detection:
        figs.append(trashcan_detections)
    for fn in figs:
        print("written", fn(t, out_dir))


if __name__ == "__main__":
    main()
