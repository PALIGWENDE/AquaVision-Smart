"""Figures de présentation : réussites/échecs UIEB, détections TrashCan, graphique de synthèse.

Lit les sorties déjà produites (reports/restoration/images, data/processed/trashcan_*,
outputs/detection) ; écrit dans reports/figures/.
"""

from __future__ import annotations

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
OUT = ROOT / "reports" / "figures"
IMG = ROOT / "reports" / "restoration" / "images"
REF_DIR = ROOT / "data" / "raw" / "uieb" / "reference-890"
COLS = [("original", "Brute"), ("grayworld_clahe", "Gray world + CLAHE"), ("A_baseline", "A"),
        ("B_edge", "B (retenu)"), ("C_edge_color", "C")]


def read_rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def uieb_success_failure(n: int = 3) -> Path:
    names = load_split(ROOT / "data" / "splits" / "uieb_test.txt")
    per = json.loads((ROOT / "reports" / "restoration" / "per_image.json").read_text())
    b = np.array(per["B_edge"]["psnr"])
    gain = b - np.array(per["original"]["psnr"])
    # contrôle : l'ordre de per_image.json est bien celui de la liste de test
    ref0 = np.asarray(eval_transform(load_rgb(REF_DIR / names[0]), 128))
    assert abs(psnr(read_rgb(IMG / "B_edge" / Path(names[0]).with_suffix(".png").name), ref0)
               - b[0]) < 0.05, "ordre des images incohérent"
    best = list(np.argsort(-gain)[:n])
    worst = list(np.argsort(b)[:n])
    rows = [(i, "Réussite") for i in best] + [(i, "Échec") for i in worst]

    fig, axes = plt.subplots(len(rows), len(COLS) + 1, figsize=(2.1 * (len(COLS) + 1),
                                                                2.25 * len(rows)))
    for r, (i, kind) in enumerate(rows):
        name = Path(names[i]).with_suffix(".png").name
        for c, (m, title) in enumerate(COLS):
            ax = axes[r, c]
            ax.imshow(read_rgb(IMG / m / name))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"{per[m]['psnr'][i]:.1f} dB".replace(".", ","), fontsize=9)
            if r == 0:
                ax.set_title(title, fontsize=10, fontweight="bold")
        ax = axes[r, -1]
        ax.imshow(np.asarray(eval_transform(load_rgb(REF_DIR / names[i]), 128)))
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title("Référence UIEB", fontsize=10, fontweight="bold")
        color = "#1a7f37" if kind == "Réussite" else "#c0392b"
        axes[r, 0].set_ylabel(kind, fontsize=11, fontweight="bold", color=color)
    fig.suptitle("Test UIEB : les 3 plus fortes améliorations de B et ses 3 pires images "
                 "(PSNR sous chaque image)", fontsize=12)
    fig.tight_layout()
    out = OUT / "uieb_reussites_echecs.png"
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


def _draw(img: np.ndarray, gt, preds, names: list[str]) -> np.ndarray:
    img = img.copy()
    t = max(2, img.shape[1] // 300)
    for _, b in gt:
        cv2.rectangle(img, tuple(b[:2].astype(int)), tuple(b[2:].astype(int)), (255, 255, 255), t)
    for c, b, conf in preds:
        col = (255, 140, 0) if names[c].startswith("trash") else (0, 200, 255)
        p1 = tuple(b[:2].astype(int))
        cv2.rectangle(img, p1, tuple(b[2:].astype(int)), col, t)
        label = f"{names[c].replace('trash_', '')} {conf:.2f}"
        cv2.putText(img, label, (p1[0], max(15, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3 * t, col, max(1, t // 2))
    return img


def trashcan_detections(n: int = 3, seed: int = 0) -> Path:
    from ultralytics import YOLO

    data = ROOT / "data" / "processed"
    names = yaml.safe_load((data / "trashcan_original" / "data.yaml").read_text())["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
    runs = json.loads((ROOT / "reports" / "detection" / "runs.json").read_text())
    conf = {(r["protocol"], r["train"], r["test"]): r["conf_from_val"]
            for r in runs if r["seed"] == seed}
    det = ROOT / "outputs" / "detection"
    settings = [
        ("Originales\n(i) détecteur entraîné sur originales", "original", "original", "i"),
        ("Restaurées par B\n(i) même détecteur, gelé", "original", "B", "i"),
        ("Restaurées par B\n(ii) détecteur réentraîné sur B", "B", "B", "ii"),
    ]
    # images de test contenant plusieurs déchets, prises dans des vidéos différentes
    lab_dir = data / "trashcan_original" / "labels" / "test"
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
    for c, (title, train, test, proto) in enumerate(settings):
        weights = det / f"{train}_s{seed}" / "weights" / "best.pt"
        model = models.setdefault(train, YOLO(str(weights)))
        thr = conf[(proto, train, test)]  # seuil choisi sur la validation pour cette condition
        for r, stem in enumerate(picked):
            img_path = next((data / f"trashcan_{test}" / "images" / "test").glob(stem + ".*"))
            img = read_rgb(img_path)
            h, w = img.shape[:2]
            res = model.predict(str(img_path), imgsz=480, conf=thr, verbose=False)[0]
            preds = [(int(b.cls), b.xyxy[0].cpu().numpy(), float(b.conf)) for b in res.boxes]
            gt = _yolo_boxes(lab_dir / f"{stem}.txt", w, h)
            ax = axes[r, c]
            ax.imshow(_draw(img, gt, preds, names))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=11, fontweight="bold")
    fig.suptitle("TrashCan (test) — blanc : vérité terrain ; orange : déchet détecté ; "
                 "bleu : autre objet détecté (graine 0, seuil choisi sur la validation)",
                 fontsize=12)
    fig.tight_layout()
    out = OUT / "trashcan_detections.jpg"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def _parse(cell: str) -> tuple[float, float, float]:
    mean = float(cell.split(" ")[0])
    lo, hi = (float(x) for x in cell.split("[")[1].rstrip("]").split(","))
    return mean, lo, hi


def summary_chart() -> Path:
    rest = {r["method"]: r for r in csv.DictReader(
        (ROOT / "reports" / "restoration" / "summary.csv").open(encoding="utf-8"))}
    det = list(csv.DictReader((ROOT / "reports" / "detection" / "summary.csv")
                              .open(encoding="utf-8")))
    labels = ["Brute", "Gray world\n+ CLAHE", "A", "B", "C"]
    keys = ["original", "grayworld_clahe", "A_baseline", "B_edge", "C_edge_color"]
    colors = ["#9aa5ab", "#c9a227", "#5b8fb9", "#0b5d7a", "#2a9d8f"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, metric, title in [(axes[0], "psnr", "PSNR sur le test UIEB (dB) ↑"),
                              (axes[1], "ssim", "SSIM sur le test UIEB ↑")]:
        vals = [_parse(rest[k][metric]) for k in keys]
        m = [v[0] for v in vals]
        err = [[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]]
        ax.bar(labels, m, yerr=err, color=colors, capsize=4)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(min(m) * 0.9, max(m) * 1.04)
        for i, v in enumerate(m):
            ax.annotate(f"{v:.2f}".replace(".", ",") if metric == "psnr" else
                    f"{v:.3f}".replace(".", ","), (i, v), ha="center", va="bottom", fontsize=8,
                    xytext=(0, 6), textcoords="offset points")
        ax.spines[["top", "right"]].set_visible(False)

    ax = axes[2]
    tests = ["original", "grayworld_clahe", "A", "B", "C"]
    x = np.arange(len(tests))
    for off, proto, name, col in [(-0.2, "i", "(i) détecteur gelé", "#9aa5ab"),
                                  (0.2, "ii", "(ii) détecteur réentraîné", "#0b5d7a")]:
        vals = []
        for t in tests:
            row = next((r for r in det if r["protocol"] == proto and r["test"] == t), None)
            if row is None and t == "original":  # en (ii) la condition « originales » = (i)
                row = next(r for r in det if r["protocol"] == "i" and r["test"] == "original")
            vals.append(_parse(row["all_mAP50"]))
        m = [v[0] for v in vals]
        err = [[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]]
        ax.bar(x + off, m, width=0.4, yerr=err, color=col, capsize=3, label=name)
    ax.axhline(0.1607, color="#c0392b", ls="--", lw=1)
    ax.text(4.45, 0.163, "originales", color="#c0392b", fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x, labels)
    ax.set_title("Détection TrashCan : mAP@50 ↑", fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_ylim(0, 0.23)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Barres : moyenne ; traits : intervalle de confiance à 95 % (bootstrap)",
                 fontsize=10, color="#555")
    fig.tight_layout()
    out = OUT / "synthese_resultats.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (uieb_success_failure, summary_chart, trashcan_detections):
        print("écrit", fn())


if __name__ == "__main__":
    main()
