"""Protocoles applicatifs de la fiche, avec YOLOv8n (poids COCO préentraînés autorisés).

(i)  détecteur entraîné sur TrashCan **original**, gelé, évalué sur le test original et restauré
     -> mesure le décalage de domaine introduit par la restauration ;
(ii) même détecteur **réentraîné** sur le train restauré, évalué sur le test restauré
     -> mesure l'intérêt réel de la restauration.

Seuil de confiance (pour le rappel) choisi sur la **validation** du domaine d'entraînement.
3 graines par condition ; mAP + IC 95 % bootstrap sur les images du test.

    python scripts/detection_protocols.py --stage train     # entraîne tous les détecteurs
    python scripts/detection_protocols.py --stage evaluate  # évalue et écrit reports/detection/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from aquavision.detection.metrics import DetectionEvaluator, ImageResult
from aquavision.detection.trashcan import trash_class_ids

DATA = Path("data/processed")
RUNS = Path("outputs/detection")
METHODS = ["original", "grayworld_clahe", "A", "B", "C"]


def keep_awake() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def weights_path(train_domain: str, seed: int) -> Path:
    return RUNS / f"{train_domain}_s{seed}" / "weights" / "best.pt"


def completed_epochs(run_dir: Path) -> int:
    """Nombre d'époques terminées d'après results.csv (0 si absent)."""
    csv = run_dir / "results.csv"
    if not csv.exists():
        return 0
    lines = [ln for ln in csv.read_text().splitlines()[1:] if ln.strip()]
    return int(float(lines[-1].split(",")[0])) if lines else 0


def train(
    domain: str, seed: int, epochs: int, imgsz: int, batch: int, base: str, workers: int
) -> None:
    from ultralytics import YOLO

    run_dir = RUNS / f"{domain}_s{seed}"
    if completed_epochs(run_dir) >= epochs and weights_path(domain, seed).exists():
        print(f"[skip] {domain} graine {seed} déjà entraîné")
        return
    last = run_dir / "weights" / "last.pt"
    if last.exists():
        # Entraînement interrompu (coupure, mise en veille) : reprise au dernier checkpoint
        print(f"[reprise] {domain} graine {seed} depuis {last}")
        YOLO(str(last)).train(resume=True, workers=workers)
        return
    model = YOLO(base)
    model.train(
        data=str(DATA / f"trashcan_{domain}" / "data.yaml"), epochs=epochs, imgsz=imgsz,
        batch=batch, seed=seed, deterministic=True, project=str(RUNS.resolve()),
        name=f"{domain}_s{seed}", exist_ok=True, workers=workers, amp=True, plots=False,
        verbose=False,
    )


def load_labels(label_file: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    if not label_file.exists() or not label_file.read_text().strip():
        return np.zeros((0, 4)), np.zeros(0, int)
    arr = np.loadtxt(label_file, ndmin=2)
    cls, cx, cy, bw, bh = arr.T
    boxes = np.stack(
        [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], 1
    )
    return boxes, cls.astype(int)


def predict(weights: Path, domain: str, split: str, imgsz: int) -> list[ImageResult]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    img_dir = DATA / f"trashcan_{domain}" / "images" / split
    lbl_dir = DATA / f"trashcan_{domain}" / "labels" / split
    results = []
    for r in model.predict(source=str(img_dir), imgsz=imgsz, conf=0.001, iou=0.6,
                           max_det=100, stream=True, verbose=False):
        h, w = r.orig_shape
        gt_b, gt_c = load_labels(lbl_dir / f"{Path(r.path).stem}.txt", w, h)
        b = r.boxes
        results.append(ImageResult(
            gt_b, gt_c, b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int),
            b.conf.cpu().numpy(),
        ))
    return results


def evaluate(seeds: list[int], imgsz: int, n_boot: int) -> None:
    out = Path("reports/detection")
    out.mkdir(parents=True, exist_ok=True)
    names = _class_names()
    trash = trash_class_ids(names)
    conditions = [("i", "original", m) for m in METHODS] + [("ii", m, m) for m in METHODS[1:]]
    rows = []
    for protocol, train_dom, test_dom in conditions:
        for seed in seeds:
            w = weights_path(train_dom, seed)
            if not w.exists():
                print(f"[manquant] {w}")
                continue
            val = DetectionEvaluator(predict(w, train_dom, "val", imgsz), len(names))
            conf = val.best_f1_conf()
            test = DetectionEvaluator(predict(w, test_dom, "test", imgsz), len(names))
            all_cls = test.bootstrap(n_boot, seed=seed, conf=conf)
            trash_cls = test.bootstrap(n_boot, seed=seed, conf=conf, classes=trash)
            per_class = test.compute(conf=conf)
            row = {
                "protocol": protocol, "train": train_dom, "test": test_dom, "seed": seed,
                "conf_from_val": conf,
                **{f"all_{k}": v for k, v in all_cls.items()},
                **{f"trash_{k}": v for k, v in trash_cls.items()},
                "ap50_per_class": dict(
                    zip(names, map(float, per_class["ap50_per_class"]), strict=True)
                ),
            }
            rows.append(row)
            print(protocol, train_dom, "->", test_dom, seed,
                  f"mAP50={all_cls['mAP50'][0]:.4f} trash_mAP50={trash_cls['mAP50'][0]:.4f}")
    (out / "runs.json").write_text(json.dumps(rows, indent=1, default=_nan), encoding="utf-8")
    _summary(rows, out / "summary.csv")


def _nan(o):
    return None if isinstance(o, float) and np.isnan(o) else o


def _summary(rows: list[dict], path: Path) -> None:
    """Moyenne ± écart-type sur les graines (IC bootstrap moyen indiqué entre crochets)."""
    keys = ["all_mAP50", "all_mAP50_95", "all_recall", "trash_mAP50", "trash_recall"]
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["protocol"], r["train"], r["test"]), []).append(r)
    lines = ["protocol,train,test,n_seeds," + ",".join(keys)]
    for (proto, tr, te), rs in groups.items():
        cells = []
        for k in keys:
            pts = np.array([r[k][0] for r in rs])
            lo = np.mean([r[k][1] for r in rs])
            hi = np.mean([r[k][2] for r in rs])
            cells.append(f"\"{pts.mean():.4f} ± {pts.std(ddof=1) if len(pts) > 1 else 0:.4f} "
                         f"[{lo:.4f}, {hi:.4f}]\"")
        lines.append(f"{proto},{tr},{te},{len(rs)}," + ",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


def _class_names() -> list[str]:
    import yaml

    data = yaml.safe_load((DATA / "trashcan_original" / "data.yaml").read_text(encoding="utf-8"))
    return [data["names"][i] for i in sorted(data["names"])]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["train", "evaluate"], required=True)
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=480)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--base", default="yolov8n.pt")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--workers", type=int, default=2, help="2 suffit et ménage la RAM (16 Go)")
    args = p.parse_args()
    keep_awake()
    if args.stage == "train":
        for seed in args.seeds:  # graine par graine : résultats partiels exploitables plus tôt
            for m in args.methods:
                train(m, seed, args.epochs, args.imgsz, args.batch, args.base, args.workers)
    else:
        evaluate(args.seeds, args.imgsz, args.n_boot)


if __name__ == "__main__":
    main()
