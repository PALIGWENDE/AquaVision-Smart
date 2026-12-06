"""mAP et rappel avec intervalles de confiance par bootstrap sur les images du test.

L'appariement détection ↔ vérité terrain se fait image par image ; il ne dépend donc pas
du ré-échantillonnage. Chaque tirage bootstrap ne fait que pondérer les images, ce qui
rend le calcul rapide (pas de nouvelle inférence).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


@dataclass
class ImageResult:
    gt_boxes: np.ndarray  # (G,4) xyxy
    gt_classes: np.ndarray  # (G,)
    pred_boxes: np.ndarray  # (P,4) xyxy
    pred_classes: np.ndarray  # (P,)
    pred_scores: np.ndarray  # (P,)
    tp: np.ndarray = field(default=None)  # (P, n_iou) bool, rempli par match()


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(res: ImageResult, iou_thresholds: np.ndarray = IOU_THRESHOLDS) -> ImageResult:
    """Appariement glouton par score décroissant, même classe, pour chaque seuil d'IoU."""
    order = np.argsort(-res.pred_scores, kind="stable")
    for attr in ("pred_boxes", "pred_classes", "pred_scores"):
        setattr(res, attr, getattr(res, attr)[order])
    ious = box_iou(res.pred_boxes, res.gt_boxes)
    tp = np.zeros((len(res.pred_boxes), len(iou_thresholds)), dtype=bool)
    for t, thr in enumerate(iou_thresholds):
        used = np.zeros(len(res.gt_boxes), dtype=bool)
        for p in range(len(res.pred_boxes)):
            cand = (res.gt_classes == res.pred_classes[p]) & ~used
            if not cand.any():
                continue
            iou = np.where(cand, ious[p], -1.0)
            g = int(np.argmax(iou))
            if iou[g] >= thr:
                tp[p, t] = True
                used[g] = True
    res.tp = tp
    return res


def _average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """AP par interpolation COCO à 101 points."""
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    idx = np.searchsorted(mrec, x, side="left")
    return float(np.mean(np.where(idx < len(mpre), mpre[np.clip(idx, 0, len(mpre) - 1)], 0.0)))


class DetectionEvaluator:
    def __init__(self, results: list[ImageResult], n_classes: int) -> None:
        self.n_classes = n_classes
        self.results = [r if r.tp is not None else match(r) for r in results]
        n_iou = len(IOU_THRESHOLDS)
        # Tableaux concaténés (une ligne par détection) pour un bootstrap vectorisé
        self.det_img = np.concatenate(
            [np.full(len(r.pred_scores), i) for i, r in enumerate(self.results)] or [[]]
        ).astype(int)
        self.det_cls = np.concatenate([r.pred_classes for r in self.results] or [[]]).astype(int)
        self.det_score = np.concatenate([r.pred_scores for r in self.results] or [[]])
        self.det_tp = (
            np.concatenate([r.tp for r in self.results])
            if self.det_img.size else np.zeros((0, n_iou), bool)
        )
        order = np.argsort(-self.det_score, kind="stable")
        self.det_img, self.det_cls = self.det_img[order], self.det_cls[order]
        self.det_score, self.det_tp = self.det_score[order], self.det_tp[order]
        self.gt_counts = np.zeros((len(self.results), n_classes))
        for i, r in enumerate(self.results):
            np.add.at(self.gt_counts[i], r.gt_classes.astype(int), 1)

    def compute(self, weights: np.ndarray | None = None, conf: float = 0.25,
                classes: list[int] | None = None) -> dict[str, float | np.ndarray]:
        """weights : multiplicité de chaque image (bootstrap) ; par défaut 1."""
        w_img = np.ones(len(self.results)) if weights is None else weights
        w = w_img[self.det_img]
        n_gt = (self.gt_counts * w_img[:, None]).sum(0)
        ap = np.full((self.n_classes, len(IOU_THRESHOLDS)), np.nan)
        recall_at_conf = np.full(self.n_classes, np.nan)
        for c in range(self.n_classes):
            if n_gt[c] == 0:
                continue
            m = self.det_cls == c
            wc, tpc = w[m], self.det_tp[m]
            for t in range(len(IOU_THRESHOLDS)):
                ctp = np.cumsum(wc * tpc[:, t])
                cfp = np.cumsum(wc * ~tpc[:, t])
                rec = ctp / n_gt[c]
                prec = ctp / np.maximum(ctp + cfp, 1e-9)
                ap[c, t] = _average_precision(rec, prec) if len(rec) else 0.0
            keep = self.det_score[m] >= conf
            recall_at_conf[c] = float((wc[keep] * tpc[keep, 0]).sum() / n_gt[c])
        sel = list(range(self.n_classes)) if classes is None else classes
        return {
            "mAP50": float(np.nanmean(ap[sel, 0])),
            "mAP50_95": float(np.nanmean(ap[sel].mean(axis=1))),
            "recall": float(np.nanmean(recall_at_conf[sel])),
            "ap50_per_class": ap[:, 0],
            "recall_per_class": recall_at_conf,
        }

    def best_f1_conf(self, classes: list[int] | None = None) -> float:
        """Seuil de confiance maximisant le F1 (IoU 0.5) — à choisir sur la **validation**."""
        if classes is None:
            sel = np.ones_like(self.det_cls, bool)
        else:
            sel = np.isin(self.det_cls, classes)
        n_gt = self.gt_counts[:, classes].sum() if classes is not None else self.gt_counts.sum()
        scores, tp = self.det_score[sel], self.det_tp[sel, 0]
        if n_gt == 0 or scores.size == 0:
            return 0.25
        ctp = np.cumsum(tp)
        prec = ctp / np.arange(1, len(tp) + 1)
        rec = ctp / n_gt
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        return float(scores[int(np.argmax(f1))])

    def bootstrap(self, n_boot: int = 1000, seed: int = 0, conf: float = 0.25,
                  classes: list[int] | None = None) -> dict[str, tuple[float, float, float]]:
        rng = np.random.default_rng(seed)
        n = len(self.results)
        point = self.compute(conf=conf, classes=classes)
        samples: dict[str, list[float]] = {"mAP50": [], "mAP50_95": [], "recall": []}
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            r = self.compute(w, conf=conf, classes=classes)
            for k in samples:
                samples[k].append(r[k])
        return {
            k: (float(point[k]), *map(float, np.nanpercentile(v, [2.5, 97.5])))
            for k, v in samples.items()
        }
