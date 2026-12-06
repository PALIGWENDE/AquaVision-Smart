import numpy as np
import pytest

from aquavision.detection.metrics import DetectionEvaluator, ImageResult, box_iou
from aquavision.detection.trashcan import (
    CocoImage,
    check_video_disjoint,
    split_by_video,
    trash_class_ids,
    video_id,
    yolo_label_lines,
)


def _img(gt, preds):
    gt_b = np.array([g[1:] for g in gt], float).reshape(-1, 4)
    gt_c = np.array([g[0] for g in gt], int)
    p_b = np.array([p[1:5] for p in preds], float).reshape(-1, 4)
    p_c = np.array([p[0] for p in preds], int)
    p_s = np.array([p[5] for p in preds], float)
    return ImageResult(gt_b, gt_c, p_b, p_c, p_s)


def test_box_iou():
    a = np.array([[0, 0, 10, 10]], float)
    assert box_iou(a, a)[0, 0] == pytest.approx(1.0)
    assert box_iou(a, np.array([[5, 0, 15, 10]], float))[0, 0] == pytest.approx(1 / 3)


def test_perfect_predictions_give_map_one():
    res = [_img([(0, 0, 0, 10, 10), (1, 20, 20, 40, 40)],
                [(0, 0, 0, 10, 10, 0.9), (1, 20, 20, 40, 40, 0.8)]) for _ in range(5)]
    m = DetectionEvaluator(res, n_classes=2).compute(conf=0.5)
    assert m["mAP50"] == pytest.approx(1.0, abs=1e-6)
    assert m["mAP50_95"] == pytest.approx(1.0, abs=1e-6)
    assert m["recall"] == pytest.approx(1.0)


def test_wrong_class_or_no_prediction_gives_zero():
    res = [_img([(0, 0, 0, 10, 10)], [(1, 0, 0, 10, 10, 0.9)]), _img([(0, 5, 5, 9, 9)], [])]
    m = DetectionEvaluator(res, n_classes=2).compute()
    assert m["mAP50"] == pytest.approx(0.0)
    assert m["recall"] == pytest.approx(0.0)


def test_recall_depends_on_confidence_threshold():
    res = [_img([(0, 0, 0, 10, 10)], [(0, 0, 0, 10, 10, 0.3)])]
    ev = DetectionEvaluator(res, n_classes=1)
    assert ev.compute(conf=0.2)["recall"] == 1.0
    assert ev.compute(conf=0.5)["recall"] == 0.0


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(0)
    res = []
    for _ in range(40):
        hit = rng.random() < 0.6
        box = (0, 0, 10, 10) if hit else (50, 50, 60, 60)
        res.append(_img([(0, 0, 0, 10, 10)], [(0, *box, rng.random())]))
    ci = DetectionEvaluator(res, n_classes=1).bootstrap(n_boot=200)
    point, lo, hi = ci["mAP50"]
    assert lo <= point <= hi and hi - lo > 0


def test_split_by_video_is_disjoint():
    images = [CocoImage(f"vid_{v:06d}_frame{f:07d}.jpg", 480, 270, [])
              for v in range(40) for f in range(5)]
    splits = split_by_video(images)
    check_video_disjoint(splits)
    assert sum(len(s) for s in splits.values()) == 200
    assert video_id("vid_000038_frame0000023.jpg") == "vid_000038"


def test_yolo_labels_are_normalised():
    img = CocoImage("x.jpg", 200, 100, [(3, 50, 25, 100, 50)])
    cls, cx, cy, w, h = map(float, yolo_label_lines(img)[0].split())
    assert (cls, cx, cy, w, h) == (3, 0.5, 0.5, 0.5, 0.5)


def test_trash_classes():
    assert trash_class_ids(["rov", "trash_bag", "plant", "trash_net"]) == [1, 3]
