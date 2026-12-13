"""COCO-style detection metrics per role class, computed on the pipeline's final (tracked, role-
labelled) output against ground-truth boxes.

* AP uses 101-point interpolation (COCO); mAP@0.5 and mAP@0.5:0.95 average over role classes that
  have ground truth.
* Predictions are ranked by `confidence` = det_confidence x role_confidence.
* Per-role precision/recall/F1 at IoU 0.5 count all emitted boxes (the operating point of the
  deployed system).
* A class-agnostic "person" AP is also reported to separate localisation errors from role errors.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..utils.boxes import iou_matrix
from ..utils.labels import ROLE_CLASSES

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def _match(preds, gts, iou_thr):
    """Greedy (score-ordered) matching within one frame. Returns TP flags aligned with preds."""
    tp = np.zeros(len(preds), bool)
    if len(preds) == 0 or len(gts) == 0:
        return tp
    order = np.argsort([-p[1] for p in preds])
    ious = iou_matrix(np.array([preds[i][0] for i in order]), np.array(gts))
    used = np.zeros(len(gts), bool)
    for k, i in enumerate(order):
        row = np.where(used, -1, ious[k])
        j = int(np.argmax(row))
        if row[j] >= iou_thr:
            used[j] = True
            tp[i] = True
    return tp


def average_precision(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    tp = tps[order].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rs, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def evaluate_detection(pairs: list[tuple[dict[int, list], dict[int, list]]]) -> dict:
    """pairs: list over videos of (gt, pred); each maps frame -> list of (bbox, role[, score]).

    GT entries are (bbox, role); predictions are (bbox, role, score). Only frames present in the GT
    dict (annotated frames) are evaluated.
    """
    per_class: dict[str, dict[float, dict]] = {c: {t: {"scores": [], "tp": []} for t in IOU_THRESHOLDS} for c in ROLE_CLASSES + ["person"]}
    n_gt: dict[str, int] = defaultdict(int)
    op = {c: {"tp": 0, "fp": 0, "fn": 0} for c in ROLE_CLASSES}

    for gt, pred in pairs:
        for f, gboxes in gt.items():
            pboxes = pred.get(f, [])
            for cls in ROLE_CLASSES + ["person"]:
                g = [b for b, r in gboxes if cls == "person" or r == cls]
                p = [(b, s) for b, r, s in pboxes if cls == "person" or r == cls]
                n_gt[cls] += len(g)
                for t in IOU_THRESHOLDS:
                    tp = _match(p, g, t)
                    per_class[cls][t]["scores"] += [s for _, s in p]
                    per_class[cls][t]["tp"] += tp.tolist()
                if cls != "person":
                    tp50 = _match(p, g, 0.5)
                    op[cls]["tp"] += int(tp50.sum())
                    op[cls]["fp"] += int(len(p) - tp50.sum())
                    op[cls]["fn"] += int(len(g) - tp50.sum())

    out = {"per_class": {}, "num_gt": dict(n_gt)}
    ap50s, aps = [], []
    for cls in ROLE_CLASSES + ["person"]:
        ap_t = {}
        for t in IOU_THRESHOLDS:
            d = per_class[cls][t]
            ap_t[float(t)] = average_precision(np.array(d["scores"]), np.array(d["tp"], bool), n_gt[cls])
        ap50 = ap_t[0.5]
        ap_avg = float(np.nanmean(list(ap_t.values()))) if n_gt[cls] else float("nan")
        entry = {"AP50": ap50, "AP50_95": ap_avg, "num_gt": n_gt[cls]}
        if cls != "person":
            tp, fp, fn = op[cls]["tp"], op[cls]["fp"], op[cls]["fn"]
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            entry.update({"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                          "tp": tp, "fp": fp, "fn": fn})
            if n_gt[cls]:
                ap50s.append(ap50)
                aps.append(ap_avg)
        out["per_class"][cls] = entry
    out["mAP50"] = float(np.mean(ap50s)) if ap50s else float("nan")
    out["mAP50_95"] = float(np.mean(aps)) if aps else float("nan")
    out["person_AP50"] = out["per_class"]["person"]["AP50"]
    out["person_AP50_95"] = out["per_class"]["person"]["AP50_95"]
    return out


def role_confusion(pairs, iou_thr: float = 0.5) -> np.ndarray:
    """Confusion matrix of role labels for IoU-matched (GT, pred) box pairs (rows = GT)."""
    from scipy.optimize import linear_sum_assignment

    C = len(ROLE_CLASSES)
    cm = np.zeros((C, C), np.int64)
    for gt, pred in pairs:
        for f, gboxes in gt.items():
            pboxes = pred.get(f, [])
            if not gboxes or not pboxes:
                continue
            ious = iou_matrix(np.array([b for b, _ in gboxes]), np.array([b for b, _, _ in pboxes]))
            r, c = linear_sum_assignment(-ious)
            for i, j in zip(r, c):
                if ious[i, j] >= iou_thr:
                    cm[ROLE_CLASSES.index(gboxes[i][1]), ROLE_CLASSES.index(pboxes[j][1])] += 1
    return cm
