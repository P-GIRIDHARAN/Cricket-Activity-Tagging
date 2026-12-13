"""Image-level evaluation of detection + role classification on REAL role-labelled images
(e.g. data/roboflow/gt_test.json from scripts/import_roboflow_roles.py).

Each image is processed independently: detector -> pitch geometry -> role assignment (fusion +
per-frame capacity constraints; no temporal smoothing, since there is no video). Reports mAP@0.5,
mAP@0.5:0.95 per role, class-agnostic person AP, per-role P/R/F1 and the role confusion matrix.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from src.detection import PersonDetector
from src.evaluation.activity_metrics import plot_confusion
from src.evaluation.detection_metrics import evaluate_detection, role_confusion
from src.role_classification import PitchEstimator, RoleAssigner, RoleClassifier
from src.utils.config import REPO_ROOT, load_yaml, resolve, select_device, setup_logging
from src.utils.labels import ROLE_CLASSES


def fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", default="data/roboflow/gt_test.json")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--out", default="outputs/eval_real/images")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    wdir = resolve(args.weights_dir or cfg.get("weights_dir", "weights"))
    device = select_device(args.device or cfg["detector"].get("device", "auto"))
    cfg["detector"]["device"] = device
    gt = json.load(open(resolve(args.gt)))
    det = PersonDetector(cfg["detector"], wdir)
    clf = RoleClassifier.load(resolve(cfg["roles"]["weights"], wdir), device)
    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    variants = {"full (RoleNet + geometry + constraints)": clf}
    if clf is not None:
        variants["geometry prior + constraints only (ablation)"] = None
    results = {}
    for name, classifier in variants.items():
        pairs = []
        for k, item in enumerate(gt["images"]):
            img = cv2.imread(str(resolve(item["image"])))
            h, w = img.shape[:2]
            dets = det.detect(img)
            geo = PitchEstimator(cfg["roles"].get("pitch", {}), gt.get("striker_end", "top")).update(img)
            assigner = RoleAssigner(cfg["roles"], classifier)
            boxes = dets[:, :4].astype(np.float64)
            roles = assigner.assign(img, list(range(len(boxes))), boxes, geo)
            pred = [(boxes[i].tolist(), roles[i].role, float(dets[i, 4]) * roles[i].confidence) for i in range(len(boxes))]
            g = [(b["bbox"], b["role"]) for b in item["boxes"]]
            pairs.append(({0: g}, {0: pred}))
        m = evaluate_detection(pairs)
        m["role_confusion"] = role_confusion(pairs).tolist()
        results[name] = m

    meta = {"gt": args.gt, "num_images": len(gt["images"]), "detector": det.weights + ("" if det.fine_tuned else " (COCO fallback)"),
            "role_classifier": "RoleNet" if clf else "none"}
    with open(out / "metrics.json", "w") as fh:
        json.dump({"meta": meta, "results": results}, fh, indent=2)
    L = [f"# Image-level detection and role evaluation\n", f"- ground truth: `{args.gt}` ({meta['num_images']} images)",
         f"- detector: `{meta['detector']}`\n"]
    for name, m in results.items():
        L.append(f"## {name}\n")
        L.append(f"mAP@0.5 = **{fmt(m['mAP50'])}**, mAP@0.5:0.95 = **{fmt(m['mAP50_95'])}** (mean over roles with GT); "
                 f"person AP@0.5 = {fmt(m['person_AP50'])}, AP@0.5:0.95 = {fmt(m['person_AP50_95'])}\n")
        L.append("| role | AP@0.5 | AP@0.5:0.95 | precision | recall | F1 | GT boxes |\n|---|---|---|---|---|---|---|")
        for c in ROLE_CLASSES:
            v = m["per_class"][c]
            L.append(f"| {c} | {fmt(v['AP50'])} | {fmt(v['AP50_95'])} | {fmt(v['precision'])} | {fmt(v['recall'])} | {fmt(v['f1'])} | {v['num_gt']} |")
        L.append("")
    (out / "metrics.md").write_text("\n".join(L), encoding="utf-8")
    first = next(iter(results.values()))
    plot_confusion(first["role_confusion"], ROLE_CLASSES, out / "cm_roles.png", "Roles on real images (IoU>=0.5)")
    print("\n".join(L))


if __name__ == "__main__":
    main()
