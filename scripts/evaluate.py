"""Evaluate the full system on the TEST split (or any split) and write a metrics report.

1. Activity, window level: the trained classifier (and the rule-based baseline B0) on deterministic
   test windows from cached features -> per-class P/R/F1, macro F1, confusion matrix (full 5-class
   view and target view wide/leg_bye/boundary/other_event).
2. Activity, clip level: full pipeline on each test video -> clip prediction vs. the clip's GT
   outcome; and frame level: per-frame predicted label vs. GT label.
3. Detection & roles: pipeline output vs. GT boxes -> mAP@0.5, mAP@0.5:0.95 per role and mean,
   class-agnostic person AP, per-role P/R/F1 at IoU 0.5, role confusion matrix.
4. Tracking: MOTA, MOTP, IDF1, ID switches, fragmentations vs. GT track IDs; GT-free stability stats.

Outputs: outputs/eval/metrics.json, outputs/eval/metrics.md, confusion-matrix PNGs and per-video
prediction JSONs in outputs/eval/predictions/.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from src.activity_classification.dataset import deterministic_windows, load_features, slice_window
from src.activity_classification.model import ActivityModel
from src.activity_classification.rules import rule_based_probs
from src.evaluation.activity_metrics import full_and_target_reports, plot_confusion
from src.evaluation.detection_metrics import evaluate_detection, role_confusion
from src.evaluation.tracking_metrics import clear_mot, track_stability
from src.pipeline import CricketPipeline
from src.utils.annotations import load_annotation_dir, load_splits
from src.utils.config import REPO_ROOT, load_yaml, resolve, setup_logging
from src.utils.labels import ACTIVITY_CLASSES, ROLE_CLASSES


def window_level(split_ids, feat_dir: Path, model: ActivityModel | None, min_overlap: float) -> dict:
    out = {}
    y, p_model, p_rule = [], [], []
    seq_len = model.seq_len if model else 32
    for vid in split_ids:
        f = feat_dir / f"{vid}.npz"
        if not f.exists():
            continue
        v = load_features(f)
        for st, lab in deterministic_windows(v, seq_len, min_overlap):
            y.append(lab)
            cues_raw = slice_window(v.cues, st, seq_len)
            # B0 decision: the event class with the highest peak evidence in the window, if > 0.5
            rp = rule_based_probs(cues_raw)
            ev = rp.copy()
            ev[:, ACTIVITY_CLASSES.index("no_event")] = 0
            k = int(np.argmax(ev.max(axis=0)))
            p_rule.append(ACTIVITY_CLASSES[k] if ev[:, k].max() > 0.5 else "no_event")
            if model:
                vis, cue, aud = model.normalize(slice_window(v.visual, st, seq_len), cues_raw, slice_window(v.audio, st, seq_len))
                if not v.audio_present:
                    aud = np.zeros_like(aud)
                pr = model.predict_windows(vis[None], cue[None], aud[None], v.audio_present)[0]
                p_model.append(ACTIVITY_CLASSES[int(np.argmax(pr))])
    if not y:
        return {"note": "no cached features for this split; run scripts/extract_activity_features.py"}
    if model:
        out["model"] = full_and_target_reports(y, p_model)
    out["rule_baseline_B0"] = full_and_target_reports(y, p_rule)
    return out


def to_gt_dicts(a):
    det = {f: [(bb, role) for _, role, bb, _ in a.frame_boxes.get(f, [])] for f in a.annotated_frames}
    trk = {f: [(tid, bb) for tid, _, bb, _ in a.frame_boxes.get(f, [])] for f in a.annotated_frames}
    return det, trk


def pred_dicts(result):
    det, trk = defaultdict(list), defaultdict(list)
    for r in result["frames"]:
        for d in r["detections"]:
            det[r["frame_index"]].append((d["bbox"], d["role_key"], d["confidence"]))
            trk[r["frame_index"]].append((d["track_id"], d["bbox"]))
    return det, trk


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def report_md(m: dict) -> str:
    L = [f"# Evaluation report ({m['split']} split)\n", f"- videos: {m['num_videos']}", f"- weights: `{m['weights_dir']}`",
         f"- detector: `{m['models']['detector']}`", f"- roles: {m['models']['roles']}", f"- activity: {m['models']['activity']}\n"]

    def act_table(title, rep):
        L.append(f"### {title}\n")
        L.append("| class | precision | recall | F1 | support |\n|---|---|---|---|---|")
        for c, v in rep["per_class"].items():
            L.append(f"| {c} | {fmt(v['precision'])} | {fmt(v['recall'])} | {fmt(v['f1'])} | {v['support']} |")
        L.append(f"\nmacro F1 = **{fmt(rep['macro_f1'])}**, accuracy = {fmt(rep['accuracy'])}, n = {rep['num_samples']}\n")

    L.append("## 1. Activity classification\n")
    if "clip_level" not in m["activity"]:
        L.append("Not evaluated: this dataset has no delivery-outcome labels (perception-only evaluation).\n")
    wl = m["activity"].get("window_level", {})
    if "model" in wl:
        act_table("Window level, trained model, 5-class view", wl["model"]["full"])
        act_table("Window level, trained model, target view", wl["model"]["target"])
    if "rule_baseline_B0" in wl:
        act_table("Window level, rule-based baseline B0, target view", wl["rule_baseline_B0"]["target"])
    if "clip_level" in m["activity"]:
        act_table("Clip level (full pipeline), 5-class view", m["activity"]["clip_level"]["full"])
        act_table("Clip level (full pipeline), target view", m["activity"]["clip_level"]["target"])
        act_table("Frame level (full pipeline), 5-class view", m["activity"]["frame_level"]["full"])

    d = m["detection"]
    L.append("## 2. Detection and role classification\n")
    if not d.get("num_gt"):
        L.append("No ground-truth person boxes in this split (clip-label-only data): detection, role and tracking "
                 "metrics are not computed.\n")
        s = m["tracking"]["stability"]
        L.append("GT-free tracking stability (mean over videos): " + ", ".join(f"{k} = {fmt(v, 2)}" for k, v in s.items()))
        return "\n".join(L) + "\n"
    L.append(f"mAP@0.5 = **{fmt(d['mAP50'])}**, mAP@0.5:0.95 = **{fmt(d['mAP50_95'])}** (mean over roles); "
             f"class-agnostic person AP@0.5 = {fmt(d['person_AP50'])}, AP@0.5:0.95 = {fmt(d['person_AP50_95'])}\n")
    L.append("| role | AP@0.5 | AP@0.5:0.95 | precision | recall | F1 | GT boxes |\n|---|---|---|---|---|---|---|")
    for c in ROLE_CLASSES:
        v = d["per_class"][c]
        L.append(f"| {c} | {fmt(v['AP50'])} | {fmt(v['AP50_95'])} | {fmt(v['precision'])} | {fmt(v['recall'])} | {fmt(v['f1'])} | {v['num_gt']} |")
    t = m["tracking"]["clear_mot"]
    L.append("\n## 3. Tracking\n")
    L.append("| MOTA | MOTP (IoU) | IDF1 | ID switches | fragmentations | FP | FN | GT ids | predicted ids |\n|---|---|---|---|---|---|---|---|---|")
    L.append(f"| {fmt(t['MOTA'])} | {fmt(t['MOTP_iou'])} | {fmt(t['IDF1'])} | {t['ID_switches']} | {t['fragmentations']} | "
             f"{t['false_positives']} | {t['false_negatives']} | {t['num_gt_ids']} | {t['num_pred_ids']} |")
    s = m["tracking"]["stability"]
    L.append(f"\nGT-free stability (mean over videos): " + ", ".join(f"{k} = {fmt(v, 2)}" for k, v in s.items()))
    return "\n".join(L) + "\n"


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--features-dir", default="data/cache/activity_features")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--device", default=None)
    ap.add_argument("--min-event-overlap", type=float, default=0.5)
    ap.add_argument("--merge-roles", nargs="*", default=[],
                    help="e.g. non_striker=other: map roles in predictions AND ground truth before scoring "
                         "(for datasets that do not distinguish them)")
    ap.add_argument("--perception-only", action="store_true",
                    help="data without outcome labels: report detection, role and tracking metrics only")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    anns = load_annotation_dir(REPO_ROOT / args.annotations)
    ids = load_splits(REPO_ROOT / args.splits)[args.split]
    out = REPO_ROOT / args.out
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    pipe = CricketPipeline(cfg, args.weights_dir, args.device)

    metrics = {"split": args.split, "num_videos": len(ids), "weights_dir": str(pipe.weights_dir)}
    metrics["activity"] = {} if args.perception_only else {
        "window_level": window_level(ids, resolve(args.features_dir), pipe.activity_model, args.min_event_overlap)}

    clip_true, clip_pred, frame_true, frame_pred = [], [], [], []
    det_pairs, mot_acc, stab = [], [], []
    for vid in ids:
        a = anns[vid]
        res = pipe.run(a.video_path, None, out / "predictions" / f"{vid}.json", None, None, show_progress=False)
        metrics["models"] = res["models"]
        clip_true.append(a.clip_label)
        clip_pred.append(res["clip_prediction"][0])
        gl = a.frame_labels()
        for r in ([] if args.perception_only else res["frames"]):
            if r["frame_index"] < len(gl):
                frame_true.append(ACTIVITY_CLASSES[gl[r["frame_index"]]])
                frame_pred.append(r["event"]["label_key"])
        gdet, gtrk = to_gt_dicts(a)
        pdet, ptrk = pred_dicts(res)
        if args.merge_roles:
            mp = dict(kv.split("=", 1) for kv in args.merge_roles)
            gdet = {f: [(b, mp.get(r, r)) for b, r in v] for f, v in gdet.items()}
            pdet = {f: [(b, mp.get(r, r), c) for b, r, c in v] for f, v in pdet.items()}
        has_boxes = any(gdet.values())
        if has_boxes:  # clip-label-only datasets (e.g. Kaggle deliveries) have no person boxes
            det_pairs.append((gdet, pdet))
            mot_acc.append(clear_mot(gtrk, ptrk))
        stab.append(track_stability([{"frame_index": r["frame_index"],
                                      "detections": [{"track_id": d["track_id"], "role": d["role_key"]} for d in r["detections"]]}
                                     for r in res["frames"]]))
        trk_info = f"MOTA={mot_acc[-1]['MOTA']:.3f} IDsw={mot_acc[-1]['ID_switches']}" if has_boxes else "no GT boxes"
        print(f"{vid}: GT={a.clip_label:9s} pred={res['clip_prediction'][0]:9s} ({res['clip_prediction'][1]:.2f})  {trk_info}")

    if not args.perception_only:
        metrics["activity"]["clip_level"] = full_and_target_reports(clip_true, clip_pred)
        metrics["activity"]["clip_level"]["per_video"] = dict(zip(ids, zip(clip_true, clip_pred)))
        metrics["activity"]["frame_level"] = full_and_target_reports(frame_true, frame_pred)
    metrics["detection"] = evaluate_detection(det_pairs)
    metrics["detection"]["role_confusion"] = role_confusion(det_pairs).tolist()

    tot = defaultdict(float)
    for m in mot_acc:
        for k in ("num_gt_boxes", "ID_switches", "fragmentations", "false_positives", "false_negatives", "num_gt_ids", "num_pred_ids"):
            tot[k] += m[k]
    n_gt = max(tot["num_gt_boxes"], 1)
    metrics["tracking"] = {
        "clear_mot": {} if not mot_acc else {
            "MOTA": 1 - (tot["false_negatives"] + tot["false_positives"] + tot["ID_switches"]) / n_gt,
            "MOTP_iou": float(np.nanmean([m["MOTP_iou"] for m in mot_acc])),
            "IDF1": float(np.average([m["IDF1"] for m in mot_acc], weights=[m["num_gt_boxes"] + 1e-9 for m in mot_acc])),
            **{k: int(v) for k, v in tot.items() if k != "num_gt_boxes"},
        },
        "per_video": dict(zip(ids, mot_acc)),
        "stability": {k: float(np.mean([s[k] for s in stab if k in s])) for k in stab[0]} if stab else {},
    }

    with open(out / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(out / "metrics.md", "w", encoding="utf-8") as fh:
        fh.write(report_md(metrics))
    wl = metrics["activity"].get("window_level", {})
    if "model" in wl:
        plot_confusion(wl["model"]["full"]["confusion_matrix"], ACTIVITY_CLASSES, out / "cm_activity_windows.png", "Activity (window level)")
    if "clip_level" in metrics["activity"]:
        plot_confusion(metrics["activity"]["clip_level"]["full"]["confusion_matrix"], ACTIVITY_CLASSES, out / "cm_activity_clips.png", "Activity (clip level)")
    plot_confusion(metrics["detection"]["role_confusion"], ROLE_CLASSES, out / "cm_roles.png", "Roles (IoU>=0.5 matched boxes)")
    print((out / "metrics.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
