"""Fast clip-level activity evaluation from cached features (no detection / tracking re-run).

Reproduces exactly the pipeline's pass 2 (src/pipeline.py: CricketPipeline.classify_activity): sliding
windows -> ActivityNet -> overlap-add -> hysteresis decoding -> clip_prediction. Used for model
selection on the validation split and for the final test numbers of the activity model; the full
end-to-end numbers (which also re-run perception) come from scripts/evaluate.py.

    python scripts/eval_activity_clips.py --weights weights/activity/activity_net.pt \
        --features-dir data/combined/activity_features --splits data/combined/splits.json --split test
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import _bootstrap  # noqa: F401
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.activity_classification import ActivityModel, clip_prediction, decode, gather_windows, overlap_add, window_starts
from src.activity_classification.dataset import load_features
from src.utils.config import load_yaml, resolve


def clip_predict(m: ActivityModel, v, acfg) -> tuple[str, float]:
    S = min(len(v.cues), len(v.visual), len(v.audio))
    vis, cue, aud = m.normalize(v.visual[:S], v.cues[:S], v.audio[:S])
    if not v.audio_present:
        aud = np.zeros_like(aud)
    starts = window_starts(S, m.seq_len, int(acfg.get("window_step", 4)))
    wp = m.predict_windows(gather_windows(vis, starts, m.seq_len), gather_windows(cue, starts, m.seq_len),
                           gather_windows(aud, starts, m.seq_len), v.audio_present)
    _, _, seg = decode(overlap_add(wp, starts, m.seq_len, S), v.stride, int(v.num_frames), acfg)
    return clip_prediction(seg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--features-dir", default="data/combined/activity_features")
    ap.add_argument("--splits", default="data/combined/splits.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None, help="optional JSON report path")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    acfg = load_yaml(args.config)["activity"]
    m = ActivityModel.load(resolve(args.weights), "cpu")
    ids = json.load(open(resolve(args.splits)))[args.split]
    y, p, per = [], [], {}
    for vid in ids:
        v = load_features(resolve(args.features_dir) / f"{vid}.npz")
        lab, conf = clip_predict(m, v, acfg)
        gt = v.events[0][0]
        y.append(gt)
        p.append(lab)
        per[vid] = [gt, lab, round(float(conf), 3)]
        if not args.quiet:
            print(f"{'OK ' if gt == lab else 'ERR'} {vid[:70]:70s} gt={gt:9s} pred={lab:9s} {conf:.2f}")
    present = sorted(set(y))
    rep = {"split": args.split, "n": len(y), "gt_counts": dict(Counter(y)), "accuracy": accuracy_score(y, p),
           "macro_f1": f1_score(y, p, labels=present, average="macro", zero_division=0),
           "report": classification_report(y, p, labels=present, zero_division=0, output_dict=True), "per_video": per}
    groups = {"kaggle": [i for i, v in enumerate(ids) if v.startswith("kg_")], "commons": [i for i, v in enumerate(ids) if v.startswith("commons_")]}
    for g, idx in groups.items():
        if idx:
            yy, pp = [y[i] for i in idx], [p[i] for i in idx]
            rep[g] = {"n": len(idx), "accuracy": accuracy_score(yy, pp),
                      "macro_f1": f1_score(yy, pp, labels=sorted(set(yy)), average="macro", zero_division=0)}
    print(f"{args.split}: n={rep['n']} acc={rep['accuracy']:.3f} macro-F1={rep['macro_f1']:.3f} "
          + " ".join(f"{g}: acc={rep[g]['accuracy']:.3f} F1={rep[g]['macro_f1']:.3f} (n={rep[g]['n']})" for g in groups if g in rep))
    print(classification_report(y, p, labels=present, zero_division=0))
    if args.out:
        out = resolve(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(rep, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
