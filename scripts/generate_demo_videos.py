"""Produce the demonstration videos: run the full pipeline on one clip per target scenario
(Wide, Leg Bye, Boundary) and concatenate them, each preceded by a title card, into one showcase MP4.

By default the clips are picked from the TEST split (never from training data): for each target
class, the first test clip whose ground-truth outcome is that class. Explicit clips can be given
with --clips label=path.

Outputs (per clip): outputs/videos/<id>_annotated.mp4, outputs/annotations/<id>.json/.csv,
outputs/summaries/<id>_*.json; plus outputs/videos/<name>.mp4 (showcase).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from src.pipeline import CricketPipeline
from src.utils.annotations import load_annotation_dir, load_splits
from src.utils.config import REPO_ROOT, load_yaml, setup_logging
from src.utils.labels import ACTIVITY_COLORS, ACTIVITY_DISPLAY, TARGET_ACTIVITIES
from src.utils.video import VideoWriter, iter_frames, probe


def title_card(w, h, text, sub, color, n):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (25, 25, 25)
    cv2.rectangle(img, (0, h // 2 - 4), (w, h // 2 + 4), color, -1)
    s = w / 900
    cv2.putText(img, text, (int(w * 0.06), int(h * 0.42)), cv2.FONT_HERSHEY_SIMPLEX, 1.6 * s, color, 3, cv2.LINE_AA)
    cv2.putText(img, sub, (int(w * 0.06), int(h * 0.62)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (220, 220, 220), 1, cv2.LINE_AA)
    return [img] * n


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--clips", nargs="*", default=None, help="explicit label=path pairs, e.g. wide=data/raw/x.mp4")
    ap.add_argument("--out-videos", default="outputs/videos")
    ap.add_argument("--out-annotations", default="outputs/annotations")
    ap.add_argument("--out-summaries", default="outputs/summaries")
    ap.add_argument("--name", default="demo_all_scenarios")
    ap.add_argument("--device", default=None)
    ap.add_argument("--labels", nargs="*", default=TARGET_ACTIVITIES, help="scenario classes to include (one clip each)")
    ap.add_argument("--per-label", type=int, default=1, help="clips per scenario")
    args = ap.parse_args()

    if args.clips:
        chosen = [(kv.split("=", 1)[0], Path(kv.split("=", 1)[1])) for kv in args.clips]
    else:
        anns = load_annotation_dir(REPO_ROOT / args.annotations)
        sp = load_splits(REPO_ROOT / args.splits)
        ids = [v for k in ("train", "val", "test") for v in sp.get(k, [])] if args.split == "all" else sp[args.split]
        chosen = []
        for lab in args.labels:
            vids = [v for v in ids if anns[v].clip_label == lab][: args.per_label]
            if not vids:
                print(f"no {lab} clip in the {args.split} split")
            chosen += [(lab, Path(anns[v].video_path)) for v in vids]
    if not chosen:
        raise SystemExit("nothing to render")

    cfg = load_yaml(args.config)
    pipe = CricketPipeline(cfg, args.weights_dir, args.device)
    out_v = REPO_ROOT / args.out_videos
    rendered = []
    for lab, path in chosen:
        stem = path.stem
        res = pipe.run(path, out_v / f"{stem}_annotated.mp4", REPO_ROOT / args.out_annotations / f"{stem}.json",
                       REPO_ROOT / args.out_annotations / f"{stem}.csv", REPO_ROOT / args.out_summaries)
        rendered.append((lab, out_v / f"{stem}_annotated.mp4", res["clip_prediction"]))

    W, H = probe(rendered[0][1]).width, probe(rendered[0][1]).height
    fps = probe(rendered[0][1]).fps
    writer = VideoWriter(out_v / f"{args.name}.mp4", fps, (W, H), cfg.get("visualization", {}).get("reencode_h264", True))
    for lab, vpath, (pl, pc) in rendered:
        sub = f"ground truth: {ACTIVITY_DISPLAY[lab]}   |   predicted: {ACTIVITY_DISPLAY[pl]} ({pc * 100:.0f}%)   |   {vpath.name}"
        for f in title_card(W, H, f"Scenario: {ACTIVITY_DISPLAY[lab]}", sub, ACTIVITY_COLORS[lab], int(fps * 1.5)):
            writer.write(f)
        for _, f in iter_frames(vpath):
            writer.write(cv2.resize(f, (W, H)) if f.shape[1] != W or f.shape[0] != H else f)
    writer.close()
    print(f"showcase written to {out_v / (args.name + '.mp4')}")
    for lab, vpath, (pl, pc) in rendered:
        print(f"  {ACTIVITY_DISPLAY[lab]:9s} -> predicted {ACTIVITY_DISPLAY[pl]} ({pc:.2f})  {vpath}")


if __name__ == "__main__":
    main()
