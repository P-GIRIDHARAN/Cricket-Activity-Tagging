"""Inference CLI.

Example:
    python -m src.inference --input data/raw/clip.mp4 \
        --output-video outputs/videos/clip_annotated.mp4 \
        --output-json outputs/annotations/clip.json \
        --output-csv outputs/annotations/clip.csv \
        --weights-dir weights
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import CricketPipeline  # noqa: E402
from src.utils.config import load_yaml, setup_logging  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Cricket activity tagging: detection, tracking, roles and delivery outcome.")
    ap.add_argument("--input", required=True, help="input MP4 (or a directory of MP4s)")
    ap.add_argument("--output-video", help="annotated MP4 path (directory if --input is a directory)")
    ap.add_argument("--output-json", help="per-frame JSON path (directory if --input is a directory)")
    ap.add_argument("--output-csv", help="per-frame CSV path (directory if --input is a directory)")
    ap.add_argument("--summary-dir", default="outputs/summaries", help="where activity/detection summaries are written")
    ap.add_argument("--weights-dir", default=None, help="weights directory (default: config weights_dir)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default=None, help="cpu | cuda | cuda:0 | mps (default: auto)")
    ap.add_argument("--no-progress", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    setup_logging()
    args = parse_args(argv)
    cfg = load_yaml(args.config)
    pipe = CricketPipeline(cfg, args.weights_dir, args.device)
    inp = Path(args.input)
    if inp.is_dir():
        videos = sorted(inp.glob("*.mp4"))
        for v in videos:
            def out(d, suffix):
                return str(Path(d) / f"{v.stem}{suffix}") if d else None
            pipe.run(v, out(args.output_video, "_annotated.mp4"), out(args.output_json, ".json"),
                     out(args.output_csv, ".csv"), args.summary_dir, not args.no_progress)
    else:
        pipe.run(inp, args.output_video, args.output_json, args.output_csv, args.summary_dir, not args.no_progress)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
