"""Run the perception stack (trained detector + tracker + role classifier) over every annotated
video and cache the activity-model inputs: frame embeddings and perception cues.

Using the *predicted* perception outputs (not ground-truth boxes) for the cues means the activity
model is trained on the same noisy inputs it receives at inference time.

Output: data/cache/activity_features/<video_id>.npz with
    visual (S,576), step_cues (S,13), frame_cues (N,13), stride, num_frames, fps,
    event_labels / event_starts / event_ends (frames)
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import numpy as np

from src.activity_classification.audio import audio_step_features
from src.activity_classification.features import aggregate_cues
from src.pipeline import CricketPipeline
from src.utils.annotations import load_annotation_dir, load_splits
from src.utils.config import REPO_ROOT, load_yaml, setup_logging


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--out", default="data/cache/activity_features")
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--audio-only", action="store_true",
                    help="only (re)compute the audio stream of existing feature files (no perception run)")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    anns = load_annotation_dir(REPO_ROOT / args.annotations)
    splits = load_splits(REPO_ROOT / args.splits)
    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    vids = [v for s in ("train", "val", "test") for v in splits[s]]
    if args.audio_only:
        for vid in vids:
            dst = out / f"{vid}.npz"
            if not dst.exists():
                print(f"skip {vid}: no feature file")
                continue
            d = dict(np.load(dst, allow_pickle=False))
            audio, present = audio_step_features(anns[vid].video_path, float(d["fps"]), int(d["num_frames"]), int(d["stride"]))
            d["audio"], d["audio_present"] = audio, present
            np.savez_compressed(dst, **d)
            print(f"{vid}: audio {'present' if present else 'absent'}")
        return
    pipe = CricketPipeline(cfg, args.weights_dir, args.device, load_activity=False, need_visual=True)
    for i, vid in enumerate(vids):
        dst = out / f"{vid}.npz"
        if dst.exists() and not args.force:
            continue
        a = anns[vid]
        p = pipe.perceive(a.video_path, show_progress=False)
        step_cues = aggregate_cues(p.cues, p.stride)
        np.savez_compressed(
            dst,
            video_id=vid,
            visual=p.visual.astype(np.float16),
            step_cues=step_cues,
            frame_cues=p.cues,
            stride=p.stride,
            num_frames=len(p.frames),
            fps=p.meta["fps"],
            audio=p.audio,
            audio_present=p.audio_present,
            event_labels=np.array([e.label for e in a.events], dtype="U16"),
            event_starts=np.array([e.start_frame for e in a.events], dtype=np.int64),
            event_ends=np.array([e.end_frame for e in a.events], dtype=np.int64),
        )
        print(f"[{i + 1}/{len(vids)}] {vid}: {len(p.frames)} frames, {len(p.visual)} steps")


if __name__ == "__main__":
    main()
