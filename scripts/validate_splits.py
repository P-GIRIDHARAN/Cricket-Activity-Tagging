"""Validate a split file for leakage and coverage. Exits non-zero on any hard failure.

Checks:
  1. every annotated video is in exactly one split; no unknown ids
  2. no match_id appears in more than one split
  3. no identical video file (sha1 of the first 8 MB) in more than one split
  4. near-duplicate frames across splits (64-bit dHash on sampled frames, Hamming distance <= 4);
     catches the same broadcast footage re-uploaded under another id
  5. class coverage per split (warning only)
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter, defaultdict

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from src.utils.annotations import load_annotation_dir, load_splits
from src.utils.config import REPO_ROOT
from src.utils.labels import ACTIVITY_CLASSES
from src.utils.video import iter_frames


def dhash(frame: np.ndarray) -> int:
    g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def file_digest(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        h.update(fh.read(8 << 20))
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--frame-step", type=int, default=25, help="sample every N-th frame for dHash")
    ap.add_argument("--hamming", type=int, default=4)
    ap.add_argument("--skip-frames", action="store_true", help="skip the (slow) near-duplicate frame check")
    args = ap.parse_args()

    anns = load_annotation_dir(REPO_ROOT / args.annotations)
    splits = load_splits(REPO_ROOT / args.splits)
    errors, warnings = [], []

    seen = Counter(v for s in splits.values() for v in s)
    for v, n in seen.items():
        if n > 1:
            errors.append(f"video {v} appears in {n} splits")
        if v not in anns:
            errors.append(f"video {v} in splits but has no annotation")
    for v in anns:
        if v not in seen:
            warnings.append(f"annotated video {v} is not in any split")

    match_split = defaultdict(set)
    for s, vids in splits.items():
        for v in vids:
            if v in anns:
                match_split[anns[v].match_id].add(s)
    for m, ss in match_split.items():
        if len(ss) > 1:
            errors.append(f"match {m} leaks across splits {sorted(ss)}")

    digests = defaultdict(set)
    for s, vids in splits.items():
        for v in vids:
            if v in anns:
                digests[file_digest(anns[v].video_path)].add(s)
    for d, ss in digests.items():
        if len(ss) > 1:
            errors.append(f"identical video file in splits {sorted(ss)}")

    if not args.skip_frames:
        hashes = {s: [] for s in splits}
        for s, vids in splits.items():
            for v in vids:
                if v in anns:
                    hashes[s] += [(dhash(f), v, i) for i, f in iter_frames(anns[v].video_path, stride=args.frame_step)]
        names = list(splits)
        n_dup = 0
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                A = np.array([h for h, _, _ in hashes[names[a]]], dtype=np.uint64)
                for hb, vb, fb in hashes[names[b]]:
                    if len(A) == 0:
                        break
                    x = np.bitwise_xor(A, np.uint64(hb))
                    dist = np.array([bin(int(v)).count("1") for v in x])
                    j = int(np.argmin(dist))
                    if dist[j] <= args.hamming:
                        n_dup += 1
                        if n_dup <= 10:
                            ha = hashes[names[a]][j]
                            warnings.append(f"near-duplicate frames: {names[a]}:{ha[1]}#{ha[2]} ~ {names[b]}:{vb}#{fb} (d={dist[j]})")
        if n_dup:
            msg = f"{n_dup} near-duplicate frame pairs across splits"
            (errors if n_dup > 0.05 * sum(len(h) for h in hashes.values()) else warnings).append(msg)

    for s, vids in splits.items():
        c = Counter(anns[v].clip_label for v in vids if v in anns)
        missing = [k for k in ACTIVITY_CLASSES if c[k] == 0]
        print(f"{s:5s}: {len(vids)} clips, {len({anns[v].match_id for v in vids if v in anns})} matches, {dict(c)}")
        if missing:
            warnings.append(f"split {s} has no clips of {missing}")

    for w in warnings:
        print("WARNING:", w)
    for e in errors:
        print("ERROR:", e)
    print("split validation", "FAILED" if errors else "PASSED")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
