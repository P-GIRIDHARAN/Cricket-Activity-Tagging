"""Import the Kaggle "Cricket Videos of Legal, Wide, LBW and No Balls" dataset (shujaanazhar) into
this repository's annotation format.

    kaggle datasets download -d shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls \
        -p data/raw/kaggle_deliveries --unzip
    python scripts/import_kaggle_deliveries.py
    python scripts/make_splits.py --annotations data/kaggle/annotations --out data/kaggle/splits.json \
        --exclude-eval-pattern _mirr

What the importer does
  * Labels: "Wide Balls" -> wide.  "Legal Balls", "LBW", "No Balls" -> normal (helper class "normal
    delivery": a delivery that is neither wide, leg bye nor boundary). The source label is kept
    in `source_label`.
  * Temporal labels: clips are 1-3.6 s cut around a single delivery, so the event spans the whole
    clip (weak, clip-level supervision).
  * Person boxes: none in the dataset -> `annotated_frames: []` (detection/tracking metrics are not
    computed on these clips).
  * Leakage control: the dataset's own train/test folders are NOT used. Many clips have a mirrored
    copy (`*_mirr.mp4`), sometimes in the other folder, and clips come from a few broadcasts. Clips
    are grouped into pseudo-matches (connected components) when they share an original, have the
    same resolution and similar mirror-invariant HSV histograms, or share any near-identical frame
    (mirror-invariant 64-bit dHash, Hamming <= 5, at any resolution: the same broadcast appears at
    both 480p and 1080p). The grouped splitter keeps each group in one
    split. Mirrored copies are kept for training only.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from src.utils.config import REPO_ROOT
from src.utils.video import probe

LABEL_MAP = {"wide balls": "wide", "legal balls": "normal", "lbw": "normal", "no balls": "normal"}


def mid_hist(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hs = []
    for j in (n // 4, n // 2, 3 * n // 4):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, j))
        ok, fr = cap.read()
        if not ok:
            continue
        hsv = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
        hs.append(cv2.normalize(h, h).flatten())
    cap.release()
    return np.mean(hs, axis=0).astype(np.float32)


def frame_hashes(path: Path, step: int = 10) -> np.ndarray:
    """64-bit dHash of every `step`-th frame and of its mirror image (mirror-invariant matching)."""
    out = []
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if ok:
                g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
                for img in (g, g[:, ::-1]):
                    bits = (img[:, 1:] > img[:, :-1]).flatten()
                    out.append(int(sum(1 << k for k, b in enumerate(bits) if b)))
        i += 1
    cap.release()
    return np.array(out, dtype=np.uint64)


def min_hamming(a: np.ndarray, b: np.ndarray) -> int:
    x = np.bitwise_xor(a[:, None], b[None, :])
    return int(min(bin(int(v)).count("1") for v in x.ravel())) if x.size else 64


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/kaggle_deliveries/Dataset")
    ap.add_argument("--out", default="data/kaggle/annotations")
    ap.add_argument("--group-threshold", type=float, default=0.3, help="Bhattacharyya distance to link two clips")
    ap.add_argument("--hash-threshold", type=int, default=5, help="max dHash Hamming distance of any frame pair to link two clips")
    args = ap.parse_args()

    root = REPO_ROOT / args.root
    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    clips = sorted(p for p in root.glob("*/*/*.mp4"))
    if not clips:
        raise SystemExit(f"no clips under {root}; download the dataset first (see --help)")

    recs = []
    for p in clips:
        cls = p.parent.name.strip().lower()
        if cls not in LABEL_MAP:
            print(f"skip unknown class folder {p.parent.name}")
            continue
        stem = p.stem.strip()
        base = re.sub(r"\s*_mirr$", "", stem).strip()
        meta = probe(p)
        vid = "kg_" + re.sub(r"[^a-z0-9]+", "", cls) + "_" + re.sub(r"[^A-Za-z0-9]+", "_", f"{p.parent.parent.name}_{stem}").strip("_")
        recs.append({"path": p, "cls": cls, "base": f"{cls}/{base}", "mirror": stem.endswith("_mirr"), "meta": meta,
                     "vid": vid, "hist": mid_hist(p), "hashes": frame_hashes(p), "fmt": (meta.width, meta.height, round(meta.fps))})

    # union-find over (same original clip) OR (same format AND similar colour statistics)
    parent = list(range(len(recs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    by_base: dict[str, int] = {}
    for i, r in enumerate(recs):
        if r["base"] in by_base:
            union(i, by_base[r["base"]])
        by_base.setdefault(r["base"], i)
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            same_fmt = recs[i]["fmt"][:2] == recs[j]["fmt"][:2]
            if same_fmt and cv2.compareHist(recs[i]["hist"], recs[j]["hist"], cv2.HISTCMP_BHATTACHARYYA) < args.group_threshold:
                union(i, j)
            elif min_hamming(recs[i]["hashes"], recs[j]["hashes"]) <= args.hash_threshold:  # resolution-independent
                union(i, j)
    roots = sorted({find(i) for i in range(len(recs))})
    gid = {r: k for k, r in enumerate(roots)}

    for i, r in enumerate(recs):
        m = r["meta"]
        label = LABEL_MAP[r["cls"]]
        ann = {
            "video_id": r["vid"],
            "match_id": f"kg_group{gid[find(i)]:02d}",
            "video_path": str(r["path"].relative_to(REPO_ROOT)).replace("\\", "/"),
            "fps": m.fps, "width": m.width, "height": m.height, "num_frames": m.num_frames,
            "source": {"url": "https://www.kaggle.com/datasets/shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls",
                       "license": "CC0-1.0 (as declared on Kaggle; underlying broadcast footage rights not verified)",
                       "attribution": "Shujaan Azhar, Kaggle"},
            "source_label": r["path"].parent.name,
            "mirrored_copy": r["mirror"],
            "annotated_frames": [],
            "events": [{"label": label, "start_frame": 0, "end_frame": max(0, m.num_frames - 1)}],
            "tracks": [],
        }
        with open(out / f"{r['vid']}.json", "w", encoding="utf-8") as fh:
            json.dump(ann, fh, indent=1)

    sizes = np.bincount([gid[find(i)] for i in range(len(recs))])
    print(f"imported {len(recs)} clips into {out}; {len(roots)} pseudo-match groups (sizes: {sorted(sizes.tolist(), reverse=True)})")


if __name__ == "__main__":
    main()
