"""Combine the Kaggle broadcast deliveries and the Wikimedia Commons clips into one activity set.

* Kaggle keeps its own grouped (pseudo-match) train/val/test split (data/kaggle/splits.json).
* Commons clips are split by FIXTURE / SOURCE VIDEO (match_id), never by clip: the non-club sources
  use the fixed assignment below; the club fixtures (one match = one group) are ordered rarest class
  first (fixtures with a Wide, then with a Boundary, then the rest, ties by name) and dealt out
  round-robin over train/test/train/val/train, so Wide and Boundary clips land in every split and
  no fixture contributes to two splits.

Writes data/combined/splits.json, data/combined/annotations/ (copies) and
data/combined/activity_features/ (copies of the cached .npz features).
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

from src.utils.config import REPO_ROOT

COMMONS_SPLIT = {  # non-club match_id prefix -> split
    "commons_buderim_2016": "train",
    "commons_this_is_cricket": "train",
    "commons_this_is_batting": "val",
    "commons_adam_gilchrist": "test",
}
CYCLE = ["train", "test", "train", "val", "train"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaggle", default="data/kaggle")
    ap.add_argument("--commons-annotations", default="data/commons/annotations")
    ap.add_argument("--commons-features", default="data/cache/commons_features")
    ap.add_argument("--out", default="data/combined")
    args = ap.parse_args()
    out = REPO_ROOT / args.out
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    (out / "activity_features").mkdir(parents=True, exist_ok=True)

    kg = json.load(open(REPO_ROOT / args.kaggle / "splits.json"))
    splits = {k: list(kg[k]) for k in ("train", "val", "test")}
    for vid in [v for k in splits for v in splits[k]]:
        shutil.copy2(REPO_ROOT / args.kaggle / "annotations" / f"{vid}.json", out / "annotations")
        shutil.copy2(REPO_ROOT / args.kaggle / "cache/activity_features" / f"{vid}.npz", out / "activity_features")

    counts = {k: Counter() for k in splits}
    anns = [json.load(open(f, encoding="utf-8")) for f in sorted((REPO_ROOT / args.commons_annotations).glob("*.json"))]
    anns = [a for a in anns if (REPO_ROOT / args.commons_features / f"{a['video_id']}.npz").exists()]
    fixtures = {}
    for a in anns:
        if a["match_id"].startswith("commons_club_"):
            fixtures.setdefault(a["match_id"], set()).add(a["events"][0]["label"])
    order = sorted(fixtures, key=lambda m: ("wide" not in fixtures[m], "boundary" not in fixtures[m], m))
    club_split = {m: CYCLE[i % len(CYCLE)] for i, m in enumerate(order)}
    for a in anns:
        f = REPO_ROOT / args.commons_annotations / f"{a['video_id']}.json"
        feat = REPO_ROOT / args.commons_features / f"{a['video_id']}.npz"
        sp = club_split.get(a["match_id"]) or next((s for p, s in COMMONS_SPLIT.items() if a["match_id"].startswith(p)), None)
        if sp is None or not feat.exists():
            print(f"skip {a['video_id']} (split={sp}, features={'yes' if feat.exists() else 'missing'})")
            continue
        splits[sp].append(a["video_id"])
        counts[sp][a["events"][0]["label"]] += 1
        shutil.copy2(f, out / "annotations")
        shutil.copy2(feat, out / "activity_features")
    json.dump({**splits, "commons_split": {**COMMONS_SPLIT, **club_split}, "commons_counts": {k: dict(v) for k, v in counts.items()}},
              open(out / "splits.json", "w"), indent=1)
    print({k: len(v) for k, v in splits.items()}, "commons:", {k: dict(v) for k, v in counts.items()})


if __name__ == "__main__":
    main()
