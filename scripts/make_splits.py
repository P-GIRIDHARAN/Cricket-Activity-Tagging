"""Create a match-grouped train/val/test split.

All clips of a match go to the same split, so frames, players, kits, grounds and camera set-ups of
one match never appear in two splits (prevents optimistic leakage). Among many random grouped
partitions, the one whose per-split class distribution is closest to the global one (and that has
every activity class in every split where possible) is selected.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import _bootstrap  # noqa: F401
import numpy as np

from src.utils.annotations import load_annotation_dir
from src.utils.config import REPO_ROOT
from src.utils.labels import ACTIVITY_CLASSES


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--out", default="data/splits.json")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.6, 0.2, 0.2])
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude-eval-pattern", default=None,
                    help="video ids containing this substring are dropped from val/test (e.g. augmented copies)")
    args = ap.parse_args()

    anns = load_annotation_dir(REPO_ROOT / args.annotations)
    if not anns:
        raise SystemExit(f"no annotations found in {args.annotations}")
    by_match: dict[str, list[str]] = defaultdict(list)
    for vid, a in anns.items():
        by_match[a.match_id].append(vid)
    matches = sorted(by_match)
    if len(matches) < 3:
        raise SystemExit("need at least 3 matches for a grouped train/val/test split")

    def class_hist(vids):
        c = Counter(anns[v].clip_label for v in vids)
        v = np.array([c[k] for k in ACTIVITY_CLASSES], float)
        return v / max(v.sum(), 1)

    global_hist = class_hist(list(anns))
    rng = np.random.default_rng(args.seed)
    best, best_cost = None, np.inf
    names = ["train", "val", "test"]
    for _ in range(args.trials):
        perm = rng.permutation(matches)
        n = len(perm)
        n_val = max(1, int(round(args.ratios[1] * n)))
        n_test = max(1, int(round(args.ratios[2] * n)))
        n_train = n - n_val - n_test
        if n_train < 1:
            continue
        parts = [perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]]
        vids = [[v for m in p for v in by_match[m]] for p in parts]
        cost = 0.0
        for vv in vids:
            h = class_hist(vv)
            cost += np.abs(h - global_hist).sum()
            cost += 0.5 * np.sum((h == 0) & (global_hist > 0))   # missing classes
        if cost < best_cost:
            best_cost, best = cost, (parts, vids)

    parts, vids = best
    if args.exclude_eval_pattern:
        vids = [vv if name == "train" else [v for v in vv if args.exclude_eval_pattern not in v] for name, vv in zip(names, vids)]
    out = {name: sorted(v) for name, v in zip(names, vids)}
    out["matches"] = {name: sorted(p.tolist()) for name, p in zip(names, parts)}
    out["seed"] = args.seed
    out["class_counts"] = {name: dict(Counter(anns[v].clip_label for v in out[name])) for name in names}
    with open(REPO_ROOT / args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    for name in names:
        print(f"{name:5s}: {len(out['matches'][name])} matches, {len(out[name])} clips, classes={out['class_counts'][name]}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
