"""Merge real role-crop datasets (same CSV format) into one training directory.

    python scripts/merge_role_datasets.py --sources data/roboflow/roles data/dsr/roles --out data/roles_real

DeepSportradar labels only the facing batter, so its "other" class also contains the non-striker.
Its "other" crops are therefore subsampled (--dsr-other-keep, default 0.4). This limits the label
noise and the class imbalance.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

from src.utils.config import REPO_ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", default=["data/roboflow/roles", "data/dsr/roles"])
    ap.add_argument("--out", default="data/roles_real")
    ap.add_argument("--dsr-other-keep", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    out = REPO_ROOT / args.out
    shutil.rmtree(out, ignore_errors=True)
    for split in ("train", "val", "test"):
        rows = []
        for src in args.sources:
            base = REPO_ROOT / src
            tag = base.parent.name
            f = base / f"{split}.csv"
            if not f.exists():
                continue
            for r in csv.DictReader(open(f)):
                if tag == "dsr" and r["role"] == "other" and random.random() > args.dsr_other_keep:
                    continue
                dst = out / tag / r["path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(base / r["path"], dst)
                r["path"] = f"{tag}/{r['path']}"
                rows.append(r)
        if rows:
            with open(out / f"{split}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        print(split, len(rows), dict(Counter(r["role"] for r in rows)))


if __name__ == "__main__":
    main()
