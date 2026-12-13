"""Download trained weights listed in weights/manifest.yaml (GitHub release assets) and verify sha256.

    python scripts/fetch_weights.py                 # all entries
    python scripts/fetch_weights.py --only detector
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request

import _bootstrap  # noqa: F401

from src.utils.config import REPO_ROOT, load_yaml


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="weights/manifest.yaml")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    entries = load_yaml(args.manifest).get("weights") or {}
    status = 0
    for name, e in entries.items():
        if args.only and name not in args.only:
            continue
        dst = REPO_ROOT / e["path"]
        if not e.get("url"):
            print(f"[skip] {name}: no release URL in manifest yet (train it with {e.get('train_with', 'the training scripts')})")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            print(f"[download] {name} <- {e['url']}")
            urllib.request.urlretrieve(e["url"], dst)
        if e.get("sha256") and sha256(dst) != e["sha256"]:
            print(f"[fail] {name}: sha256 mismatch, deleting {dst}")
            dst.unlink()
            status = 1
            continue
        print(f"[ok] {name}: {dst.relative_to(REPO_ROOT)}")
    return status


if __name__ == "__main__":
    sys.exit(main())
