"""Fetch raw footage listed in configs/data_sources.yaml into data/raw/.

* Entries without a `license` are rejected: only footage you are allowed to use may be added.
* `url: local:<path>` copies a file you already have; http(s) URLs are downloaded directly.
  (Streaming-platform URLs are intentionally not supported: their terms usually forbid downloading.)
* An optional `sha256` is verified.
* A provenance file data/raw/SOURCES.csv is written for docs/datasets.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401

from src.utils.config import REPO_ROOT, load_yaml


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="configs/data_sources.yaml")
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()

    entries = load_yaml(args.manifest).get("videos") or []
    if not entries:
        print(f"No videos listed in {args.manifest}. Add entries (see the comments in that file).")
        return 1
    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows, failed = [], 0
    for e in entries:
        vid, url, lic = e.get("video_id"), e.get("url", ""), (e.get("license") or "").strip()
        if not vid or not url or not e.get("match_id"):
            print(f"[skip] entry missing video_id/match_id/url: {e}")
            failed += 1
            continue
        if not lic:
            print(f"[skip] {vid}: no license given; refusing to use footage of unknown licence")
            failed += 1
            continue
        dst = out / f"{vid}.mp4"
        try:
            if url.startswith("local:"):
                src = Path(url[len("local:"):]).expanduser()
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    shutil.copy2(src, dst)
            elif url.startswith(("http://", "https://")):
                if not dst.exists():
                    print(f"[download] {vid} <- {url}")
                    urllib.request.urlretrieve(url, dst)
            else:
                raise ValueError(f"unsupported url scheme: {url}")
            if e.get("sha256") and sha256(dst) != e["sha256"]:
                raise ValueError("sha256 mismatch")
        except Exception as exc:  # noqa: BLE001 - report and continue with the other entries
            print(f"[fail] {vid}: {exc}")
            failed += 1
            continue
        rows.append({"video_id": vid, "match_id": e["match_id"], "file": str(dst.relative_to(REPO_ROOT)),
                     "license": lic, "attribution": e.get("attribution", ""), "url": url if not url.startswith("local:") else "local"})
        print(f"[ok] {vid}")
    with open(out / "SOURCES.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["video_id", "match_id", "file", "license", "attribution", "url"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} videos ready in {out}; {failed} skipped/failed")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
