"""Import English club-cricket delivery videos from Wikimedia Commons (one delivery per file).

Source files: data/raw/commons_club/<Commons file name>.webm (see docs/datasets.md; downloaded as the
480p transcodes or originals from upload.wikimedia.org). The uploader describes the outcome of each
delivery in the file title, e.g. "pull shot four runs", "bowler hit for six", "batting leave". Labels:

* title mentions "four" or "six"           -> boundary
* title mentions "dead ball"               -> skipped (not a scenario class)
* other descriptive titles (shot / leave / LBW appeal / bowled / run out / beamer) -> normal
* untitled numbered files                  -> labelled from the uploader's file DESCRIPTION instead
  (data/raw/commons_club/labels_from_descriptions.json, built from descriptions.json by keyword rules:
  "'wide ball'" / "signals a wide" -> wide; "four runs" / "boundary four" / "hit for six" -> boundary;
  a described delivery or shot with neither -> normal; "dead ball" -> skipped). The description of
  every clip is kept in its annotation (`source_label`).

Each clip is re-encoded to 640 px wide, 25 fps H.264, at most --max-seconds long, and written to
data/commons/clips with an annotation in data/commons/annotations (match_id = the fixture, so
grouped splits never put two deliveries of one fixture on both sides).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import _bootstrap  # noqa: F401

from src.utils.config import REPO_ROOT
from src.utils.video import probe

DESCRIPTIVE = re.compile(r"(shot|leave|appeal|bowled|run out|beamer|drive|yorker|six|four|defensive|glance|cut)", re.I)


def label_from_title(title: str) -> str | None:
    t = title.lower().replace("_", " ")
    if "dead ball" in t:
        return None
    if re.search(r"\b(four|six)\b", t):
        return "boundary"
    if DESCRIPTIVE.search(t):
        return "normal"
    return None


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/raw/commons_club")
    ap.add_argument("--max-seconds", type=float, default=16.0)
    args = ap.parse_args()
    out_v = REPO_ROOT / "data/commons/clips"
    out_a = REPO_ROOT / "data/commons/annotations"
    out_v.mkdir(parents=True, exist_ok=True)
    out_a.mkdir(parents=True, exist_ok=True)
    n = 0
    src_dir = REPO_ROOT / args.src
    by_desc = {}
    if (src_dir / "labels_from_descriptions.json").exists():
        by_desc = {k.replace(" ", "_"): v for k, v in json.load(open(src_dir / "labels_from_descriptions.json")).items()}
    descs = {}
    if (src_dir / "descriptions.json").exists():
        descs = {k.replace(" ", "_"): v for k, v in json.load(open(src_dir / "descriptions.json", encoding="utf-8")).items()}
    files = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in (".webm", ".mpg", ".ogv"))
    for src in files:
        title = src.name
        lab = by_desc.get(title) or label_from_title(title)
        if lab is None:
            print(f"skip (no usable label): {title}")
            continue
        fixture = slug(re.split(r",| at | Video ", title.replace("_", " "))[0])
        vid = f"commons_club_{slug(src.stem)[:70]}_{lab}"
        dst = out_v / f"{vid}.mp4"
        if not dst.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-t", f"{args.max_seconds}",
                            "-vf", "scale=640:-2,fps=25", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21",
                            "-c:a", "aac", str(dst)], check=True)
        m = probe(dst)
        page = "https://commons.wikimedia.org/wiki/File:" + title
        ann = {"video_id": vid, "match_id": f"commons_club_{fixture}",
               "video_path": str(dst.relative_to(REPO_ROOT)).replace("\\", "/"),
               "fps": m.fps, "width": m.width, "height": m.height, "num_frames": m.num_frames,
               "source": {"url": page, "license": "CC BY-SA 4.0",
                          "attribution": "Acabashi / Wikimedia Commons", "source_time_s": 0.0},
               "source_label": f"uploader's title/description: {title} :: "
                               + re.sub(r"\s+", " ", descs.get(title, "")).split(" during ")[0][:200],
               "annotated_frames": [], "events": [{"label": lab, "start_frame": 0, "end_frame": max(0, m.num_frames - 1)}],
               "tracks": []}
        json.dump(ann, open(out_a / f"{vid}.json", "w", encoding="utf-8"), indent=1)
        n += 1
        print(f"{vid}: {lab}, {m.num_frames} frames, fixture={fixture}")
    print(f"imported {n} club clips")


if __name__ == "__main__":
    main()
