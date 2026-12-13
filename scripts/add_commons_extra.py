"""Cut hand-verified test clips from extra Wikimedia Commons cricket videos.

The source files are downloaded to data/raw/commons_extra/ (see docs/datasets.md for the URLs).
Each clip below was located and labelled by inspecting 4 fps contact sheets by eye:

* this_is_cricket_*_boundary: a broadcast delivery (1999 World Cup footage in the "This is cricket"
  compilation) followed directly by the umpire signalling SIX (both arms raised above the head).
* gilchrist_mcg_normal: two consecutive deliveries to Adam Gilchrist at the MCG (wicketkeeper,
  slip and batter in view); no extras or boundary are signalled.

Writes data/commons/clips/<id>.mp4 (H.264) and data/commons/annotations/<id>.json in the same
format as scripts/mine_commons_clips.py. make_combined_activity_set.py splits them BY SOURCE VIDEO:
This_is_cricket -> train, This_is_batting -> val, the Gilchrist clip -> test.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import _bootstrap  # noqa: F401

from src.utils.config import REPO_ROOT
from src.utils.video import probe

SRC = REPO_ROOT / "data/raw/commons_extra"
CLIPS = [
    # id, source file, start s, end s, label, licence, author, file page
    ("commons_this_is_cricket_t003_boundary", "This_is_cricket.ogv", 2.95, 5.30, "boundary", "CC BY-SA 3.0", "Edward Fox",
     "https://commons.wikimedia.org/wiki/File:This_is_cricket.ogv",
     "delivery (scorecard AUS v BAN) then umpire signals SIX"),
    ("commons_this_is_cricket_t008_boundary", "This_is_cricket.ogv", 8.00, 10.50, "boundary", "CC BY-SA 3.0", "Edward Fox",
     "https://commons.wikimedia.org/wiki/File:This_is_cricket.ogv",
     "delivery (scorecard KEN v ZIM) then umpire signals SIX"),
    ("commons_this_is_batting_t025_boundary", "This_is_batting.ogv", 25.2, 31.0, "boundary", "CC BY-SA 3.0", "Edward Fox",
     "https://commons.wikimedia.org/wiki/File:This_is_batting.ogv",
     "delivery hit into the crowd, crowd shows '6' cards, score 68-3 -> 74-3"),
    ("commons_gilchrist_mcg_normal", "Adam_gilchrist_mcg_v_india.ogv", 0.0, 16.5, "normal", "CC BY-SA 3.0", "Nomadtales",
     "https://commons.wikimedia.org/wiki/File:Adam_gilchrist_mcg_v_india.ogv",
     "two deliveries to the batter, no extras or boundary signalled"),
]


def main() -> None:
    out_v = REPO_ROOT / "data/commons/clips"
    out_a = REPO_ROOT / "data/commons/annotations"
    out_v.mkdir(parents=True, exist_ok=True)
    out_a.mkdir(parents=True, exist_ok=True)
    for vid, src, t0, t1, lab, lic, author, page, note in CLIPS:
        dst = out_v / f"{vid}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0}", "-i", str(SRC / src), "-t", f"{t1 - t0}",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "aac", str(dst)], check=True)
        m = probe(dst)
        ann = {"video_id": vid, "match_id": f"commons_{Path(src).stem.lower()}",
               "video_path": str(dst.relative_to(REPO_ROOT)).replace("\\", "/"),
               "fps": m.fps, "width": m.width, "height": m.height, "num_frames": m.num_frames,
               "source": {"url": page, "license": lic, "attribution": f"{author} / Wikimedia Commons", "source_time_s": t0},
               "source_label": f"hand-verified: {note}", "split": "test_only",
               "annotated_frames": [], "events": [{"label": lab, "start_frame": 0, "end_frame": max(0, m.num_frames - 1)}],
               "tracks": []}
        json.dump(ann, open(out_a / f"{vid}.json", "w", encoding="utf-8"), indent=1)
        print(f"{vid}: {m.num_frames} frames @ {m.fps:.1f} fps, {m.width}x{m.height}, label={lab}")


if __name__ == "__main__":
    main()
