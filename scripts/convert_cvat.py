"""Convert a CVAT "CVAT for video 1.1" XML export into this repository's annotation JSON.

Annotation protocol in CVAT (see docs/annotation_guidelines.md):
  * one *track* per person, label = role (striker / non_striker / umpire / wicketkeeper / other);
    keyframes every ~10 frames, CVAT interpolates in between; `outside="1"` ends visibility.
  * delivery outcomes as *tag* annotations on every frame of the event, label = event name
    (wide / leg_bye / boundary / normal). Contiguous tagged frames become one event segment.

Usage:
    python scripts/convert_cvat.py --xml annotations.xml --video-id m01_c03 --match-id m01 \
        --video-path data/raw/m01_c03.mp4 --license CC-BY-4.0 --out data/annotations
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401

from src.utils.labels import normalize_activity, normalize_role
from src.utils.video import probe


def convert(xml_path: Path, video_id: str, match_id: str, video_path: str, license_: str, attribution: str) -> dict:
    root = ET.parse(xml_path).getroot()
    tracks = []
    for tr in root.iter("track"):
        label = tr.get("label", "")
        try:
            role = normalize_role(label)
        except ValueError:
            continue  # tags/other labels are handled below
        boxes = []
        for b in tr.iter("box"):
            if b.get("outside") == "1":
                continue
            boxes.append({
                "frame": int(b.get("frame")),
                "bbox": [round(float(b.get(k)), 1) for k in ("xtl", "ytl", "xbr", "ybr")],
                "occluded": b.get("occluded") == "1",
            })
        if boxes:
            tracks.append({"track_id": int(tr.get("id")) + 1, "role": role, "boxes": sorted(boxes, key=lambda x: x["frame"])})

    tag_frames: dict[str, list[int]] = defaultdict(list)
    for tag in root.iter("tag"):
        tag_frames[normalize_activity(tag.get("label"))].append(int(tag.get("frame")))
    events = []
    for label, frames in tag_frames.items():
        frames = sorted(set(frames))
        start = prev = frames[0]
        for f in frames[1:] + [None]:
            if f is None or f != prev + 1:
                events.append({"label": label, "start_frame": start, "end_frame": prev})
                if f is not None:
                    start = f
            if f is not None:
                prev = f
    events.sort(key=lambda e: e["start_frame"])

    meta = probe(video_path)
    return {
        "video_id": video_id,
        "match_id": match_id,
        "video_path": video_path,
        "fps": meta.fps, "width": meta.width, "height": meta.height, "num_frames": meta.num_frames,
        "source": {"license": license_, "attribution": attribution},
        "annotated_frames": "all",
        "events": [e for e in events if e["label"] != "no_event"],
        "tracks": tracks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--video-id", required=True)
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--video-path", required=True)
    ap.add_argument("--license", required=True)
    ap.add_argument("--attribution", default="")
    ap.add_argument("--out", default="data/annotations")
    args = ap.parse_args()
    ann = convert(Path(args.xml), args.video_id, args.match_id, args.video_path, args.license, args.attribution)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.video_id}.json", "w", encoding="utf-8") as fh:
        json.dump(ann, fh)
    print(f"wrote {out / (args.video_id + '.json')}: {len(ann['tracks'])} tracks, {len(ann['events'])} events")


if __name__ == "__main__":
    main()
