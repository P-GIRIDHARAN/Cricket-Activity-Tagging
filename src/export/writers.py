"""Writers for per-frame annotations (JSON + CSV) and the activity / detection summaries.

Per-frame JSON schema (docs/annotation_schema.md):
{
  "schema_version": "1.0",
  "video": {"path", "fps", "width", "height", "num_frames"},
  "models": {...},
  "clip_prediction": {"label", "confidence"},
  "events": [{"label", "start_frame", "end_frame", "start_time", "end_time", "confidence", "peak_confidence"}],
  "frames": [{"frame_index", "timestamp", "scene_cut",
              "event": {"label", "confidence"},
              "detections": [{"track_id", "bbox": [x1,y1,x2,y2], "role", "confidence", "role_confidence", "det_confidence"}]}]
}
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..utils.labels import ACTIVITY_DISPLAY, ROLE_CLASSES, ROLE_DISPLAY

CSV_FIELDS = [
    "frame_index", "timestamp", "event_label", "event_confidence", "track_id",
    "x1", "y1", "x2", "y2", "role", "confidence", "role_confidence", "det_confidence",
]


def _public_frame(rec: dict) -> dict:
    return {
        "frame_index": rec["frame_index"],
        "timestamp": round(rec["timestamp"], 4),
        "scene_cut": rec.get("scene_cut", False),
        "event": {"label": ACTIVITY_DISPLAY[rec["event"]["label_key"]], "confidence": round(float(rec["event"]["confidence"]), 4)},
        "detections": [
            {
                "track_id": d["track_id"],
                "bbox": [round(float(v), 1) for v in d["bbox"]],
                "role": ROLE_DISPLAY[d["role_key"]],
                "confidence": round(float(d["confidence"]), 4),
                "role_confidence": round(float(d["role_confidence"]), 4),
                "det_confidence": round(float(d["det_confidence"]), 4),
            }
            for d in rec["detections"]
        ],
    }


def write_json(path: str | Path, result: dict, indent: int | None = 1) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "schema_version": "1.0",
        "video": result["video"],
        "models": result["models"],
        "clip_prediction": {
            "label": ACTIVITY_DISPLAY[result["clip_prediction"][0]],
            "confidence": round(float(result["clip_prediction"][1]), 4),
        },
        "events": [dict(e, label=ACTIVITY_DISPLAY[e["label"]]) for e in result["events"]],
        "frames": [_public_frame(r) for r in result["frames"]],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=indent)


def write_csv(path: str | Path, frames: list[dict]) -> None:
    """One row per detection; frames without detections get one row with empty detection fields."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        wr.writeheader()
        for rec in frames:
            pf = _public_frame(rec)
            base = {
                "frame_index": pf["frame_index"],
                "timestamp": pf["timestamp"],
                "event_label": pf["event"]["label"],
                "event_confidence": pf["event"]["confidence"],
            }
            if not pf["detections"]:
                wr.writerow({**base, **{k: "" for k in CSV_FIELDS[4:]}})
            for d in pf["detections"]:
                x1, y1, x2, y2 = d["bbox"]
                wr.writerow({**base, "track_id": d["track_id"], "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                             "role": d["role"], "confidence": d["confidence"],
                             "role_confidence": d["role_confidence"], "det_confidence": d["det_confidence"]})


def write_activity_summary(out_dir: str | Path, stem: str, result: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = result["video"]["fps"]
    frames = result["frames"]
    counts: dict[str, int] = defaultdict(int)
    for r in frames:
        counts[r["event"]["label_key"]] += 1
    summary = {
        "video": result["video"]["path"],
        "activity_source": result["models"]["activity"],
        "clip_prediction": {"label": ACTIVITY_DISPLAY[result["clip_prediction"][0]], "confidence": round(float(result["clip_prediction"][1]), 4)},
        "num_events": len(result["events"]),
        "events": [dict(e, label=ACTIVITY_DISPLAY[e["label"]]) for e in result["events"]],
        "frames_per_label": {ACTIVITY_DISPLAY[k]: v for k, v in sorted(counts.items())},
        "seconds_per_label": {ACTIVITY_DISPLAY[k]: round(v / fps, 2) for k, v in sorted(counts.items())},
    }
    p = out_dir / f"{stem}_activity_summary.json"
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(out_dir / f"{stem}_activity_events.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["label", "start_frame", "end_frame", "start_time", "end_time", "confidence", "peak_confidence"])
        for e in result["events"]:
            wr.writerow([ACTIVITY_DISPLAY[e["label"]], e["start_frame"], e["end_frame"], e["start_time"], e["end_time"], e["confidence"], e["peak_confidence"]])
    return p


def write_detection_summary(out_dir: str | Path, stem: str, result: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = result["video"]["fps"]
    tracks: dict[int, dict] = {}
    per_role_dets: dict[str, list[float]] = defaultdict(list)
    for r in result["frames"]:
        for d in r["detections"]:
            per_role_dets[d["role_key"]].append(d["confidence"])
            t = tracks.setdefault(d["track_id"], {"track_id": d["track_id"], "first_frame": r["frame_index"],
                                                   "role_frames": defaultdict(int), "conf": []})
            t["last_frame"] = r["frame_index"]
            t["role_frames"][d["role_key"]] += 1
            t["conf"].append(d["role_confidence"])
    track_rows = []
    for t in tracks.values():
        dom = max(t["role_frames"].items(), key=lambda kv: kv[1])[0]
        n = sum(t["role_frames"].values())
        track_rows.append({
            "track_id": t["track_id"],
            "dominant_role": ROLE_DISPLAY[dom],
            "role_purity": round(t["role_frames"][dom] / n, 4),
            "num_role_changes_frames": n - t["role_frames"][dom],
            "first_frame": t["first_frame"],
            "last_frame": t["last_frame"],
            "num_frames": n,
            "duration_s": round(n / fps, 2),
            "mean_role_confidence": round(float(np.mean(t["conf"])), 4),
        })
    track_rows.sort(key=lambda r: r["track_id"])
    lengths = [r["num_frames"] for r in track_rows]
    summary = {
        "video": result["video"]["path"],
        "detector": result["models"]["detector"],
        "role_classifier": result["models"]["roles"],
        "num_frames": len(result["frames"]),
        "num_scene_cuts": int(sum(1 for r in result["frames"] if r.get("scene_cut"))),
        "num_tracks": len(track_rows),
        "mean_track_length_frames": round(float(np.mean(lengths)), 2) if lengths else 0.0,
        "per_role": {
            ROLE_DISPLAY[role]: {
                "detections": len(per_role_dets.get(role, [])),
                "mean_det_confidence": round(float(np.mean(per_role_dets[role])), 4) if per_role_dets.get(role) else None,
                "tracks_dominant": sum(1 for r in track_rows if r["dominant_role"] == ROLE_DISPLAY[role]),
            }
            for role in ROLE_CLASSES
        },
        "tracks": track_rows,
    }
    p = out_dir / f"{stem}_detection_summary.json"
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(out_dir / f"{stem}_tracks.csv", "w", newline="", encoding="utf-8") as fh:
        if track_rows:
            wr = csv.DictWriter(fh, fieldnames=list(track_rows[0].keys()))
            wr.writeheader()
            wr.writerows(track_rows)
    return p
