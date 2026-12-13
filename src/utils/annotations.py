"""Ground-truth annotation format (one JSON file per video; see docs/annotation_schema.md).

{
  "video_id": "m01_c03", "match_id": "m01", "video_path": "data/raw/m01_c03.mp4",
  "fps": 25.0, "width": 1280, "height": 720, "num_frames": 300,
  "source": {"url": "...", "license": "...", "attribution": "..."},
  "annotated_frames": "all" | [0, 5, 10, ...],     # frames on which every visible person is boxed
  "events": [{"label": "wide", "start_frame": 40, "end_frame": 120}],
  "tracks": [{"track_id": 1, "role": "striker",
              "boxes": [{"frame": 0, "bbox": [x1, y1, x2, y2], "occluded": false}]}]
}
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import resolve
from .labels import ACTIVITY_CLASSES, normalize_activity, normalize_role


@dataclass
class GTEvent:
    label: str
    start_frame: int
    end_frame: int  # inclusive


@dataclass
class VideoAnnotation:
    video_id: str
    match_id: str
    video_path: str
    fps: float
    width: int
    height: int
    num_frames: int
    events: list[GTEvent]
    # frame -> list of (track_id, role, bbox, occluded)
    frame_boxes: dict[int, list[tuple[int, str, list[float], bool]]] = field(default_factory=dict)
    annotated_frames: list[int] = field(default_factory=list)
    source: dict = field(default_factory=dict)

    def frame_labels(self) -> np.ndarray:
        """Per-frame activity label index (no_event where no event is annotated)."""
        labels = np.full(self.num_frames, ACTIVITY_CLASSES.index("no_event"), dtype=np.int64)
        for ev in self.events:
            labels[max(0, ev.start_frame): min(self.num_frames, ev.end_frame + 1)] = ACTIVITY_CLASSES.index(ev.label)
        return labels

    @property
    def clip_label(self) -> str:
        """The dominant non-background event of the clip (longest), or no_event."""
        evs = [e for e in self.events if e.label != "no_event"]
        if not evs:
            return "no_event"
        return max(evs, key=lambda e: e.end_frame - e.start_frame).label


def load_annotation(path: str | Path) -> VideoAnnotation:
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    events = [GTEvent(normalize_activity(e["label"]), int(e["start_frame"]), int(e["end_frame"])) for e in d.get("events", [])]
    frame_boxes: dict[int, list] = defaultdict(list)
    for tr in d.get("tracks", []):
        role = normalize_role(tr["role"])
        for b in tr["boxes"]:
            frame_boxes[int(b["frame"])].append((int(tr["track_id"]), role, [float(v) for v in b["bbox"]], bool(b.get("occluded", False))))
    ann_frames = d.get("annotated_frames", "all")
    if ann_frames == "all":
        ann_frames = list(range(int(d["num_frames"])))
    vp = Path(d["video_path"])
    if not vp.is_absolute():
        local = Path(path).parent / vp
        vp = local if local.exists() else resolve(vp)
    return VideoAnnotation(
        video_id=d["video_id"],
        match_id=d["match_id"],
        video_path=str(vp),
        fps=float(d["fps"]),
        width=int(d["width"]),
        height=int(d["height"]),
        num_frames=int(d["num_frames"]),
        events=events,
        frame_boxes=dict(frame_boxes),
        annotated_frames=sorted(int(f) for f in ann_frames),
        source=d.get("source", {}),
    )


def load_annotation_dir(ann_dir: str | Path) -> dict[str, VideoAnnotation]:
    out = {}
    for p in sorted(Path(ann_dir).glob("*.json")):
        a = load_annotation(p)
        out[a.video_id] = a
    return out


def load_splits(path: str | Path) -> dict[str, list[str]]:
    """splits.json: {"train": [video_id...], "val": [...], "test": [...], "matches": {...}}"""
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    return {k: list(d[k]) for k in ("train", "val", "test")}
