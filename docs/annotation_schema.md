# Annotation schemas

There are two schemas: the **ground-truth** schema used for training and evaluation (one file per
video in `data/annotations/`), and the **prediction** schema written by `src/inference.py`.

## 1. Ground truth (`data/annotations/<video_id>.json`)

```json
{
  "video_id": "m01_c03",
  "match_id": "m01",
  "video_path": "data/raw/m01_c03.mp4",
  "fps": 25.0, "width": 1280, "height": 720, "num_frames": 300,
  "source": {"url": "https://...", "license": "CC-BY-4.0", "attribution": "Uploader, title"},
  "annotated_frames": "all",
  "events": [
    {"label": "wide", "start_frame": 40, "end_frame": 120}
  ],
  "tracks": [
    {"track_id": 1, "role": "striker",
     "boxes": [{"frame": 0, "bbox": [612.0, 210.5, 640.2, 290.0], "occluded": false}]}
  ]
}
```

| field | meaning |
|---|---|
| `match_id` | grouping key: all clips of a match are put in the same split |
| `video_path` | relative to the annotation file, or to the repository root |
| `annotated_frames` | `"all"`, or the list of frames on which **every** visible person is boxed. Detection and tracking metrics are computed only on these frames |
| `events[].label` | `wide`, `leg_bye`, `boundary`, `normal` (frames outside every event are `no_event`) |
| `events[].start_frame/end_frame` | inclusive. The event starts when the bowler enters the delivery stride and ends when the outcome is complete: the umpire's signal ends (wide), the batters complete their runs (leg bye), or the ball crosses the rope (boundary) |
| `tracks[].role` | `striker`, `non_striker`, `umpire`, `wicketkeeper`, `other` |
| `tracks[].track_id` | constant for one physical person within one shot. After a camera cut a person gets a new id |
| `bbox` | `[x1, y1, x2, y2]`, absolute pixels, tight around the visible body including bat and helmet |

CVAT exports are converted to this format with `scripts/convert_cvat.py`.

## 2. Predictions (`--output-json`)

```json
{
  "schema_version": "1.0",
  "video": {"path": "clip.mp4", "fps": 25.0, "width": 1280, "height": 720, "num_frames": 300},
  "models": {"detector": "...", "roles": "...", "activity": "..."},
  "clip_prediction": {"label": "Wide", "confidence": 0.81},
  "events": [{"label": "Wide", "start_frame": 38, "end_frame": 117, "start_time": 1.52, "end_time": 4.68,
              "confidence": 0.81, "peak_confidence": 0.93}],
  "frames": [
    {"frame_index": 0, "timestamp": 0.0, "scene_cut": false,
     "event": {"label": "No Event", "confidence": 0.91},
     "detections": [
       {"track_id": 4, "bbox": [612.0, 210.5, 640.2, 290.0], "role": "Striker",
        "confidence": 0.74, "role_confidence": 0.86, "det_confidence": 0.86}
     ]}
  ]
}
```

* `event.label` is one of `Wide`, `Leg Bye`, `Boundary`, `Normal Delivery` and `No Event`. `event.confidence` is the smoothed
  probability of that label at this frame.
* `confidence` is `det_confidence × role_confidence`: the probability that the box is a person
  **and** has this role. It ranks the boxes for the role-aware mAP.
* `role_confidence` is the temporally smoothed role probability of the track.
* `det_confidence` is the YOLO score of the detection matched to the track in this frame.

## 3. Predictions (`--output-csv`)

There is one row per detection. A frame with no detections gets one row with empty detection columns, so
every frame keeps its event label.

```
frame_index,timestamp,event_label,event_confidence,track_id,x1,y1,x2,y2,role,confidence,role_confidence,det_confidence
0,0.0,No Event,0.91,4,612.0,210.5,640.2,290.0,Striker,0.74,0.86,0.86
```

## 4. Summaries (`--summary-dir`)

* `<stem>_activity_summary.json` holds the clip prediction, the event segments, and the time per label.
* `<stem>_activity_events.csv` has one row per event segment.
* `<stem>_detection_summary.json` holds per-role detection counts and confidences, plus per-track dominant role,
  role purity and lifetime.
* `<stem>_tracks.csv` has one row per track.
