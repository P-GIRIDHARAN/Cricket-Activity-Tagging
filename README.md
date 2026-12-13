# Cricket Activity Tagging: EdgeFleet.AI Computer Vision Assessment

An end-to-end system for cricket broadcast video. It has four parts:

* **Detection and tracking.** People on the field are detected with a fine-tuned YOLO11 detector and tracked with ByteTrack plus scene-cut resets, so each person keeps a stable ID.
* **Role classification.** Each person is labelled **Striker / Non-Striker / Umpire / Wicketkeeper / Other Person**. The classifier fuses a fine-tuned crop CNN with a pitch-geometry prior, smooths roles per track, and assigns them under per-frame uniqueness constraints.
* **Delivery outcomes.** Deliveries are classified as **Wide / Leg Bye / Boundary**, plus the helper classes *Normal Delivery* and *No Event*. A multimodal temporal model fuses three streams with per-step modality attention and passes them to a BiGRU. The streams are frame embeddings, audio (log-mel, energy and flux), and perception cues. The cues include a **learned umpire-signal classifier** (wide = arms horizontal, six = arms raised), the umpire's arm span, the batters' running, and camera pan.
* **Outputs.** It renders annotated MP4s and writes per-frame JSON and CSV annotations, activity and detection summaries, and an evaluation report.

Architecture, modelling decisions and limitations are in **[docs/technical_report.md](docs/technical_report.md)**.

```
frame ─► scene-cut detector ─► YOLO11 person detector ─► ByteTrack ─► pitch localisation
                                                                     │
          role = argmax Hungarian[ EMA_track( log p_CNN(crop, geometry) + w·log p_geometry ) ]
                                                                     │
   cues (umpire-signal CNN, arm span, batter velocities, pan, grass %, cuts) + MobileNetV3 frame embedding + audio
                                                                     │
          modality attention ─► sliding-window BiGRU ─► overlap-add ─► smoothing + hysteresis ─► events
                                                                     │
                               annotated MP4 + per-frame JSON/CSV + summaries
```

## Results on real footage (held-out test data)

| task | test data | result |
|---|---|---|
| Person detection | DeepSportradar broadcast videos (7,498 GT boxes) | AP@0.5 **0.944**, AP@0.5:0.95 0.731 |
| Tracking | Same videos, 24 GT identities | **MOTA 0.937, IDF1 0.855**, 26 ID switches |
| Roles | Same videos / Roboflow images | Umpire AP **0.99 / 1.00**; Other 0.83. **Striker and wicketkeeper fail on unfamiliar pitches (AP ≈ 0.02)**; see the report §5.3 |
| Activity (Wide / Boundary / Normal) | 15 real test clips: 10 Kaggle broadcast + 5 Wikimedia Commons | Macro-F1 **0.73** (previous Kaggle-only model: 0.40 on the same clips). Kaggle part 0.79 (rule baseline 0.60); Boundary recall 1.00 (3 clips) |
| Umpire-signal CNN | 104 real images | Wide F1 0.89, Six F1 0.90 |
| Leg Bye | | **Not evaluated:** no real labelled footage could be found (report §5.6) |

Full reports are in `outputs/eval_real/`. Processed videos are in `outputs/videos/` (see its README).

## Repository layout

```
configs/            default.yaml (inference), train_*.yaml, data_sources.yaml
src/
  detection/        YOLO11 person detector wrapper
  tracking/         ByteTrack re-implementation, Kalman filter, scene-cut detector
  role_classification/  pitch geometry + prior, RoleNet (crop CNN + geometry), temporal/constrained assignment,
                    umpire-signal classifier
  activity_classification/  frame encoder + cue extractor, BiGRU model, windowing/decoding, rule baseline
  visualization/    overlay renderer (role colours, IDs, confidences, event HUD)
  export/           JSON / CSV / summary writers
  evaluation/       activity, detection (mAP), tracking (MOTA/IDF1) metrics
  pipeline.py       orchestration;  inference.py  CLI
scripts/            dataset importers (Roboflow, Kaggle, Wikimedia Commons mining), CVAT conversion, splitting,
                    leakage validation, training, feature extraction, evaluation, demo videos, run_real_pipeline.py
weights/            checkpoints (release assets) + manifest.yaml
outputs/            annotations/, videos/, summaries/, eval_real/  (all from REAL footage)
docs/               technical_report.md, annotation_schema.md, annotation_guidelines.md, datasets.md
tests/              unit tests (pytest)
```

## Setup

You need Python 3.10 or newer. A CUDA GPU is optional but recommended for training. Everything also runs on CPU.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
# GPU: install the matching torch/torchvision first, e.g.
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# or: conda env create -f environment.yml && conda activate edgefleet-cricket
```

ffmpeg on PATH is optional. With it, the output MP4s are re-encoded to H.264 so they play in browsers and on GitHub.

## Quick start

```bash
python scripts/fetch_weights.py               # trained weights -> weights/ (see weights/README.md)
python -m src.inference --input path/to/clip.mp4 \
    --output-video outputs/videos/clip_annotated.mp4 \
    --output-json  outputs/annotations/clip.json \
    --output-csv   outputs/annotations/clip.csv \
    --weights-dir  weights
```

`--input` can also be a directory, in which case the three output arguments are directories. Summaries go to `--summary-dir`, which defaults to `outputs/summaries`.

## Reproducing the released real-footage models

The released weights are trained on two public real-footage datasets, listed with licences and caveats in [docs/datasets.md](docs/datasets.md):

* **Roboflow "Cricket Equipment Detection"** provides real role-labelled person boxes. It trains the detector and the role classifier.
* **Kaggle "Cricket Videos of Legal, Wide, LBW and No Balls"** provides real broadcast delivery clips with audio. It trains the activity model.
* **Kaggle umpire-signal image sets** (MIT and CC0) train the umpire-signal classifier: `python scripts/train_umpire_signal.py`.
* **Wikimedia Commons club-match recordings** (CC BY, PattmanSport) are long and unlabelled. `scripts/mine_commons_clips.py` proposes umpire-signal moments, a human verifies them, and the accepted moments are cut into labelled clips. These clips are the openly licensed real footage used for the published demo videos.
* **Wikimedia Commons one-delivery club videos** (CC BY-SA 4.0, Acabashi; 29 clips from 14 Essex fixtures) are labelled from the uploader's titles and descriptions (`scripts/import_commons_club.py`), and 4 hand-verified clips come from other Commons videos (`scripts/add_commons_extra.py`). Together with the Kaggle clips they form the combined activity set (`scripts/make_combined_activity_set.py`, split by fixture), which adds real **Boundary** and more **Wide** clips.

```bash
# download both datasets (commands in docs/datasets.md), then:
python scripts/run_real_pipeline.py      # import -> split/validate -> train detector, roles, activity -> evaluate -> demo
```

The results go to `outputs/eval_real/`. Activity results are in `metrics.md`; detection and role results on real images are in `images/metrics.md`. The demo videos are `outputs/videos/real_*`.

No public dataset found contains labelled **Leg Bye** clips. Real **Boundary** clips (16) come only from Wikimedia Commons, and only 3 of them are in the test split. The coverage of each class is stated next to every number in the report. Clip-level activity results on the combined test set are in `outputs/eval_real/activity_combined/test_clip_level.json`.

## Training on your own annotated footage

```bash
# 1. footage: list permitted clips (with licence) in configs/data_sources.yaml
python scripts/download_data.py
# 2. annotate in CVAT following docs/annotation_guidelines.md, then convert each export
python scripts/convert_cvat.py --xml exports/m01_c01.xml --video-id m01_c01 --match-id m01 \
    --video-path data/raw/m01_c01.mp4 --license CC-BY-4.0 --out data/annotations
# 3. match-grouped train/val/test split + leakage checks
python scripts/make_splits.py
python scripts/validate_splits.py
# 4. build the YOLO detection set and the role-crop set
python scripts/prepare_dataset.py
# 5. train (each writes weights/<model>/... and val_metrics.json)
python scripts/train_detector.py                # two-stage fine-tuning of YOLO11s
python scripts/train_role_classifier.py
python scripts/extract_activity_features.py     # runs the trained perception stack on every clip
python scripts/train_activity.py
# 6. evaluate on the held-out test split and render the demo
python scripts/evaluate.py --split test         # -> outputs/eval/metrics.{json,md} + confusion matrices
python scripts/generate_demo_videos.py          # -> outputs/videos/demo_all_scenarios.mp4
```

Any config value can be overridden from the command line, for example `python scripts/train_detector.py --override epochs=50 imgsz=1280 batch=8`.

## Outputs

| output | location | schema |
|---|---|---|
| Annotated video | `--output-video` | Role-coloured boxes labelled `#id Role conf | det conf`, plus an event HUD with a confidence bar and a flashing border during events |
| Per-frame annotations | `--output-json`, `--output-csv` | `frame_index`, `timestamp`, event label and confidence, and detections with `track_id`, `bbox [x1,y1,x2,y2]`, `role`, `confidence`. See [docs/annotation_schema.md](docs/annotation_schema.md) |
| Activity results | `outputs/summaries/<clip>_activity_summary.json`, `_activity_events.csv` | Clip prediction, event segments, time per label |
| Detection and role results | `outputs/summaries/<clip>_detection_summary.json`, `_tracks.csv` | Per-role counts and confidences, and per-track role purity and lifetime |
| Evaluation | `outputs/eval*/metrics.md`, `metrics.json`, `cm_*.png` | Activity P/R/F1, macro F1 and confusion matrices; mAP@0.5 and mAP@0.5:0.95 and per-role P/R/F1; MOTA, IDF1, ID switches and fragmentation |

Sample files from **real** clips are committed in `outputs/annotations/`, `outputs/summaries/`, `outputs/videos/` and `outputs/eval_real/`. Processed Commons clips are CC BY and attributed to PattmanSport / Wikimedia Commons. Processed Kaggle broadcast clips are for assessment only; see the caveat in docs/datasets.md.

## Tests

```bash
pytest -q
```

## Data, licences and acknowledgements

See [docs/datasets.md](docs/datasets.md). In short:

* No raw footage is committed. Downloads are scripted.
* Detector initialisation comes from Ultralytics YOLO11 (AGPL-3.0).
* The crop and frame encoders come from torchvision MobileNetV3-Small (ImageNet).
* ByteTrack, CLEAR-MOT, IDF1 and COCO-AP are re-implemented from their papers.

The repository's own code is MIT-licensed; see `LICENSE`.
