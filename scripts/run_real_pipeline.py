"""Reproduce the released REAL-footage models and results (see docs/datasets.md for downloads).

    python scripts/run_real_pipeline.py                     # all stages
    python scripts/run_real_pipeline.py --from features     # resume

Stages
  import_roboflow  real role-labelled images -> detector + role-crop datasets (split by recording)
  import_dsr       DeepSportradar broadcast videos -> tracking/role GT clips, role crops, detector frames
  merge_roles      Roboflow + DeepSportradar role crops -> data/roles_real
  train_detector   YOLO11n (COCO) -> two-stage fine-tuning on real person boxes (data/real_detector.yaml)
  train_roles      RoleNet on real crops -> weights/role_classifier/role_net.pt
  train_signal     umpire-signal CNN on real umpire images -> weights/umpire_signal/signal_net.pt
  import_kaggle    real broadcast delivery clips -> annotations with pseudo-match groups
  splits/validate  grouped split + leakage checks
  features         run the trained perception stack on every clip; cache visual / cue / audio streams
  commons_clips    hand-verified Wikimedia Commons clips (broadcast montage sixes, Gilchrist at the MCG)
  commons_club     Acabashi club-cricket delivery videos, labelled from the uploader's title/description
  commons_features cache feature streams for every Commons clip
  combine          Kaggle + Commons -> data/combined (Commons split by fixture)
  train_activity   multimodal BiGRU on real clips (no-ball clips oversampled x3) -> weights/activity/activity_net.pt
  evaluate_activity clip-level test metrics of the activity model (Kaggle + Commons test fixtures)
  evaluate         activity metrics on the held-out Kaggle test clips -> outputs/eval_real/
  evaluate_dsr     detection, role and tracking (MOTA/IDF1) metrics on DeepSportradar test videos
  evaluate_images  detection + role mAP on held-out real images -> outputs/eval_real/images/
  demo             processed videos of real test clips -> outputs/videos/real_*
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import _bootstrap  # noqa: F401

from src.utils.config import REPO_ROOT

PY = sys.executable
KG = "data/kaggle"
STAGES = [
    ("import_roboflow", ["scripts/import_roboflow_roles.py", "--striker-end", "bottom"]),
    ("import_dsr", ["scripts/import_deepsportradar.py"]),
    ("merge_roles", ["scripts/merge_role_datasets.py", "--sources", "data/roboflow/roles", "data/dsr/roles", "--out", "data/roles_real"]),
    ("train_detector", ["scripts/train_detector.py", "--override", "data=data/real_detector.yaml", "base_weights=yolo11n.pt",
                        "epochs=10", "unfreeze_epochs=0", "imgsz=640", "batch=16", "workers=0", "patience=50",
                        "project=runs/real_detector", "name=rf_dsr_person", "export_to=weights/detector/best.pt"]),
    ("train_roles", ["scripts/train_role_classifier.py", "--override", "data_dir=data/roles_real", "epochs=12", "batch_size=48",
                     "geometry_dropout=0.5", "num_workers=0", "patience=5", "export_to=weights/role_classifier/role_net.pt"]),
    ("train_signal", ["scripts/train_umpire_signal.py"]),
    ("import_kaggle", ["scripts/import_kaggle_deliveries.py"]),
    ("splits", ["scripts/make_splits.py", "--annotations", f"{KG}/annotations", "--out", f"{KG}/splits.json", "--exclude-eval-pattern", "_mirr"]),
    ("validate", ["scripts/validate_splits.py", "--annotations", f"{KG}/annotations", "--splits", f"{KG}/splits.json", "--frame-step", "5"]),
    ("features", ["scripts/extract_activity_features.py", "--annotations", f"{KG}/annotations", "--splits", f"{KG}/splits.json",
                  "--weights-dir", "weights", "--out", f"{KG}/cache/activity_features"]),
    ("commons_clips", ["scripts/add_commons_extra.py"]),
    ("commons_club", ["scripts/import_commons_club.py"]),
    ("commons_features", ["scripts/extract_activity_features.py", "--annotations", "data/commons/annotations", "--splits",
                          "data/commons/splits_all.json", "--weights-dir", "weights", "--out", "data/cache/commons_features"]),
    ("combine", ["scripts/make_combined_activity_set.py"]),
    ("train_activity", ["scripts/train_activity.py", "--override", "features_dir=data/combined/activity_features",
                        "splits=data/combined/splits.json", "epochs=60", "windows_per_event=6", "oversample.noballs=3",
                        "export_to=weights/activity/activity_net.pt"]),
    ("evaluate_activity", ["scripts/eval_activity_clips.py", "--weights", "weights/activity/activity_net.pt",
                           "--features-dir", "data/combined/activity_features", "--splits", "data/combined/splits.json",
                           "--split", "test", "--out", "outputs/eval_real/activity_combined/test_clip_level.json"]),
    ("evaluate", ["scripts/evaluate.py", "--annotations", f"{KG}/annotations", "--splits", f"{KG}/splits.json", "--weights-dir", "weights",
                  "--features-dir", f"{KG}/cache/activity_features", "--out", "outputs/eval_real"]),
    ("evaluate_dsr", ["scripts/evaluate.py", "--annotations", "data/dsr/annotations", "--splits", "data/dsr/splits.json",
                      "--weights-dir", "weights", "--perception-only", "--merge-roles", "non_striker=other",
                      "--out", "outputs/eval_real/deepsportradar"]),
    ("evaluate_images", ["scripts/evaluate_images.py", "--gt", "data/roboflow/gt_test.json", "--weights-dir", "weights",
                         "--out", "outputs/eval_real/images"]),
    ("demo", ["scripts/generate_demo_videos.py", "--annotations", f"{KG}/annotations", "--splits", f"{KG}/splits.json",
              "--weights-dir", "weights", "--name", "real_demo_kaggle_test", "--labels", "wide", "normal", "--per-label", "2"]),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default=STAGES[0][0], choices=[s for s, _ in STAGES])
    ap.add_argument("--to", dest="stop", default=STAGES[-1][0], choices=[s for s, _ in STAGES])
    args = ap.parse_args()
    names = [s for s, _ in STAGES]
    for name, cmd in STAGES[names.index(args.start): names.index(args.stop) + 1]:
        print(f"\n===== {name}: {' '.join(cmd)}", flush=True)
        rc = subprocess.call([PY, *cmd], cwd=REPO_ROOT)
        if rc != 0:
            print(f"stage {name} failed with exit code {rc}")
            return rc
    print("\nreal pipeline finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
