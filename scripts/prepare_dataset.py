"""Build training datasets from the per-video annotation JSONs and the split file.

Outputs
  data/processed/detector/   YOLO-format person-detection dataset (images/{split}, labels/{split}, data.yaml)
  data/processed/roles/      person crops (padded 25%) + {split}.csv with role label and the 10-d
                             pitch-geometry feature vector computed exactly as at inference time

Frames are sampled every --frame-step frames (consecutive broadcast frames are nearly identical;
dense sampling adds little information and inflates epochs).
"""

from __future__ import annotations

import argparse
import csv
import shutil

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import yaml
from tqdm import tqdm

from src.role_classification.geometry import GEO_DIM, PitchEstimator, geometric_features
from src.tracking.scene_cut import SceneCutDetector
from src.utils.annotations import load_annotation_dir, load_splits
from src.utils.boxes import crop
from src.utils.config import REPO_ROOT, load_yaml
from src.utils.video import iter_frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", default="data/annotations")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--frame-step", type=int, default=5)
    ap.add_argument("--role-frame-step", type=int, default=3)
    ap.add_argument("--min-box-height", type=int, default=10)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    anns = load_annotation_dir(REPO_ROOT / args.annotations)
    splits = load_splits(REPO_ROOT / args.splits)
    out = REPO_ROOT / args.out
    det_dir, role_dir = out / "detector", out / "roles"
    if args.clean:
        shutil.rmtree(det_dir, ignore_errors=True)
        shutil.rmtree(role_dir, ignore_errors=True)

    geo_cols = [f"g{i}" for i in range(GEO_DIM)]
    stats = {}
    for split, vids in splits.items():
        (det_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (det_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        (role_dir / split).mkdir(parents=True, exist_ok=True)
        rows, n_img, n_box = [], 0, 0
        for vid in tqdm(vids, desc=f"prepare {split}"):
            a = anns[vid]
            annotated = set(a.annotated_frames)
            pitch = PitchEstimator(cfg["roles"].get("pitch", {}), cfg["roles"].get("striker_end", "top"))
            cuts = SceneCutDetector()
            step = min(args.frame_step, args.role_frame_step)
            for fidx, frame in iter_frames(a.video_path, stride=step):
                if cuts.update(frame):
                    pitch.reset()
                geo = pitch.update(frame)
                if fidx not in annotated:
                    continue
                h, w = frame.shape[:2]
                boxes = [(tid, role, bb) for tid, role, bb, _ in a.frame_boxes.get(fidx, []) if bb[3] - bb[1] >= args.min_box_height]
                if fidx % args.frame_step == 0:
                    stem = f"{vid}_{fidx:06d}"
                    cv2.imwrite(str(det_dir / "images" / split / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    with open(det_dir / "labels" / split / f"{stem}.txt", "w") as fh:
                        for _, _, (x1, y1, x2, y2) in boxes:
                            fh.write(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
                    n_img += 1
                    n_box += len(boxes)
                if fidx % args.role_frame_step == 0 and boxes:
                    feats = geometric_features(np.array([b for _, _, b in boxes]), geo, w, h)
                    for (tid, role, bb), g in zip(boxes, feats):
                        name = f"{vid}_{fidx:06d}_{tid}.jpg"
                        rel = f"{split}/{name}"
                        cv2.imwrite(str(role_dir / rel), crop(frame, bb, pad=0.25), [cv2.IMWRITE_JPEG_QUALITY, 92])
                        rows.append({"path": rel, "role": role, "video_id": vid, "match_id": a.match_id, "frame": fidx,
                                     "track_id": tid, **{c: f"{v:.5f}" for c, v in zip(geo_cols, g)}})
        with open(role_dir / f"{split}.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=["path", "role", "video_id", "match_id", "frame", "track_id"] + geo_cols)
            wr.writeheader()
            wr.writerows(rows)
        stats[split] = {"images": n_img, "boxes": n_box, "role_crops": len(rows)}

    with open(det_dir / "data.yaml", "w") as fh:
        yaml.safe_dump({"path": str(det_dir.resolve()), "train": "images/train", "val": "images/val",
                        "test": "images/test", "names": {0: "person"}}, fh)
    for s, v in stats.items():
        print(f"{s:5s}: {v}")


if __name__ == "__main__":
    main()
