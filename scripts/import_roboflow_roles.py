"""Import the Roboflow Universe "Cricket Equipment Detection" dataset (khel, v1, Public Domain) as
REAL role-labelled person boxes for the detector, the role classifier and image-level evaluation.

Source: https://universe.roboflow.com/khel/cricket-equipment-detection-b2g0m/dataset/1
(the YOLOv8 export is also distributed in github.com/sainiking/khel_cricket_object_detection).

    unzip "Cricket Equipment Detection.v1i.yolov8.zip" -d data/raw/roboflow_cricket_equipment
    python scripts/import_roboflow_roles.py --striker-end bottom

Annotations are YOLO segmentation polygons; each polygon is converted to its tight bounding box.

Class mapping (12 dataset classes -> 5 roles; equipment classes are ignored):
    Batter -> striker, Non-Striker -> non_striker, Umpire -> umpire, Wicket Keeper -> wicketkeeper,
    Bowler / Fielder -> other.  (Bails, Batting Pads, Boundary Line, Helmet, Stumps, Stumps Mic: ignored)

Splitting: the export has 72 source frames x 3 Roboflow augmentations, cut from a few camera
recordings (file prefix before "_frame_"). Splits are made per RECORDING, so augmented copies and
neighbouring frames of one recording never cross splits. Only the original (first) copy of each
source frame is kept in val/test.

The footage is filmed from behind the wicketkeeper (striker at the bottom of the image), hence
--striker-end bottom for the pitch-geometry features.

Outputs (under --out, default data/roboflow):
    detector/{images,labels}/{train,val,test} + data.yaml   single-class person YOLO dataset
    roles/{train,val,test}/*.jpg + {split}.csv               crops + geometry features (as prepare_dataset.py)
    gt_{split}.json                                          image-level role boxes for scripts/evaluate_images.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import yaml

from src.role_classification.geometry import GEO_DIM, PitchEstimator, geometric_features
from src.utils.boxes import crop
from src.utils.config import REPO_ROOT, load_yaml

ROLE_MAP = {"Batter": "striker", "Non-Striker": "non_striker", "Umpire": "umpire", "Wicket Keeper": "wicketkeeper",
            "Bowler": "other", "Fielder": "other"}


def recording_of(name: str) -> str:
    return re.split(r"_frame_", name)[0]


def source_of(name: str) -> str:
    return re.split(r"\.rf\.", name)[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/roboflow_cricket_equipment")
    ap.add_argument("--out", default="data/roboflow")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--striker-end", default="bottom", choices=["top", "bottom"])
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.6, 0.2, 0.2])
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    root, out = REPO_ROOT / args.root, REPO_ROOT / args.out
    names = yaml.safe_load(open(root / "data.yaml"))["names"]
    images = sorted((root / "train" / "images").glob("*.jpg"))
    recs = defaultdict(list)
    for p in images:
        recs[recording_of(p.name)].append(p)

    # grouped split by recording, balancing the number of source frames
    rng = np.random.default_rng(args.seed)
    order = list(recs)
    rng.shuffle(order)
    total = sum(len({source_of(p.name) for p in recs[r]}) for r in order)
    split_of, acc = {}, 0
    for r in order:
        n = len({source_of(p.name) for p in recs[r]})
        frac = acc / total
        split_of[r] = "train" if frac < args.ratios[0] else ("val" if frac < args.ratios[0] + args.ratios[1] else "test")
        acc += n
    for s in ("val", "test"):  # make sure every split has at least one recording
        if s not in split_of.values():
            split_of[order[-1 if s == "test" else -2]] = s

    shutil.rmtree(out, ignore_errors=True)
    cfg = load_yaml(args.config)
    geo_cols = [f"g{i}" for i in range(GEO_DIM)]
    rows = defaultdict(list)
    gt = defaultdict(list)
    seen_src = set()
    counts = defaultdict(lambda: defaultdict(int))
    for r, paths in recs.items():
        split = split_of[r]
        for p in paths:
            src = source_of(p.name)
            if split != "train":
                if src in seen_src:
                    continue  # keep one copy of each source frame in val/test
                seen_src.add(src)
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            boxes = []
            for line in open(root / "train" / "labels" / (p.stem + ".txt")):
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = names[int(parts[0])]
                if cls not in ROLE_MAP:
                    continue
                vals = [float(v) for v in parts[1:]]
                if len(vals) == 4:  # YOLO box: cx cy w h
                    cx, cy, bw, bh = vals
                    bb = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                else:               # YOLO segmentation polygon: x1 y1 x2 y2 ... -> tight bounding box
                    xs, ys = np.array(vals[0::2]) * w, np.array(vals[1::2]) * h
                    bb = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
                if bb[2] - bb[0] < 2 or bb[3] - bb[1] < 4:
                    continue
                boxes.append((ROLE_MAP[cls], bb))
            for sub in ("images", "labels"):
                (out / "detector" / sub / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out / "detector" / "images" / split / p.name)
            with open(out / "detector" / "labels" / split / (p.stem + ".txt"), "w") as fh:
                for _, (x1, y1, x2, y2) in boxes:
                    fh.write(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
            gt[split].append({"image": str((out / "detector" / "images" / split / p.name).relative_to(REPO_ROOT)).replace("\\", "/"),
                              "recording": r, "boxes": [{"role": ro, "bbox": [round(v, 1) for v in bb]} for ro, bb in boxes]})
            if not boxes:
                continue
            geo = PitchEstimator(cfg["roles"].get("pitch", {}), args.striker_end).update(img)
            feats = geometric_features(np.array([b for _, b in boxes]), geo, w, h)
            (out / "roles" / split).mkdir(parents=True, exist_ok=True)
            for k, ((role, bb), g) in enumerate(zip(boxes, feats)):
                name = f"{p.stem}_{k}.jpg"
                cv2.imwrite(str(out / "roles" / split / name), crop(img, bb, pad=0.25))
                rows[split].append({"path": f"{split}/{name}", "role": role, "video_id": src, "match_id": r, "frame": 0,
                                    "track_id": k, **{c: f"{v:.5f}" for c, v in zip(geo_cols, g)}})
                counts[split][role] += 1

    for split in ("train", "val", "test"):
        (out / "roles").mkdir(parents=True, exist_ok=True)
        with open(out / "roles" / f"{split}.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=["path", "role", "video_id", "match_id", "frame", "track_id"] + geo_cols)
            wr.writeheader()
            wr.writerows(rows[split])
        with open(out / f"gt_{split}.json", "w", encoding="utf-8") as fh:
            json.dump({"striker_end": args.striker_end, "images": gt[split]}, fh, indent=1)
    with open(out / "detector" / "data.yaml", "w") as fh:
        yaml.safe_dump({"path": str((out / "detector").resolve()), "train": "images/train", "val": "images/val",
                        "test": "images/test", "names": {0: "person"}}, fh)
    for s in ("train", "val", "test"):
        recs_s = sorted(r for r, sp in split_of.items() if sp == s)
        print(f"{s:5s}: {len(gt[s])} images from {len(recs_s)} recordings; role boxes {dict(counts[s])}")


if __name__ == "__main__":
    main()
