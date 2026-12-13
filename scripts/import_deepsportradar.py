"""Import the DeepSportradar Cricket Bowl Release dataset as REAL broadcast ground truth for
detection, role classification and multi-object tracking.

Source: https://github.com/DeepSportradar/cricket-bowl-release-challenge
        Kaggle mirror: dzambrano/cricket-bowlrelease-dataset (CC BY-NC-ND 4.0; research use)

    kaggle datasets download -d dzambrano/cricket-bowlrelease-dataset -f data/<video>.json -p data/raw/deepsportradar
    kaggle datasets download -d dzambrano/cricket-bowlrelease-dataset -f videos/<video>.mp4 -p data/raw/deepsportradar
    kaggle datasets download -d dzambrano/cricket-bowlrelease-dataset -f data_split.csv -p data/raw/deepsportradar
    python scripts/import_deepsportradar.py

Each JSON gives, for every frame, all persons with a box, a PERSISTENT id and a role
(batsman / bowler / umpire / wicketkeeper / other). Mapping to this project's roles:

  * batsman -> striker. DeepSportradar labels only the FACING batter as "batsman" (one per frame);
    the non-striker is included in "other". Evaluation on this data therefore merges predicted
    non_striker into other (evaluate.py --merge-roles non_striker=other), and the "other" training
    crops contain the non-striker as label noise (about 1 crop in 6).
  * bowler, other -> other;  umpire -> umpire;  wicketkeeper -> wicketkeeper.

Because a batter can change role, a track is split into role segments that share one track_id.
Tracking metrics therefore still see one identity.

Outputs
  data/dsr/clips/<video>.mp4 + data/dsr/annotations/<video>.json
      a --clip-frames window per video, starting --lead frames before its first "is bowling"
      event, in the repository GT schema. Used for perception-only evaluation and demos; the
      dataset has no outcome labels.
  data/dsr/splits.json      the dataset's own train/test split (DSR's "test" -> test; one train
                            video -> val)
  data/dsr/roles/{split}.csv + crops
      role crops sampled every --crop-step frames over the WHOLE video, for train/val videos only,
      with geometry features, in the same format as the other role datasets.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from src.role_classification.geometry import GEO_DIM, PitchEstimator, geometric_features
from src.utils.boxes import crop
from src.utils.config import REPO_ROOT, load_yaml
from src.utils.video import probe

ROLE_MAP = {"bowler": "other", "other": "other", "umpire": "umpire", "wicketkeeper": "wicketkeeper"}
LICENSE = "CC BY-NC-ND 4.0 (DeepSportradar / Sportradar; research use, no redistribution of derivatives)"
URL = "https://github.com/DeepSportradar/cricket-bowl-release-challenge"


def foot(b):
    return np.array([(b[0] + b[2]) / 2, b[3]])


def frame_roles(persons, memory):
    """persons: list of dicts with id, role, box -> list of (id, role, bbox)."""
    out, bats = [], []
    wk = next((p for p in persons if p["role"] == "wicketkeeper"), None)
    for p in persons:
        if p["role"] == "batsman":
            bats.append(p)
        else:
            out.append((p["id"], ROLE_MAP.get(p["role"], "other"), p["box"][:4]))
    if len(bats) == 2 and wk is not None:
        d = [np.linalg.norm(foot(b["box"]) - foot(wk["box"])) for b in bats]
        s = int(np.argmin(d))
        memory[bats[s]["id"]], memory[bats[1 - s]["id"]] = "striker", "non_striker"
    elif len(bats) == 2 and not any(b["id"] in memory for b in bats):
        s = int(np.argmax([b["box"][3] - b["box"][1] for b in bats]))
        memory[bats[s]["id"]], memory[bats[1 - s]["id"]] = "striker", "non_striker"
    elif len(bats) == 2:
        known = next(b for b in bats if b["id"] in memory)
        other = bats[1] if known is bats[0] else bats[0]
        memory[other["id"]] = "non_striker" if memory[known["id"]] == "striker" else "striker"
    for b in bats:
        out.append((b["id"], memory.setdefault(b["id"], "striker"), b["box"][:4]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/deepsportradar")
    ap.add_argument("--out", default="data/dsr")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--clip-frames", type=int, default=500)
    ap.add_argument("--lead", type=int, default=25)
    ap.add_argument("--crop-step", type=int, default=25)
    ap.add_argument("--val-video", default="20221001_4139131_2overs")
    ap.add_argument("--det-step", type=int, default=40, help="frame step for the YOLO person-detection export")
    ap.add_argument("--detector-only", action="store_true", help="only (re)write data/dsr/detector")
    args = ap.parse_args()

    root, out = REPO_ROOT / args.root, REPO_ROOT / args.out
    split_csv = {r["video_name"]: r["set_name"] for r in csv.DictReader(open(root / "data_split.csv"))}
    cfg = load_yaml(args.config)
    splits = {"train": [], "val": [], "test": []}
    rows = defaultdict(list)
    geo_cols = [f"g{i}" for i in range(GEO_DIM)]
    for jp in sorted(root.glob("*.json")):
        vid = jp.stem
        vpath = root / f"{vid}.mp4"
        if not vpath.exists() or vid not in split_csv:
            continue
        split = "test" if split_csv[vid] == "test" else ("val" if vid == args.val_video else "train")
        d = json.load(open(jp))
        persons = {int(k): v for k, v in d["person"].items()}
        bowl = sorted(int(k) for k, v in d.get("event", {}).items() if any(e.get("event") == "is bowling" for e in v))
        meta = probe(vpath)
        start = max(0, (bowl[0] if bowl else 0) - args.lead)
        end = min(meta.num_frames, start + args.clip_frames)

        memory = {}
        roles_by_frame = {f: frame_roles(persons.get(f, []), memory) for f in range(0, meta.num_frames)}

        # ---- YOLO single-class person detection set (train / val videos only)
        if split != "test":
            cap = cv2.VideoCapture(str(vpath))
            for sub in ("images", "labels"):
                (out / "detector" / sub / split).mkdir(parents=True, exist_ok=True)
            for f in range(0, meta.num_frames, args.det_step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, img = cap.read()
                if not ok or f not in persons:
                    continue
                h, w = img.shape[:2]
                name = f"{vid}_f{f:05d}"
                cv2.imwrite(str(out / "detector" / "images" / split / f"{name}.jpg"), img)
                with open(out / "detector" / "labels" / split / f"{name}.txt", "w") as fh:
                    for _, _, (x1, y1, x2, y2) in roles_by_frame[f]:
                        fh.write(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
            cap.release()
        if args.detector_only:
            continue

        # ---- evaluation clip in the GT schema
        (out / "clips").mkdir(parents=True, exist_ok=True)
        (out / "annotations").mkdir(parents=True, exist_ok=True)
        clip = out / "clips" / f"dsr_{vid}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(vpath), "-vf",
                        f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS", "-an",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(clip)], check=True)
        cm = probe(clip)
        segs = defaultdict(list)  # (id, role) -> boxes
        for f in range(start, start + cm.num_frames):
            for pid, role, bb in roles_by_frame.get(f, []):
                segs[(pid, role)].append({"frame": f - start, "bbox": [round(float(v), 1) for v in bb]})
        ann = {"video_id": f"dsr_{vid}", "match_id": f"dsr_{vid.split('_')[1]}",
               "video_path": str(clip.relative_to(REPO_ROOT)).replace("\\", "/"),
               "fps": cm.fps, "width": cm.width, "height": cm.height, "num_frames": cm.num_frames,
               "source": {"url": URL, "license": LICENSE, "attribution": "DeepSportradar / Sportradar",
                          "source_frames": [start, start + cm.num_frames - 1], "dsr_split": split_csv[vid]},
               "activity_labels": False, "annotated_frames": "all", "events": [],
               "tracks": [{"track_id": int(pid), "role": role, "boxes": bx} for (pid, role), bx in segs.items()]}
        json.dump(ann, open(out / "annotations" / f"dsr_{vid}.json", "w"), indent=0)
        splits[split].append(f"dsr_{vid}")

        # ---- role crops over the whole video (train / val only)
        if split != "test":
            cap = cv2.VideoCapture(str(vpath))
            pe = PitchEstimator(cfg["roles"].get("pitch", {}), "top")
            (out / "roles" / split).mkdir(parents=True, exist_ok=True)
            for f in range(0, meta.num_frames, args.crop_step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, img = cap.read()
                labs = roles_by_frame.get(f, [])
                if not ok or not labs:
                    continue
                h, w = img.shape[:2]
                geo = pe.update(img)
                boxes = np.array([bb for _, _, bb in labs], dtype=np.float64)
                feats = geometric_features(boxes, geo, w, h)
                for (pid, role, bb), g in zip(labs, feats):
                    if bb[3] - bb[1] < 24:
                        continue
                    name = f"{vid}_f{f:05d}_id{pid}.jpg"
                    cv2.imwrite(str(out / "roles" / split / name), crop(img, bb, pad=0.25))
                    rows[split].append({"path": f"{split}/{name}", "role": role, "video_id": vid, "match_id": vid.split("_")[1],
                                        "frame": f, "track_id": pid, **{c: f"{v:.5f}" for c, v in zip(geo_cols, g)}})
            cap.release()
        n_ids = len({pid for (pid, _) in segs})
        print(f"{vid} [{split}] clip frames {start}-{start + cm.num_frames - 1}, {n_ids} GT identities; crops so far "
              f"{ {s: len(r) for s, r in rows.items()} }", flush=True)

    for s in ("train", "val", "test"):
        (out / "roles").mkdir(parents=True, exist_ok=True)
        with open(out / "roles" / f"{s}.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=["path", "role", "video_id", "match_id", "frame", "track_id"] + geo_cols)
            wr.writeheader()
            wr.writerows(rows[s])
    # merged real person-detection dataset (Roboflow + DeepSportradar) for scripts/train_detector.py
    with open(REPO_ROOT / "data" / "real_detector.yaml", "w") as fh:
        fh.write(f"path: {(REPO_ROOT / 'data').as_posix()}\n"
                 "train: [roboflow/detector/images/train, dsr/detector/images/train]\n"
                 "val: [roboflow/detector/images/val, dsr/detector/images/val]\nnames: {0: person}\n")
    if args.detector_only:
        print("detector export done")
        return
    json.dump({**splits, "matches": {}}, open(out / "splits.json", "w"), indent=1)
    print("splits:", {k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
