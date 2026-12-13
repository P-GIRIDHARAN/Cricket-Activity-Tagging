"""Fine-tune a COCO-pretrained YOLO11 into a cricket person detector (two-stage transfer learning).

Stage 1: backbone frozen (`freeze` layers), only neck/head adapt to broadcast scale, small distant
         fielders and the green background.
Stage 2: all layers unfrozen at a lower LR, initialised from stage 1's best checkpoint.
The final best checkpoint is copied to weights/detector/best.pt and its validation metrics to
weights/detector/val_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401

from src.utils.config import REPO_ROOT, deep_update, load_yaml, parse_overrides, resolve, select_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train_detector.yaml")
    ap.add_argument("--override", nargs="*", default=[], help="key=value overrides, e.g. epochs=5 imgsz=640")
    args = ap.parse_args()
    cfg = deep_update(load_yaml(args.config), parse_overrides(args.override))

    from ultralytics import YOLO

    device = select_device(cfg.get("device", "auto"))
    yolo_device = "cpu" if device == "cpu" else (device.split(":")[-1] if device.startswith("cuda") else device)
    common = dict(
        data=str(resolve(cfg["data"])), imgsz=cfg["imgsz"], batch=cfg["batch"], patience=cfg["patience"],
        optimizer=cfg["optimizer"], cos_lr=cfg["cos_lr"], mosaic=cfg["mosaic"], close_mosaic=cfg["close_mosaic"],
        hsv_h=cfg["hsv_h"], fliplr=cfg["fliplr"], degrees=cfg["degrees"], scale=cfg["scale"], seed=cfg["seed"],
        workers=cfg["workers"], device=yolo_device, project=str(resolve(cfg["project"])), exist_ok=True,
        single_cls=True, plots=True, verbose=False,
    )
    model = YOLO(cfg["base_weights"])
    model.train(epochs=cfg["epochs"], lr0=cfg["lr0"], freeze=cfg["freeze"], name=f"{cfg['name']}_stage1", **common)
    best = Path(model.trainer.best)
    if int(cfg.get("unfreeze_epochs", 0)) > 0:
        model = YOLO(str(best))
        model.train(epochs=cfg["unfreeze_epochs"], lr0=cfg["lr0"] * 0.3, freeze=0, warmup_epochs=0,
                    name=f"{cfg['name']}_stage2", **common)
        best = Path(model.trainer.best)

    dst = resolve(cfg["export_to"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst)
    metrics = YOLO(str(dst)).val(data=common["data"], imgsz=cfg["imgsz"], split="val", device=yolo_device, verbose=False,
                                 project=common["project"], name=f"{cfg['name']}_val", exist_ok=True)
    summary = {"weights": str(dst.relative_to(REPO_ROOT)), "base_weights": cfg["base_weights"],
               "val_mAP50": float(metrics.box.map50), "val_mAP50_95": float(metrics.box.map),
               "val_precision": float(metrics.box.mp), "val_recall": float(metrics.box.mr)}
    with open(dst.parent / "val_metrics.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
