"""Person detector: a YOLO11 model fine-tuned on cricket frames (single class "person").

Role is *not* predicted by the detector; it is assigned downstream by the role classifier, which
combines appearance with pitch geometry and temporal smoothing. Keeping the detector class-agnostic
lets it use every annotated person box for training (roles are very imbalanced: one striker vs. up
to nine "other" people per frame).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..utils.config import resolve, select_device

LOG = logging.getLogger(__name__)


class PersonDetector:
    def __init__(self, cfg: dict, weights_dir: str | Path):
        from ultralytics import YOLO

        weights = resolve(cfg["weights"], weights_dir)
        self.fine_tuned = weights.exists()
        if not self.fine_tuned:
            LOG.warning(
                "Fine-tuned detector weights not found at %s; falling back to COCO-pretrained %s. "
                "Run scripts/train_detector.py or scripts/fetch_weights.py for the cricket model.",
                weights, cfg["fallback_weights"],
            )
            weights = cfg["fallback_weights"]
        self.weights = str(weights)
        self.model = YOLO(self.weights)
        self.device = select_device(cfg.get("device", "auto"))
        self.conf = float(cfg.get("conf", 0.15))
        self.iou = float(cfg.get("iou", 0.6))
        self.imgsz = int(cfg.get("imgsz", 960))
        self.classes = list(cfg.get("person_class_ids", [0]))
        self.min_h_frac = float(cfg.get("min_box_height_frac", 0.0))

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return an (N, 5) float array of [x1, y1, x2, y2, score]."""
        res = self.model.predict(
            frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz, classes=self.classes,
            device=self.device, verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 5), dtype=np.float32)
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        dets = np.concatenate([xyxy, conf[:, None]], axis=1).astype(np.float32)
        if self.min_h_frac > 0:
            h = frame.shape[0]
            dets = dets[(dets[:, 3] - dets[:, 1]) >= self.min_h_frac * h]
        return dets
