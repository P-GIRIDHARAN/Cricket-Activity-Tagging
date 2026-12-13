"""Umpire-signal classifier: MobileNetV3-Small (ImageNet) fine-tuned on real umpire-signal images.

Classes: no_signal, wide, six, no_ball, out.
  * wide   -> direct evidence for the Wide outcome (both arms horizontal)
  * six    -> direct evidence for a Boundary (both arms raised above the head)
  * no_ball / out are kept as distractors so that other arm-raising signals are not mistaken for
    wide/six.
Applied in the pipeline to umpire-role tracks and to close-up shots (one dominant person), because
broadcasts usually cut to the umpire when a signal is given. Its per-frame probabilities become cues
of the activity model.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .appearance import build_mobilenet_v3_small, preprocess_crops

LOG = logging.getLogger(__name__)
SIGNAL_CLASSES = ["no_signal", "wide", "six", "no_ball", "out"]
SIGNAL_SIZE = (224, 224)


def widened_crop(frame: np.ndarray, box) -> np.ndarray:
    """Person crop widened to >= 1.3x its height so that horizontally extended arms are included."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    cx, bh = (x1 + x2) / 2, y2 - y1
    half = max(x2 - x1, 1.3 * bh) / 2
    xa, xb = int(max(0, cx - half)), int(min(w_img, cx + half))
    ya, yb = int(max(0, y1 - 0.1 * bh)), int(min(h_img, y2))
    crop = frame[ya:yb, xa:xb]
    return crop if crop.size else np.zeros((8, 8, 3), np.uint8)


class SignalNet(nn.Module):
    def __init__(self, pretrained: bool = True, num_classes: int = len(SIGNAL_CLASSES)):
        super().__init__()
        self.backbone, d = build_mobilenet_v3_small(pretrained)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class UmpireSignalClassifier:
    def __init__(self, model: SignalNet, device: str):
        self.model = model.to(device).eval()
        self.device = device

    @classmethod
    def load(cls, path: str | Path, device: str) -> "UmpireSignalClassifier | None":
        path = Path(path)
        if not path.exists():
            LOG.warning("Umpire-signal weights not found at %s; signal cues disabled.", path)
            return None
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        m = SignalNet(pretrained=False, num_classes=len(ckpt["classes"]))
        m.load_state_dict(ckpt["state_dict"])
        return cls(m, device)

    @torch.no_grad()
    def predict(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, len(SIGNAL_CLASSES)), np.float32)
        x = preprocess_crops(crops, SIGNAL_SIZE).to(self.device)
        return torch.softmax(self.model(x), dim=1).cpu().numpy()
