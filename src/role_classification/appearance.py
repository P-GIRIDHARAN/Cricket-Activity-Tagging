"""Role classification network: person crop (MobileNetV3-Small, ImageNet-initialised) + pitch geometry.

The crop branch learns uniform cues (umpire's white/black kit and hat, batters' pads and helmet,
keeper's gloves and pads, fielding-team shirt colour). The geometry branch receives the 10-d
pitch-relative feature vector. Both are fused by an MLP head.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from ..utils.labels import ROLE_CLASSES
from .geometry import GEO_DIM

LOG = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_mobilenet_v3_small(pretrained: bool) -> tuple[nn.Module, int]:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = mobilenet_v3_small(weights=weights)
    return nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten()), 576


class RoleNet(nn.Module):
    def __init__(self, num_classes: int = len(ROLE_CLASSES), geo_dim: int = GEO_DIM, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone, feat_dim = build_mobilenet_v3_small(pretrained)
        self.geo = nn.Sequential(nn.Linear(geo_dim, 64), nn.ReLU(inplace=True), nn.Linear(64, 64), nn.ReLU(inplace=True))
        self.head = nn.Sequential(
            nn.Linear(feat_dim + 64, 256), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(256, num_classes)
        )

    def forward(self, crops: torch.Tensor, geo: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.backbone(crops), self.geo(geo)], dim=1))


def preprocess_crops(crops: list[np.ndarray], size_hw: tuple[int, int]) -> torch.Tensor:
    h, w = size_hw
    arr = np.empty((len(crops), 3, h, w), dtype=np.float32)
    for i, c in enumerate(crops):
        rgb = cv2.cvtColor(cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        arr[i] = ((rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
    return torch.from_numpy(arr)


class RoleClassifier:
    """Inference wrapper around a trained RoleNet checkpoint."""

    def __init__(self, model: RoleNet, crop_size: tuple[int, int], device: str):
        self.model = model.to(device).eval()
        self.crop_size = crop_size
        self.device = device

    @classmethod
    def load(cls, path: str | Path, device: str) -> "RoleClassifier | None":
        path = Path(path)
        if not path.exists():
            LOG.warning("Role classifier weights not found at %s; using pitch-geometry prior only.", path)
            return None
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if list(ckpt["classes"]) != ROLE_CLASSES:
            raise ValueError(f"Role checkpoint classes {ckpt['classes']} != {ROLE_CLASSES}")
        model = RoleNet(pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, tuple(ckpt["crop_size"]), device)

    @torch.no_grad()
    def predict(self, crops: list[np.ndarray], geo: np.ndarray, batch_size: int = 64) -> np.ndarray:
        if len(crops) == 0:
            return np.zeros((0, len(ROLE_CLASSES)), dtype=np.float32)
        out = []
        for s in range(0, len(crops), batch_size):
            x = preprocess_crops(crops[s:s + batch_size], self.crop_size).to(self.device)
            g = torch.from_numpy(np.asarray(geo[s:s + batch_size], dtype=np.float32)).to(self.device)
            out.append(torch.softmax(self.model(x, g), dim=1).cpu().numpy())
        return np.concatenate(out, axis=0)
