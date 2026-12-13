"""Per-frame role assignment: fusion -> per-track temporal smoothing -> constrained assignment.

1. Fusion (log-linear):  log p = a * log p_appearance + b * log p_geometry   (renormalised)
2. Temporal smoothing:   per track ID, EMA of the fused log-probabilities, so a single occluded or
                         blurred frame cannot flip a role.
3. Constraints:          a broadcast frame contains at most one striker, one non-striker, one
                         wicketkeeper and two on-field umpires. Roles are assigned jointly with the
                         Hungarian algorithm over cost = -log p - stickiness * [role == previous role],
                         with "other" having unlimited capacity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..utils.boxes import crop
from ..utils.labels import ROLE_CLASSES
from .appearance import RoleClassifier
from .geometry import PitchGeometry, geometric_features, geometric_prior

EPS = 1e-6


@dataclass
class RoleResult:
    role: str
    confidence: float
    probs: np.ndarray


class RoleAssigner:
    def __init__(self, cfg: dict, classifier: RoleClassifier | None):
        self.classifier = classifier
        fusion = cfg.get("fusion", {})
        self.w_app = float(fusion.get("appearance_weight", 1.0))
        self.w_geo = float(fusion.get("geometry_weight", 0.6)) if classifier is not None else 1.0
        sm = cfg.get("smoothing", {})
        self.alpha = float(sm.get("ema_alpha", 0.25))
        self.stickiness = float(sm.get("stickiness", 0.35))
        caps = cfg.get("capacities", {})
        self.capacity = {r: int(caps.get(r, 1)) for r in ROLE_CLASSES if r != "other"}
        self._state: dict[int, np.ndarray] = {}   # track_id -> smoothed log-probs
        self._prev_role: dict[int, int] = {}

    def reset(self) -> None:
        self._state.clear()
        self._prev_role.clear()

    def assign(self, frame: np.ndarray, track_ids: list[int], boxes: np.ndarray, geo: PitchGeometry) -> list[RoleResult]:
        n = len(track_ids)
        if n == 0:
            return []
        h, w = frame.shape[:2]
        feats = geometric_features(boxes, geo, w, h)
        log_p = self.w_geo * np.log(geometric_prior(feats) + EPS)
        if self.classifier is not None:
            crops = [crop(frame, b, pad=0.1) for b in boxes]
            log_p = log_p + self.w_app * np.log(self.classifier.predict(crops, feats) + EPS)
        log_p = log_p - _logsumexp(log_p)

        smoothed = np.empty_like(log_p)
        for i, tid in enumerate(track_ids):
            prev = self._state.get(tid)
            s = log_p[i] if prev is None else (1 - self.alpha) * prev + self.alpha * log_p[i]
            s = s - _logsumexp(s[None])[0]
            self._state[tid] = s
            smoothed[i] = s
        probs = np.exp(smoothed)

        roles = self._constrained_assignment(track_ids, smoothed)
        out = []
        for i, tid in enumerate(track_ids):
            r = roles[i]
            self._prev_role[tid] = r
            out.append(RoleResult(ROLE_CLASSES[r], float(probs[i, r]), probs[i]))
        return out

    def _constrained_assignment(self, track_ids: list[int], log_p: np.ndarray) -> list[int]:
        n = len(track_ids)
        cols: list[int] = []
        for r, name in enumerate(ROLE_CLASSES):
            cols += [r] * (n if name == "other" else self.capacity.get(name, 1))
        cols_arr = np.array(cols)
        cost = -log_p[:, cols_arr]
        for i, tid in enumerate(track_ids):
            prev = self._prev_role.get(tid)
            if prev is not None:
                cost[i, cols_arr == prev] -= self.stickiness
        rows, cidx = linear_sum_assignment(cost)
        roles = [ROLE_CLASSES.index("other")] * n
        for r, c in zip(rows, cidx):
            roles[r] = int(cols_arr[c])
        return roles


def _logsumexp(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    return m + np.log(np.exp(x - m).sum(axis=1, keepdims=True))
