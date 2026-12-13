"""Hard camera-cut detection from HSV colour histograms.

Broadcast cricket cuts between the main end-on camera, close-ups, replays and boundary cameras.
Tracks cannot survive a cut, and the pitch geometry changes completely, so the pipeline resets the
tracker, the role smoother and the pitch estimator when a cut is detected. The cut flag is also an
input cue to the activity model (boundaries and wides are usually followed by a cut to a replay).
"""

from __future__ import annotations

import cv2
import numpy as np


class SceneCutDetector:
    def __init__(self, threshold: float = 0.45, min_gap: int = 5):
        self.threshold = threshold
        self.min_gap = min_gap
        self._prev_hist: np.ndarray | None = None
        self._since_cut = 10**9
        self.last_distance = 0.0

    @staticmethod
    def _hist(frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
        return cv2.normalize(h, h).flatten()

    def update(self, frame: np.ndarray) -> bool:
        """Return True if `frame` starts a new shot."""
        hist = self._hist(frame)
        self._since_cut += 1
        if self._prev_hist is None:
            self._prev_hist = hist
            self.last_distance = 0.0
            return False
        d = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        self._prev_hist = hist
        self.last_distance = d
        if d > self.threshold and self._since_cut >= self.min_gap:
            self._since_cut = 0
            return True
        return False
