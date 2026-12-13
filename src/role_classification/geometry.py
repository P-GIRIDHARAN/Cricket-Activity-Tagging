"""Pitch localisation and pitch-relative geometric features for role classification.

The 22-yard pitch is the most reliable landmark in the standard end-on broadcast view: a tan/brown,
strongly elongated strip near the image centre. We segment it in HSV, take the most pitch-like
connected component, and express every person's *foot point* in pitch coordinates:

    t   = position along the pitch axis, 0 at the striker's end stumps, 1 at the bowler's end
    lat = signed lateral offset from the pitch centre line, in units of pitch length

Roles have characteristic pitch coordinates (striker t~0.05, keeper t<0, non-striker and bowler's
end umpire t~1, square-leg umpire t~0 with a large |lat|), which gives a strong prior that is
complementary to appearance (both batters look alike; keeper and fielders wear the same shirt).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

GEO_DIM = 10


@dataclass
class PitchGeometry:
    striker_end: np.ndarray  # (x, y) of the striker's-end stumps
    bowler_end: np.ndarray   # (x, y) of the bowler's-end stumps
    width: float             # pitch width in pixels (mean)
    found: bool = True

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.bowler_end - self.striker_end)) or 1.0

    @property
    def axis(self) -> np.ndarray:
        v = self.bowler_end - self.striker_end
        return v / (np.linalg.norm(v) + 1e-9)

    def to_dict(self) -> dict:
        return {
            "striker_end": [round(float(v), 1) for v in self.striker_end],
            "bowler_end": [round(float(v), 1) for v in self.bowler_end],
            "width": round(float(self.width), 1),
            "found": bool(self.found),
        }


def default_geometry(width: int, height: int, striker_end: str = "top") -> PitchGeometry:
    """Fallback geometry when the pitch is not segmented: the typical position of the pitch in the
    end-on broadcast/club views (centred, stumps at ~42% and ~80% of the frame height)."""
    top = np.array([0.5 * width, 0.42 * height])
    bottom = np.array([0.5 * width, 0.80 * height])
    s, b = (top, bottom) if striker_end == "top" else (bottom, top)
    return PitchGeometry(s, b, 0.06 * width, found=False)


class PitchEstimator:
    def __init__(self, cfg: dict, striker_end: str = "top"):
        self.low = np.array(cfg.get("hsv_low", [8, 25, 110]), dtype=np.uint8)
        self.high = np.array(cfg.get("hsv_high", [32, 170, 255]), dtype=np.uint8)
        self.min_area = float(cfg.get("min_area_frac", 0.004))
        self.max_area = float(cfg.get("max_area_frac", 0.25))
        self.min_elong = float(cfg.get("min_elongation", 2.0))
        self.ema = float(cfg.get("ema", 0.3))
        self.striker_end = striker_end
        self._state: PitchGeometry | None = None
        self._miss = 0

    def reset(self) -> None:
        self._state = None
        self._miss = 0

    def detect_raw(self, frame: np.ndarray) -> PitchGeometry | None:
        h, w = frame.shape[:2]
        scale = 320.0 / max(w, 1)
        small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.low, self.high)
        k = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        sh, sw = mask.shape
        best, best_score = None, 0.0
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            frac = area / float(sh * sw)
            if frac < self.min_area or frac > self.max_area:
                continue
            pts = np.column_stack(np.where(labels == i))[:, ::-1].astype(np.float32)
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
            long_side, short_side = max(rw, rh), max(min(rw, rh), 1.0)
            elong = long_side / short_side
            if elong < self.min_elong:
                continue
            # principal axis via PCA (robust to minAreaRect angle conventions)
            c = pts - pts.mean(0)
            evals, evecs = np.linalg.eigh(np.cov(c.T))
            axis = evecs[:, np.argmax(evals)]
            verticality = abs(axis[1])  # 1 = vertical in image
            if verticality < 0.75:
                continue
            centrality = 1.0 - abs(cx / sw - 0.5)
            fill = area / max(rw * rh, 1.0)
            score = frac * elong * verticality * centrality * fill
            if score > best_score:
                proj = c @ axis
                p_min = pts.mean(0) + axis * np.percentile(proj, 2)
                p_max = pts.mean(0) + axis * np.percentile(proj, 98)
                top, bottom = (p_min, p_max) if p_min[1] < p_max[1] else (p_max, p_min)
                best_score, best = score, (top / scale, bottom / scale, short_side / scale)
        if best is None:
            return None
        top, bottom, width = best
        s, b = (top, bottom) if self.striker_end == "top" else (bottom, top)
        return PitchGeometry(np.asarray(s, float), np.asarray(b, float), float(width), True)

    def update(self, frame: np.ndarray) -> PitchGeometry:
        raw = self.detect_raw(frame)
        h, w = frame.shape[:2]
        if raw is None:
            self._miss += 1
            if self._state is not None and self._miss <= 15:
                return self._state
            return default_geometry(w, h, self.striker_end)
        self._miss = 0
        if self._state is None or not self._state.found:
            self._state = raw
        else:
            a = self.ema
            self._state = PitchGeometry(
                (1 - a) * self._state.striker_end + a * raw.striker_end,
                (1 - a) * self._state.bowler_end + a * raw.bowler_end,
                (1 - a) * self._state.width + a * raw.width,
                True,
            )
        return self._state


def geometric_features(boxes: np.ndarray, geo: PitchGeometry, frame_w: int, frame_h: int) -> np.ndarray:
    """(N,4) boxes -> (N, GEO_DIM) pitch-relative features."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros((0, GEO_DIM), dtype=np.float32)
    foot = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
    L = geo.length
    u = geo.axis
    n = np.array([-u[1], u[0]])
    rel = foot - geo.striker_end
    t = rel @ u / L
    lat = rel @ n / L
    bh = boxes[:, 3] - boxes[:, 1]
    bw = boxes[:, 2] - boxes[:, 0]
    feats = np.stack([
        t,
        lat,
        np.abs(lat),
        bh / L,
        (boxes[:, 0] + boxes[:, 2]) / 2 / frame_w,
        boxes[:, 3] / frame_h,
        bh / frame_h,
        bw / np.maximum(bh, 1e-6),
        np.full(len(boxes), 1.0 if geo.found else 0.0),
        np.abs(lat) * L / max(geo.width, 1e-6) / 10.0,  # lateral offset in (pitch widths / 10)
    ], axis=1)
    return np.clip(feats, -5, 5).astype(np.float32)


def _gauss(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def geometric_prior(feats: np.ndarray) -> np.ndarray:
    """Hand-designed soft prior p(role | pitch position), order = ROLE_CLASSES.

    Values are calibrated loosely on the standard end-on view. When the pitch was not segmented, the
    features refer to the default (typical) pitch position and the prior is tempered
    (p ** 0.35, renormalised): still informative, but easily overruled by appearance.
    """
    if len(feats) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    t, lat, alat = feats[:, 0], feats[:, 1], feats[:, 2]
    striker = _gauss(t, 0.05, 0.08) * _gauss(alat, 0.0, 0.10)
    keeper = _gauss(t, -0.14, 0.08) * _gauss(alat, 0.0, 0.12)
    non_striker = _gauss(t, 0.97, 0.12) * _gauss(alat, 0.06, 0.12)
    umpire_bowler_end = _gauss(t, 1.10, 0.12) * _gauss(alat, 0.0, 0.10)
    umpire_square_leg = _gauss(t, 0.05, 0.15) * _gauss(alat, 0.9, 0.35)
    umpire = np.maximum(umpire_bowler_end, umpire_square_leg)
    on_pitch = np.maximum.reduce([striker, keeper, non_striker, umpire])
    other = 0.15 + 0.6 * (1.0 - on_pitch)
    prior = np.stack([striker, non_striker, umpire, keeper, other], axis=1) + 0.02
    prior = prior / prior.sum(axis=1, keepdims=True)
    tempered = prior ** 0.35
    tempered = tempered / tempered.sum(axis=1, keepdims=True)
    found = feats[:, 8:9] > 0.5
    return np.where(found, prior, tempered).astype(np.float32)
