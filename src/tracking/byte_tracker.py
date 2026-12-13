"""ByteTrack (Zhang et al., ECCV 2022) re-implemented for this pipeline.

Differences from the reference implementation, motivated by cricket broadcast footage:
  * `reset()` is called on detected camera cuts, so a box in a new shot is never glued to a track
    from the previous shot (the main source of identity switches on broadcast video).
  * Each output track carries the index of the detection it was matched to in the current frame,
    so downstream modules (role classifier) can use the raw detection score and crop.
  * `track_buffer` is scaled by fps so "lost" tolerance is constant in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..utils.boxes import iou_matrix
from .kalman import KalmanFilterXYAH, xyah_to_xyxy, xyxy_to_xyah

TRACKED, LOST, REMOVED = 0, 1, 2


@dataclass
class Track:
    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    score: float
    start_frame: int
    last_frame: int
    state: int = TRACKED
    activated: bool = False
    hits: int = 1
    det_index: int = -1  # index into the current frame's detection array (-1 if not matched this frame)
    history: list = field(default_factory=list)

    @property
    def xyxy(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean)


def _assign(cost: np.ndarray, thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    rows, cols = linear_sum_assignment(cost)
    matches, um_r, um_c = [], set(range(cost.shape[0])), set(range(cost.shape[1]))
    for r, c in zip(rows, cols):
        if cost[r, c] <= thresh:
            matches.append((r, c))
            um_r.discard(r)
            um_c.discard(c)
    return matches, sorted(um_r), sorted(um_c)


class ByteTracker:
    def __init__(self, cfg: dict, fps: float = 30.0):
        self.high = float(cfg.get("track_high_thresh", 0.45))
        self.low = float(cfg.get("track_low_thresh", 0.1))
        self.new_thresh = float(cfg.get("new_track_thresh", 0.5))
        self.match_thresh = float(cfg.get("match_thresh", 0.8))
        self.second_thresh = float(cfg.get("second_match_thresh", 0.5))
        self.unconf_thresh = float(cfg.get("unconfirmed_match_thresh", 0.7))
        self.max_lost = max(1, int(round(cfg.get("track_buffer", 30) * fps / 30.0)))
        self.min_area = float(cfg.get("min_box_area", 0))
        self.kf = KalmanFilterXYAH()
        self.tracks: list[Track] = []
        self.frame_id = 0
        self._next_id = 1

    # ------------------------------------------------------------------ public API
    def reset(self) -> None:
        """Drop all tracks (called on camera cuts). IDs keep increasing so they stay unique per video."""
        self.tracks = []

    def update(self, dets: np.ndarray) -> list[Track]:
        """dets: (N,5) [x1,y1,x2,y2,score]. Returns active, confirmed tracks for this frame."""
        self.frame_id += 1
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
        for t in self.tracks:
            t.det_index = -1

        idx_all = np.arange(len(dets))
        high_mask = dets[:, 4] >= self.high
        low_mask = (dets[:, 4] >= self.low) & ~high_mask
        hi_idx, lo_idx = idx_all[high_mask], idx_all[low_mask]

        tracked = [t for t in self.tracks if t.state == TRACKED and t.activated]
        unconfirmed = [t for t in self.tracks if t.state == TRACKED and not t.activated]
        lost = [t for t in self.tracks if t.state == LOST]

        pool = tracked + lost
        for t in pool + unconfirmed:
            t.mean, t.cov = self.kf.predict(t.mean, t.cov)

        # 1st association: high-score detections vs tracked + lost tracks (IoU fused with score)
        cost = self._cost(pool, dets[hi_idx], fuse_score=True)
        matches, um_trk, um_det = _assign(cost, self.match_thresh)
        for ti, di in matches:
            self._update_track(pool[ti], dets[hi_idx[di]], int(hi_idx[di]))
        remaining_hi = hi_idx[um_det]

        # 2nd association: low-score detections vs still-unmatched *tracked* tracks
        r_tracks = [pool[i] for i in um_trk if pool[i].state == TRACKED]
        cost = self._cost(r_tracks, dets[lo_idx], fuse_score=False)
        matches, um_trk2, _ = _assign(cost, self.second_thresh)
        for ti, di in matches:
            self._update_track(r_tracks[ti], dets[lo_idx[di]], int(lo_idx[di]))
        for i in um_trk2:
            r_tracks[i].state = LOST
        # lost tracks that found nothing stay lost (handled below via age)

        # unconfirmed tracks (seen once) vs remaining high detections
        cost = self._cost(unconfirmed, dets[remaining_hi], fuse_score=True)
        matches, um_unc, um_det = _assign(cost, self.unconf_thresh)
        for ti, di in matches:
            t = unconfirmed[ti]
            self._update_track(t, dets[remaining_hi[di]], int(remaining_hi[di]))
            t.activated = True
        for i in um_unc:
            unconfirmed[i].state = REMOVED

        # new tracks
        for di in remaining_hi[um_det]:
            d = dets[di]
            if d[4] < self.new_thresh or (d[2] - d[0]) * (d[3] - d[1]) < self.min_area:
                continue
            mean, cov = self.kf.initiate(xyxy_to_xyah(d[:4]))
            t = Track(self._next_id, mean, cov, float(d[4]), self.frame_id, self.frame_id, det_index=int(di))
            t.activated = self.frame_id == 1  # first frame of a shot: confirm immediately
            self._next_id += 1
            self.tracks.append(t)

        # age out lost tracks
        for t in self.tracks:
            if t.state == LOST and self.frame_id - t.last_frame > self.max_lost:
                t.state = REMOVED
        self.tracks = [t for t in self.tracks if t.state != REMOVED]

        return [t for t in self.tracks if t.state == TRACKED and t.activated and t.last_frame == self.frame_id]

    def start_new_shot(self) -> None:
        """Reset after a scene cut and treat the next frame as the first frame of a shot."""
        self.reset()
        self.frame_id = 0

    # ------------------------------------------------------------------ internals
    def _cost(self, tracks: list[Track], dets: np.ndarray, fuse_score: bool) -> np.ndarray:
        if len(tracks) == 0 or len(dets) == 0:
            return np.zeros((len(tracks), len(dets)))
        tb = np.stack([t.xyxy for t in tracks])
        iou = iou_matrix(tb, dets[:, :4])
        if fuse_score:
            iou = iou * dets[None, :, 4]
        return 1.0 - iou

    def _update_track(self, t: Track, det: np.ndarray, det_index: int) -> None:
        t.mean, t.cov = self.kf.update(t.mean, t.cov, xyxy_to_xyah(det[:4]))
        t.score = float(det[4])
        t.last_frame = self.frame_id
        t.state = TRACKED
        t.hits += 1
        t.det_index = det_index
