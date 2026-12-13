"""Sliding-window inference over a whole video and decoding into event segments.

Video (N frames) -> steps (S = ceil(N / feature_stride)) -> overlapping windows of `seq_len` steps
-> window probabilities -> per-step probabilities (triangular-weighted overlap-add)
-> temporal smoothing -> hysteresis segmentation -> per-frame label + confidence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..utils.labels import ACTIVITY_CLASSES

NO_EVENT = ACTIVITY_CLASSES.index("no_event")


@dataclass
class EventSegment:
    label: str
    start_frame: int
    end_frame: int
    confidence: float
    peak_confidence: float

    def to_dict(self, fps: float) -> dict:
        d = asdict(self)
        d["start_time"] = round(self.start_frame / fps, 3)
        d["end_time"] = round(self.end_frame / fps, 3)
        d["confidence"] = round(self.confidence, 4)
        d["peak_confidence"] = round(self.peak_confidence, 4)
        return d


def window_starts(n_steps: int, seq_len: int, step: int) -> list[int]:
    if n_steps <= seq_len:
        return [0]
    starts = list(range(0, n_steps - seq_len + 1, max(1, step)))
    if starts[-1] != n_steps - seq_len:
        starts.append(n_steps - seq_len)
    return starts


def gather_windows(arr: np.ndarray, starts: list[int], seq_len: int) -> np.ndarray:
    """(S,D) -> (W,seq_len,D), edge-padding when the video is shorter than a window."""
    if len(arr) < seq_len:
        arr = np.concatenate([arr, np.repeat(arr[-1:], seq_len - len(arr), axis=0)], axis=0)
    return np.stack([arr[s:s + seq_len] for s in starts]).astype(np.float32)


def overlap_add(win_probs: np.ndarray, starts: list[int], seq_len: int, n_steps: int) -> np.ndarray:
    C = win_probs.shape[1]
    acc = np.zeros((n_steps, C), np.float64)
    wsum = np.zeros((n_steps, 1), np.float64)
    tri = 1.0 - np.abs(np.linspace(-1, 1, seq_len)) * 0.9  # centre-weighted
    for p, s in zip(win_probs, starts):
        e = min(s + seq_len, n_steps)
        acc[s:e] += tri[: e - s, None] * p[None]
        wsum[s:e] += tri[: e - s, None]
    return (acc / np.maximum(wsum, 1e-9)).astype(np.float32)


def smooth(probs: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(probs) < 2:
        return probs
    kernel = np.ones(k) / k
    pad = k // 2
    padded = np.pad(probs, ((pad, k - 1 - pad), (0, 0)), mode="edge")
    out = np.stack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(probs.shape[1])], axis=1)
    return out / out.sum(axis=1, keepdims=True)


def decode(step_probs: np.ndarray, stride: int, num_frames: int, cfg: dict) -> tuple[np.ndarray, np.ndarray, list[EventSegment]]:
    """Return per-frame label indices, per-frame confidences and event segments."""
    k = max(1, int(cfg.get("smoothing_frames", 9)) // stride)
    P = smooth(step_probs, k)
    enter, exit_ = float(cfg.get("enter_threshold", 0.55)), float(cfg.get("exit_threshold", 0.4))
    min_steps = max(1, int(np.ceil(int(cfg.get("min_segment_frames", 12)) / stride)))
    ev = 1.0 - P[:, NO_EVENT]

    segments_steps: list[tuple[int, int]] = []
    s, active = 0, False
    for i, v in enumerate(ev):
        if not active and v >= enter:
            s, active = i, True
        elif active and v < exit_:
            segments_steps.append((s, i - 1))
            active = False
    if active:
        segments_steps.append((s, len(ev) - 1))

    S = len(P)
    step_label = np.full(S, NO_EVENT, np.int64)
    segments: list[EventSegment] = []
    for a, b in segments_steps:
        if b - a + 1 < min_steps:
            continue
        mean_ev = P[a:b + 1].mean(axis=0)
        mean_ev[NO_EVENT] = -1
        lab = int(np.argmax(mean_ev))
        step_label[a:b + 1] = lab
        segments.append(EventSegment(
            ACTIVITY_CLASSES[lab],
            int(a * stride),
            int(min((b + 1) * stride - 1, num_frames - 1)),
            float(P[a:b + 1, lab].mean()),
            float(P[a:b + 1, lab].max()),
        ))

    frame_step = np.minimum(np.arange(num_frames) // stride, S - 1)
    frame_label = step_label[frame_step]
    frame_conf = P[frame_step, frame_label]
    return frame_label, frame_conf.astype(np.float32), segments


def clip_prediction(segments: list[EventSegment]) -> tuple[str, float]:
    """Clip-level outcome: the target event (wide/leg bye/boundary) with the most evidence, falling
    back to the strongest helper class."""
    if not segments:
        return "no_event", 0.0
    def score(s: EventSegment) -> float:
        return s.confidence * (s.end_frame - s.start_frame + 1)
    targets = [s for s in segments if s.label in ("wide", "leg_bye", "boundary")]
    best = max(targets or segments, key=score)
    return best.label, best.confidence
