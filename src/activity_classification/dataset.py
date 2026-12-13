"""Window sampling over cached per-video features (shared by training and evaluation)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils.labels import ACTIVITY_CLASSES


@dataclass
class VideoFeatures:
    video_id: str
    visual: np.ndarray      # (S, Dv)
    cues: np.ndarray        # (S, Dc) step-aggregated cues
    stride: int
    num_frames: int
    events: list[tuple[str, int, int]]  # (label, start_step, end_step) inclusive
    audio: np.ndarray | None = None  # (S, AUDIO_DIM)
    audio_present: bool = False

    @property
    def n_steps(self) -> int:
        return min(len(self.visual), len(self.cues))


def load_features(path: str | Path) -> VideoFeatures:
    from .audio import AUDIO_DIM

    d = np.load(path, allow_pickle=False)
    stride = int(d["stride"])
    ev = []
    for lab, s, e in zip(d["event_labels"].tolist(), d["event_starts"].tolist(), d["event_ends"].tolist()):
        ev.append((str(lab), int(s) // stride, int(e) // stride))
    S = min(len(d["visual"]), len(d["step_cues"]))
    if "audio" in d.files:
        audio = d["audio"].astype(np.float32)[:S]
        present = bool(d["audio_present"])
    else:
        audio, present = np.zeros((S, AUDIO_DIM), np.float32), False
    if len(audio) < S:
        audio = np.concatenate([audio, np.zeros((S - len(audio), audio.shape[1]), np.float32)])
    from .features import CUE_DIM
    cues = d["step_cues"].astype(np.float32)[:S]
    if cues.shape[1] < CUE_DIM:  # cached before newer cues were appended: missing cues are 0
        cues = np.pad(cues, ((0, 0), (0, CUE_DIM - cues.shape[1])))
    return VideoFeatures(str(d["video_id"]), d["visual"].astype(np.float32)[:S], cues,
                         stride, int(d["num_frames"]), ev, audio, present)


def _overlap(a0, a1, b0, b1) -> int:
    return max(0, min(a1, b1) - max(a0, b0) + 1)


def event_window_range(v: VideoFeatures, ev: tuple[str, int, int], seq_len: int, min_overlap: float) -> list[int]:
    """All window starts whose overlap with the event is >= min_overlap * min(event_len, seq_len)."""
    _, s, e = ev
    need = max(1, int(np.ceil(min_overlap * min(e - s + 1, seq_len))))
    last = max(0, v.n_steps - seq_len)
    return [st for st in range(0, last + 1) if _overlap(st, st + seq_len - 1, s, e) >= need]


def background_starts(v: VideoFeatures, seq_len: int, max_overlap_frac: float = 0.1) -> list[int]:
    last = max(0, v.n_steps - seq_len)
    out = []
    for st in range(0, last + 1):
        ov = sum(_overlap(st, st + seq_len - 1, s, e) for _, s, e in v.events)
        if ov <= max_overlap_frac * seq_len:
            out.append(st)
    return out


def deterministic_windows(v: VideoFeatures, seq_len: int, min_overlap: float) -> list[tuple[int, str]]:
    """Evaluation windows: one centred on each event, plus non-overlapping background windows."""
    out = []
    for ev in v.events:
        cands = event_window_range(v, ev, seq_len, min_overlap)
        if cands:
            centre = (ev[1] + ev[2]) / 2 - seq_len / 2
            out.append((min(cands, key=lambda st: abs(st - centre)), ev[0]))
    bg = background_starts(v, seq_len)
    taken = -10**9
    for st in bg:
        if st - taken >= seq_len:
            out.append((st, "no_event"))
            taken = st
    return out


def slice_window(arr: np.ndarray, start: int, seq_len: int) -> np.ndarray:
    w = arr[start:start + seq_len]
    if len(w) < seq_len:
        w = np.concatenate([w, np.repeat(w[-1:], seq_len - len(w), axis=0)], axis=0)
    return w


def label_index(label: str) -> int:
    return ACTIVITY_CLASSES.index(label)
