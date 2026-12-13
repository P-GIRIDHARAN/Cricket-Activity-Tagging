"""Rule-based baseline (B0) over perception cues. Used when no trained activity model is available
and as the baseline the learned model is compared against in the evaluation."""

from __future__ import annotations

import numpy as np

from ..utils.labels import ACTIVITY_CLASSES
from .features import CUE_NAMES


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def rule_based_probs(step_cues: np.ndarray) -> np.ndarray:
    """(S, CUE_DIM) raw (unnormalised) cues -> (S, C) pseudo-probabilities."""
    c = {n: step_cues[:, i] for i, n in enumerate(CUE_NAMES)}
    wide = np.maximum(_sig((c["umpire_max_aspect"] - 0.85) / 0.08), _sig((c["umpire_arm_span"] - 0.6) / 0.06))
    run = np.minimum(np.abs(c["striker_velocity"]), np.abs(c["non_striker_velocity"]))
    opposite = (np.sign(c["striker_velocity"]) != np.sign(c["non_striker_velocity"])).astype(float)
    leg_bye = _sig((run - 0.25) / 0.08) * opposite
    boundary = _sig((np.abs(c["pan_dx"]) - 0.25) / 0.08) * _sig((c["grass_fraction"] - 0.5) / 0.1)
    if "signal_wide" in c:  # learned umpire-signal classifier: wide = arms horizontal, six = arms raised
        wide = np.maximum(wide, _sig((c["signal_wide"] - 0.6) / 0.08))
        boundary = np.maximum(boundary, _sig((c["signal_six"] - 0.6) / 0.08))
    scores = np.zeros((len(step_cues), len(ACTIVITY_CLASSES)), np.float32)
    scores[:, ACTIVITY_CLASSES.index("wide")] = wide
    scores[:, ACTIVITY_CLASSES.index("leg_bye")] = leg_bye
    scores[:, ACTIVITY_CLASSES.index("boundary")] = boundary
    # smooth the evidence over ~1 s so short spikes from noise do not trigger events
    k = 12
    kernel = np.ones(k) / k
    for j in range(scores.shape[1]):
        scores[:, j] = np.convolve(scores[:, j], kernel, mode="same")
    ev = scores.max(axis=1)
    scores[:, ACTIVITY_CLASSES.index("no_event")] = np.clip(1.0 - ev, 0.0, 1.0)
    return scores / np.maximum(scores.sum(axis=1, keepdims=True), 1e-6)
