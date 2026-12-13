"""Per-frame inputs of the temporal activity model.

Two streams are computed for every `feature_stride`-th frame:
  * visual: 576-d global embedding of the whole frame from a frozen ImageNet MobileNetV3-Small
            (captures scene context: outfield vs. pitch, replay graphics, crowd, close-ups).
  * cues:   13-d perception cues derived from detection, tracking, roles and camera motion.
            These encode the cricket-specific evidence for each outcome:
              - wide      -> umpire arm-span (bbox aspect ratio jumps when arms are extended)
              - leg bye   -> striker and non-striker running along the pitch axis
              - boundary  -> fast camera pan, outfield (grass) dominating the frame, fielders chasing
              - cuts      -> replays / close-ups that follow an event
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn

from ..role_classification.appearance import IMAGENET_MEAN, IMAGENET_STD, build_mobilenet_v3_small
from ..role_classification.geometry import PitchGeometry

CUE_NAMES = [
    "scene_cut", "frame_motion", "pan_dx", "pan_dy", "num_persons", "grass_fraction", "pitch_found",
    "striker_present", "striker_velocity", "non_striker_velocity", "umpire_max_aspect", "others_speed",
    "umpire_arm_span", "signal_wide", "signal_six",
]


def arm_span(frame: np.ndarray, box: np.ndarray, other_boxes: np.ndarray, thr: float = 28.0) -> float:
    """Horizontal extent of limbs sticking out of a person box at shoulder height, in units of the
    box height (~0 arms down, ~1 both arms extended).

    Detectors often keep a person's box tight around the torso even when the arms are stretched
    out (the umpire's wide signal), so the box aspect alone is unreliable. This scans a band at
    shoulder height outward from both box edges and compares it with background rows just above
    the head: a column counts as "arm" if it differs from the background there. Columns covered by
    other people's boxes are ignored, and the run must be contiguous from the box edge.
    """
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    h = y2 - y1
    if h < 16:
        return 0.0
    b0, b1 = int(y1 + 0.10 * h), int(y1 + 0.34 * h)
    r1 = int(y1 - 0.04 * h)
    r0 = int(r1 - (b1 - b0))
    if r0 < 0 or b1 >= H or b1 <= b0:
        return 0.0
    reach = int(0.9 * h)
    blocked = np.zeros(W, bool)
    for ob in other_boxes:
        if ob[3] > b0 and ob[1] < b1:  # overlaps the band vertically
            blocked[max(0, int(ob[0])):min(W, int(ob[2]) + 1)] = True
    band = frame[b0:b1].astype(np.float32)
    ref = frame[r0:r1].astype(np.float32).mean(axis=0)

    def run(cols) -> int:
        n, gap = 0, 0
        for c in cols:
            if c < 0 or c >= W or blocked[c]:
                break
            diff = np.abs(band[:, c] - ref[c]).sum(axis=1).max()
            if diff > thr:
                n += 1 + gap
                gap = 0
            else:
                gap += 1
                if gap > 2:
                    break
        return n

    left = run(range(int(x1) - 1, int(x1) - reach, -1))
    right = run(range(int(x2) + 1, int(x2) + reach))
    return float(left + right) / h
CUE_DIM = len(CUE_NAMES)
VISUAL_DIM = 576


class FrameEncoder:
    """Frozen ImageNet MobileNetV3-Small global frame embedding."""

    def __init__(self, device: str, pretrained: bool = True, size: int = 224):
        backbone, _ = build_mobilenet_v3_small(pretrained)
        self.model: nn.Module = backbone.to(device).eval()
        self.device = device
        self.size = size

    @torch.no_grad()
    def encode(self, frames: list[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.zeros((0, VISUAL_DIM), dtype=np.float32)
        arr = np.empty((len(frames), 3, self.size, self.size), dtype=np.float32)
        for i, f in enumerate(frames):
            rgb = cv2.cvtColor(cv2.resize(f, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            arr[i] = ((rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
        return self.model(torch.from_numpy(arr).to(self.device)).cpu().numpy().astype(np.float32)


class CueExtractor:
    """Computes the 15-d cue vector for every frame from perception outputs.

    `signal_classifier` (optional UmpireSignalClassifier) scores umpire-role tracks and, in close-up
    shots, the dominant person (box taller than 45% of the frame) for the wide / six signals.
    """

    def __init__(self, signal_classifier=None) -> None:
        self.signal_classifier = signal_classifier
        self._prev_gray: np.ndarray | None = None
        self._prev_t: dict[int, float] = {}
        self._prev_foot: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_t.clear()
        self._prev_foot.clear()

    def update(
        self,
        frame: np.ndarray,
        scene_cut: bool,
        track_ids: list[int],
        boxes: np.ndarray,
        roles: list[str],
        geo: PitchGeometry,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, np.array([35, 40, 40], np.uint8), np.array([90, 255, 255], np.uint8))
        grass_frac = float((grass > 0).mean())

        if scene_cut:
            self.reset()
        motion, dx, dy = 0.0, 0.0, 0.0
        if self._prev_gray is not None:
            motion = float(np.abs(gray - self._prev_gray).mean() / 255.0)
            win = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
            (sx, sy), _ = cv2.phaseCorrelate(self._prev_gray, gray, win)
            dx, dy = float(np.clip(sx / gray.shape[1], -0.5, 0.5)), float(np.clip(sy / gray.shape[0], -0.5, 0.5))
        self._prev_gray = gray

        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        foot = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1) if len(boxes) else np.zeros((0, 2))
        L, u = geo.length, geo.axis
        t_vals = ((foot - geo.striker_end) @ u / L) if len(boxes) else np.zeros(0)

        striker_present, v_s, v_ns, ump_aspect, ump_span, other_speeds = 0.0, 0.0, 0.0, 0.0, 0.0, []
        new_t, new_foot = {}, {}
        for i, (tid, role) in enumerate(zip(track_ids, roles)):
            new_t[tid] = float(t_vals[i])
            new_foot[tid] = foot[i]
            vel = new_t[tid] - self._prev_t[tid] if tid in self._prev_t else 0.0
            if role == "striker":
                striker_present = 1.0
                v_s = vel
            elif role == "non_striker":
                v_ns = vel
            elif role == "umpire":
                bw, bh = boxes[i, 2] - boxes[i, 0], max(boxes[i, 3] - boxes[i, 1], 1e-6)
                ump_aspect = max(ump_aspect, bw / bh)
                others = np.delete(boxes, i, axis=0)
                ump_span = max(ump_span, arm_span(frame, boxes[i], others))
            elif role == "other" and tid in self._prev_foot:
                other_speeds.append(float(np.linalg.norm(foot[i] - self._prev_foot[tid]) / h))
        self._prev_t, self._prev_foot = new_t, new_foot

        sig_wide, sig_six = 0.0, 0.0
        if self.signal_classifier is not None and len(boxes):
            heights = boxes[:, 3] - boxes[:, 1]
            cand = [i for i, r in enumerate(roles) if r == "umpire"]
            big = int(np.argmax(heights))
            if heights[big] > 0.45 * h and big not in cand:
                cand.append(big)
            if cand:
                from ..role_classification.umpire_signal import SIGNAL_CLASSES, widened_crop
                pr = self.signal_classifier.predict([widened_crop(frame, boxes[i]) for i in cand])
                sig_wide = float(pr[:, SIGNAL_CLASSES.index("wide")].max())
                sig_six = float(pr[:, SIGNAL_CLASSES.index("six")].max())

        return np.array([
            1.0 if scene_cut else 0.0,
            motion * 10.0,
            dx * 10.0,
            dy * 10.0,
            len(track_ids) / 20.0,
            grass_frac,
            1.0 if geo.found else 0.0,
            striker_present,
            np.clip(v_s * 20.0, -3, 3),
            np.clip(v_ns * 20.0, -3, 3),
            ump_aspect,
            (np.mean(other_speeds) * 50.0) if other_speeds else 0.0,
            ump_span,
            sig_wide,
            sig_six,
        ], dtype=np.float32)


def aggregate_cues(cues: np.ndarray, stride: int) -> np.ndarray:
    """Pool per-frame cues (N, CUE_DIM) into per-step cues (ceil(N/stride), CUE_DIM).

    The scene-cut flag and umpire aspect are max-pooled (short spikes matter), the rest mean-pooled.
    """
    n = len(cues)
    steps = int(np.ceil(n / stride))
    out = np.zeros((steps, cues.shape[1]), dtype=np.float32)
    max_idx = [CUE_NAMES.index("scene_cut"), CUE_NAMES.index("umpire_max_aspect"), CUE_NAMES.index("umpire_arm_span"),
               CUE_NAMES.index("signal_wide"), CUE_NAMES.index("signal_six")]
    for s in range(steps):
        blk = cues[s * stride:(s + 1) * stride]
        out[s] = blk.mean(axis=0)
        out[s, max_idx] = blk[:, max_idx].max(axis=0)
    return out
