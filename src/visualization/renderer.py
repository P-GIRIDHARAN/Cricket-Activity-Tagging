"""Overlay renderer: role-coloured boxes with track ID / role / confidence, plus an event HUD."""

from __future__ import annotations

import cv2
import numpy as np

from ..utils.labels import ACTIVITY_COLORS, ACTIVITY_DISPLAY, ROLE_CLASSES, ROLE_COLORS, ROLE_DISPLAY

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text_box(img, text, org, scale, color_bg, color_fg=(255, 255, 255), thick=1, pad=3):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    x, y = org
    cv2.rectangle(img, (x, y - th - base - 2 * pad), (x + tw + 2 * pad, y), color_bg, -1)
    cv2.putText(img, text, (x + pad, y - base - pad + 1), FONT, scale, color_fg, thick, cv2.LINE_AA)
    return tw + 2 * pad, th + base + 2 * pad


class Renderer:
    def __init__(self, cfg: dict):
        self.legend = bool(cfg.get("draw_legend", True))
        self.thick = int(cfg.get("box_thickness", 2))
        self.scale = float(cfg.get("font_scale", 0.5))

    def draw(self, frame: np.ndarray, frame_rec: dict, last_outcome: tuple[str, float] | None, fps: float) -> np.ndarray:
        img = frame.copy()
        h, w = img.shape[:2]
        s = self.scale * max(0.6, w / 1280)

        for d in frame_rec["detections"]:
            role = d["role_key"]
            color = ROLE_COLORS[role]
            x1, y1, x2, y2 = (int(round(v)) for v in d["bbox"])
            cv2.rectangle(img, (x1, y1), (x2, y2), color, self.thick)
            label = f"#{d['track_id']} {ROLE_DISPLAY[role]} {d['role_confidence']:.2f} | det {d['confidence']:.2f}"
            fg = (0, 0, 0) if sum(color) > 450 else (255, 255, 255)
            _text_box(img, label, (x1, max(y1, 14)), s * 0.8, color, fg)

        ev_key = frame_rec["event"]["label_key"]
        conf = frame_rec["event"]["confidence"]
        ev_color = ACTIVITY_COLORS[ev_key]
        is_target = ev_key in ("wide", "leg_bye", "boundary")

        # HUD banner
        bh = int(48 * max(0.8, w / 1280))
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, bh), (20, 20, 20), -1)
        img = cv2.addWeighted(overlay, 0.7, img, 0.3, 0)
        r = bh // 3
        cv2.circle(img, (bh // 2, bh // 2), r, ev_color, -1)
        if is_target:
            cv2.circle(img, (bh // 2, bh // 2), r + 3, (255, 255, 255), 2)
        title = f"ACTIVITY: {ACTIVITY_DISPLAY[ev_key].upper()}  {conf * 100:.0f}%"
        cv2.putText(img, title, (bh, int(bh * 0.65)), FONT, s * 1.4, ev_color if ev_key != "no_event" else (220, 220, 220), 2, cv2.LINE_AA)
        # confidence bar
        bx, bw_ = int(w * 0.55), int(w * 0.18)
        cv2.rectangle(img, (bx, bh // 3), (bx + bw_, 2 * bh // 3), (80, 80, 80), -1)
        cv2.rectangle(img, (bx, bh // 3), (bx + int(bw_ * conf), 2 * bh // 3), ev_color, -1)
        info = f"frame {frame_rec['frame_index']}  t={frame_rec['timestamp']:.2f}s"
        if last_outcome is not None:
            info = f"last outcome: {ACTIVITY_DISPLAY[last_outcome[0]]} ({last_outcome[1] * 100:.0f}%)   " + info
        cv2.putText(img, info, (int(w * 0.75), int(bh * 0.62)), FONT, s * 0.75, (230, 230, 230), 1, cv2.LINE_AA)

        # event border flash
        if is_target:
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), ev_color, max(4, w // 200))

        if self.legend:
            x, y = 8, h - 8
            for role in ROLE_CLASSES:
                dw, _ = _text_box(img, ROLE_DISPLAY[role], (x, y), s * 0.75, ROLE_COLORS[role],
                                  (0, 0, 0) if sum(ROLE_COLORS[role]) > 450 else (255, 255, 255))
                x += dw + 6
        return img
