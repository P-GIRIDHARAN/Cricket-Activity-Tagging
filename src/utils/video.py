"""Video reading/writing helpers."""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

LOG = logging.getLogger(__name__)


@dataclass
class VideoMeta:
    path: str
    fps: float
    width: int
    height: int
    num_frames: int


def probe(path: str | Path) -> VideoMeta:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not np.isfinite(fps) or fps <= 1:
        fps = 25.0
    meta = VideoMeta(
        path=str(path),
        fps=float(fps),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        num_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    return meta


def iter_frames(path: str | Path, stride: int = 1, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame) for every `stride`-th frame."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    idx = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield idx, frame
            idx += 1
            if max_frames is not None and idx >= max_frames:
                break
    finally:
        cap.release()


class VideoWriter:
    """MP4 writer. Writes with OpenCV (mp4v) and optionally re-encodes to H.264 with ffmpeg so that
    the file plays in browsers and on GitHub."""

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int], reencode_h264: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.reencode = reencode_h264 and shutil.which("ffmpeg") is not None
        self._tmp = self.path.with_suffix(".tmp.mp4") if self.reencode else self.path
        self._writer = cv2.VideoWriter(str(self._tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Cannot open video writer for {self._tmp}")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()
        if self.reencode:
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(self._tmp),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "23",
                "-movflags", "+faststart", str(self.path),
            ]
            try:
                subprocess.run(cmd, check=True)
                self._tmp.unlink(missing_ok=True)
            except (subprocess.CalledProcessError, OSError) as exc:
                LOG.warning("ffmpeg re-encode failed (%s); keeping mp4v file", exc)
                self._tmp.replace(self.path)
