"""Audio stream of the activity model.

Broadcast audio carries evidence that the picture often does not:
  * bat-on-ball "crack" (sharp broadband onset)  -> separates runs off the bat from leg byes / byes
  * crowd roar rising over several seconds         -> boundaries
  * umpire / fielder appeals                        -> deliveries hitting the pad (LBW appeals, leg byes)

Following the multimodal (visual + audio, attention-fused) design of
Multimodal-Action-Recognition-on-Cricket-Dataset (nandeeshib, GitHub), audio is a separate stream that
is fused with the visual and cue streams by a learned per-time-step modality attention (see
model.py). The original work uses a pretrained YAMNet embedding (TensorFlow); to keep the stack
PyTorch-only we compute 64-band log-mel energies plus loudness and onset strength per feature step,
and learn the audio encoder inside ActivityNet. Clips without an audio track get zeros and a mask.

Per step s (frames [s*stride, (s+1)*stride)):  64 log-mel means + RMS (dB) + max spectral flux = 66-d.
"""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 16000
N_FFT = 512
HOP = 160          # 10 ms
N_MELS = 64
AUDIO_DIM = N_MELS + 2


def decode_audio(path: str | Path, sr: int = SR) -> np.ndarray | None:
    """Mono float32 PCM at `sr` via ffmpeg, or None if the file has no audio / ffmpeg is missing."""
    if shutil.which("ffmpeg") is None:
        return None
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, OSError):
        return None
    if len(out) < 2 * N_FFT:
        return None
    return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0


@lru_cache(maxsize=4)
def mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 50.0, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sr / 2

    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb


def log_mel(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (log-mel [T, N_MELS], rms_db [T], spectral flux [T]) at HOP resolution."""
    n = 1 + max(0, (len(y) - N_FFT) // HOP)
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = y[idx] * np.hanning(N_FFT).astype(np.float32)[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = np.log(spec @ mel_filterbank().T + 1e-6)
    rms = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
    flux = np.r_[0.0, np.maximum(np.diff(np.sqrt(spec), axis=0), 0).sum(axis=1)]
    flux = flux / (np.median(flux) + 1e-6)
    return mel.astype(np.float32), rms.astype(np.float32), flux.astype(np.float32)


def audio_step_features(path: str | Path, fps: float, num_frames: int, stride: int) -> tuple[np.ndarray, bool]:
    """(S, AUDIO_DIM) features aligned with the visual/cue steps, and whether audio was present."""
    steps = int(np.ceil(num_frames / stride))
    out = np.zeros((steps, AUDIO_DIM), np.float32)
    y = decode_audio(path)
    if y is None:
        return out, False
    mel, rms, flux = log_mel(y)
    hops_per_s = SR / HOP
    for s in range(steps):
        a = int(s * stride / fps * hops_per_s)
        b = max(a + 1, int((s + 1) * stride / fps * hops_per_s))
        if a >= len(mel):
            out[s] = out[s - 1] if s else 0.0
            continue
        b = min(b, len(mel))
        out[s, :N_MELS] = mel[a:b].mean(axis=0)
        out[s, N_MELS] = rms[a:b].mean()
        out[s, N_MELS + 1] = np.log1p(flux[a:b].max())
    return out, True
