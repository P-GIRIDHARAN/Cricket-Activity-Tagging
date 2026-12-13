"""Temporal activity classifier with multimodal attention fusion.

    visual (576) ─► LayerNorm+Linear ─┐
    cues   (13)  ─► MLP              ─┼─► per-step modality attention (softmax over modalities,
    audio  (66)  ─► LayerNorm+MLP    ─┘    audio masked when absent) ─► fused (d)
                                                 └─► 2-layer BiGRU ─► attention + max pooling ─► MLP ─► 5 classes

The attention-weighted modality fusion follows the visual+audio attention fusion of
Multimodal-Action-Recognition-on-Cricket-Dataset (nandeeshib); here it is applied per time step and
followed by a temporal BiGRU, because delivery outcomes unfold over several seconds. The modality
weights are returned for interpretability (`return_weights=True`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..utils.labels import ACTIVITY_CLASSES


class ModalityAttentionFusion(nn.Module):
    def __init__(self, d: int, n_mod: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d * n_mod, d), nn.Tanh(), nn.Linear(d, n_mod))

    def forward(self, feats: list[torch.Tensor], mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """feats: n_mod tensors (B,T,d); mask: (B,T,n_mod) bool (True = modality available)."""
        stacked = torch.stack(feats, dim=2)                       # (B,T,M,d)
        logits = self.score(torch.cat(feats, dim=-1))             # (B,T,M)
        logits = logits.masked_fill(~mask, -1e4)
        w = torch.softmax(logits, dim=-1)
        return (w.unsqueeze(-1) * stacked).sum(dim=2), w


class ActivityNet(nn.Module):
    def __init__(self, visual_dim: int, cue_dim: int, audio_dim: int, num_classes: int = len(ACTIVITY_CLASSES),
                 hidden: int = 128, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        d = hidden
        self.vis_proj = nn.Sequential(nn.LayerNorm(visual_dim), nn.Linear(visual_dim, d), nn.GELU(), nn.Dropout(dropout))
        self.cue_proj = nn.Sequential(nn.Linear(cue_dim, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.aud_proj = nn.Sequential(nn.LayerNorm(audio_dim), nn.Linear(audio_dim, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d), nn.GELU())
        self.fusion = ModalityAttentionFusion(d, 3)
        self.gru = nn.GRU(d, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.attn = nn.Sequential(nn.Linear(2 * hidden, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, hidden), nn.GELU(), nn.Linear(hidden, num_classes))

    def forward(self, vis, cues, audio, mod_mask, return_weights: bool = False):
        """vis (B,T,Dv), cues (B,T,Dc), audio (B,T,Da), mod_mask (B,3) bool [visual, cues, audio]."""
        B, T = vis.shape[:2]
        mask = mod_mask[:, None, :].expand(B, T, 3)
        fused, w = self.fusion([self.vis_proj(vis), self.cue_proj(cues), self.aud_proj(audio)], mask)
        h, _ = self.gru(fused)
        a = torch.softmax(self.attn(h), dim=1)
        logits = self.head(torch.cat([(a * h).sum(dim=1), h.max(dim=1).values], dim=-1))
        return (logits, w) if return_weights else logits


class ActivityModel:
    """Checkpoint wrapper holding the network plus the feature normalisation statistics."""

    def __init__(self, net: ActivityNet, meta: dict, device: str):
        self.net = net.to(device).eval()
        self.meta = meta
        self.device = device
        self.stats = {k: np.asarray(meta[k], np.float32) for k in ("vis_mean", "vis_std", "cue_mean", "cue_std", "aud_mean", "aud_std")}
        self.seq_len = int(meta["seq_len"])
        self.feature_stride = int(meta["feature_stride"])
        self.classes = list(meta["classes"])

    @classmethod
    def load(cls, path: str | Path, device: str) -> "ActivityModel | None":
        path = Path(path)
        if not path.exists():
            return None
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        meta = ckpt["meta"]
        net = ActivityNet(meta["visual_dim"], meta["cue_dim"], meta["audio_dim"], len(meta["classes"]), meta["hidden"], meta["layers"], 0.0)
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, meta, device)

    def normalize(self, vis: np.ndarray, cues: np.ndarray, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = self.stats
        cues = cues[..., : self.meta["cue_dim"]]  # checkpoints trained before newer cues were appended
        return (vis - s["vis_mean"]) / s["vis_std"], (cues - s["cue_mean"]) / s["cue_std"], (audio - s["aud_mean"]) / s["aud_std"]

    @torch.no_grad()
    def predict_windows(self, vis: np.ndarray, cues: np.ndarray, audio: np.ndarray, audio_present: bool,
                        batch: int = 64, return_weights: bool = False):
        """Normalised windows (W,T,D*) -> probs (W,C) [, mean modality weights (3,)]."""
        out, ws = [], []
        for s in range(0, len(vis), batch):
            v = torch.from_numpy(vis[s:s + batch]).float().to(self.device)
            c = torch.from_numpy(cues[s:s + batch]).float().to(self.device)
            a = torch.from_numpy(audio[s:s + batch]).float().to(self.device)
            m = torch.tensor([[True, True, bool(audio_present)]] * len(v), device=self.device)
            logits, w = self.net(v, c, a, m, return_weights=True)
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
            ws.append(w.mean(dim=(0, 1)).cpu().numpy())
        probs = np.concatenate(out) if out else np.zeros((0, len(self.classes)), np.float32)
        if return_weights:
            return probs, (np.mean(ws, axis=0) if ws else np.zeros(3))
        return probs
