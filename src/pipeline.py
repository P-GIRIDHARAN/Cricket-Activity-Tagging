"""End-to-end pipeline.

Pass 1 (perception, causal, per frame):
    scene-cut detection -> YOLO person detection -> ByteTrack -> pitch localisation
    -> role classification (appearance x geometry, per-track EMA, constrained assignment)
    -> perception cues + frame embeddings for the activity model
Pass 2 (activity, offline over the whole clip):
    sliding-window BiGRU classifier -> overlap-add -> smoothing -> hysteresis segmentation
Pass 3 (output):
    re-read the video, render overlays, write MP4 + JSON + CSV + summaries
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .activity_classification import (
    CUE_DIM, ActivityModel, CueExtractor, FrameEncoder, aggregate_cues, clip_prediction, decode, gather_windows,
    overlap_add, rule_based_probs, window_starts,
)
from .activity_classification.audio import audio_step_features
from .detection import PersonDetector
from .export import write_activity_summary, write_csv, write_detection_summary, write_json
from .role_classification import PitchEstimator, RoleAssigner, RoleClassifier
from .tracking import ByteTracker, SceneCutDetector
from .utils.boxes import clip_box
from .utils.config import resolve, select_device
from .utils.labels import ACTIVITY_CLASSES
from .utils.video import VideoWriter, iter_frames, probe
from .visualization import Renderer

LOG = logging.getLogger(__name__)


@dataclass
class Perception:
    meta: dict
    frames: list[dict]          # per-frame records (detections, roles, pitch, scene cut)
    cues: np.ndarray            # (N, CUE_DIM) per-frame cues
    visual: np.ndarray | None   # (S, VISUAL_DIM) per-step frame embeddings
    stride: int
    audio: np.ndarray | None = None   # (S, AUDIO_DIM)
    audio_present: bool = False


class CricketPipeline:
    def __init__(self, cfg: dict, weights_dir: str | Path | None = None, device: str | None = None,
                 load_activity: bool = True, need_visual: bool | None = None):
        self.cfg = cfg
        self.weights_dir = resolve(weights_dir or cfg.get("weights_dir", "weights"))
        self.device = select_device(device or cfg["detector"].get("device", "auto"))
        cfg["detector"]["device"] = self.device

        self.detector = PersonDetector(cfg["detector"], self.weights_dir)
        self.role_classifier = RoleClassifier.load(resolve(cfg["roles"]["weights"], self.weights_dir), self.device)
        from .role_classification.umpire_signal import UmpireSignalClassifier
        self.signal_classifier = UmpireSignalClassifier.load(
            resolve(cfg["roles"].get("signal_weights", "umpire_signal/signal_net.pt"), self.weights_dir), self.device)
        self.activity_model = ActivityModel.load(resolve(cfg["activity"]["weights"], self.weights_dir), self.device) if load_activity else None
        if load_activity and self.activity_model is None:
            LOG.warning("Activity model not found in %s; %s.", self.weights_dir,
                        "using the rule-based baseline" if cfg["activity"].get("use_rule_fallback", True) else "activity disabled")
        self.stride = self.activity_model.feature_stride if self.activity_model else int(cfg["activity"]["feature_stride"])
        if need_visual is None:
            need_visual = self.activity_model is not None
        self.encoder = FrameEncoder(self.device, pretrained=True) if need_visual else None
        self.renderer = Renderer(cfg.get("visualization", {}))

    # ------------------------------------------------------------------ pass 1
    def perceive(self, video_path: str | Path, show_progress: bool = True) -> Perception:
        meta_v = probe(video_path)
        meta = {"path": str(video_path), "fps": meta_v.fps, "width": meta_v.width, "height": meta_v.height, "num_frames": meta_v.num_frames}
        tcfg = self.cfg["tracker"]
        tracker = ByteTracker(tcfg, fps=meta_v.fps)
        sc_cfg = tcfg.get("scene_cut", {})
        cut_det = SceneCutDetector(sc_cfg.get("threshold", 0.45), sc_cfg.get("min_gap", 5)) if sc_cfg.get("enabled", True) else None
        rcfg = self.cfg["roles"]
        pitch = PitchEstimator(rcfg.get("pitch", {}), rcfg.get("striker_end", "top"))
        assigner = RoleAssigner(rcfg, self.role_classifier)
        cue_ex = CueExtractor(self.signal_classifier)

        frames, cues, vis_chunks, pending = [], [], [], []
        it = iter_frames(video_path)
        if show_progress:
            it = tqdm(it, total=meta_v.num_frames or None, desc=f"perception {Path(video_path).name}", unit="f")
        for idx, frame in it:
            h, w = frame.shape[:2]
            cut = bool(cut_det.update(frame)) if cut_det else False
            if cut:
                tracker.start_new_shot()
                assigner.reset()
                pitch.reset()
            dets = self.detector.detect(frame)
            tracks = tracker.update(dets)
            geo = pitch.update(frame)
            ids = [t.track_id for t in tracks]
            boxes = np.array([clip_box(t.xyxy, w, h) for t in tracks], dtype=np.float64).reshape(-1, 4)
            det_scores = [float(dets[t.det_index, 4]) if t.det_index >= 0 else t.score for t in tracks]
            roles = assigner.assign(frame, ids, boxes, geo)
            cues.append(cue_ex.update(frame, cut, ids, boxes, [r.role for r in roles], geo))
            frames.append({
                "frame_index": idx,
                "timestamp": idx / meta_v.fps,
                "scene_cut": cut,
                "pitch": geo.to_dict(),
                "detections": [
                    {
                        "track_id": int(tid),
                        "bbox": boxes[i].tolist(),
                        "role_key": roles[i].role,
                        "role_confidence": roles[i].confidence,
                        "det_confidence": det_scores[i],
                        "confidence": det_scores[i] * roles[i].confidence,
                    }
                    for i, tid in enumerate(ids)
                ],
            })
            if self.encoder is not None and idx % self.stride == 0:
                pending.append(frame)
                if len(pending) == 16:
                    vis_chunks.append(self.encoder.encode(pending))
                    pending = []
        if self.encoder is not None and pending:
            vis_chunks.append(self.encoder.encode(pending))
        meta["num_frames"] = len(frames)
        visual = np.concatenate(vis_chunks) if vis_chunks else None
        audio, present = (audio_step_features(video_path, meta_v.fps, len(frames), self.stride)
                          if self.encoder is not None else (None, False))
        meta["audio_present"] = present
        return Perception(meta, frames, np.asarray(cues, np.float32).reshape(-1, CUE_DIM), visual, self.stride, audio, present)

    # ------------------------------------------------------------------ pass 2
    def classify_activity(self, p: Perception) -> tuple[np.ndarray, np.ndarray, list, tuple[str, float], str]:
        n = len(p.frames)
        acfg = self.cfg["activity"]
        step_cues = aggregate_cues(p.cues, p.stride)
        if self.activity_model is not None and p.visual is not None:
            m = self.activity_model
            S = min(len(step_cues), len(p.visual), len(p.audio))
            vis, cue, aud = m.normalize(p.visual[:S], step_cues[:S], p.audio[:S])
            starts = window_starts(S, m.seq_len, int(acfg.get("window_step", 4)))
            wp, mod_w = m.predict_windows(gather_windows(vis, starts, m.seq_len), gather_windows(cue, starts, m.seq_len),
                                          gather_windows(aud, starts, m.seq_len), p.audio_present, return_weights=True)
            step_probs = overlap_add(wp, starts, m.seq_len, S)
            source = ("ActivityNet (visual + cues + audio, modality attention -> BiGRU); "
                      f"mean modality weights visual={mod_w[0]:.2f} cues={mod_w[1]:.2f} audio={mod_w[2]:.2f}"
                      + ("" if p.audio_present else " (no audio track)"))
        elif acfg.get("use_rule_fallback", True):
            step_probs = rule_based_probs(step_cues)
            source = "rule-based baseline (no trained activity model found)"
        else:
            step_probs = np.zeros((len(step_cues), len(ACTIVITY_CLASSES)), np.float32)
            step_probs[:, 0] = 1.0
            source = "disabled"
        labels, conf, segments = decode(step_probs, p.stride, n, acfg)
        return labels, conf, segments, clip_prediction(segments), source

    # ------------------------------------------------------------------ full run
    def run(self, video_path: str | Path, output_video: str | Path | None, output_json: str | Path | None,
            output_csv: str | Path | None, summary_dir: str | Path | None = None, show_progress: bool = True) -> dict:
        t0 = time.time()
        p = self.perceive(video_path, show_progress)
        labels, conf, segments, clip_pred, source = self.classify_activity(p)
        fps = p.meta["fps"]
        for i, rec in enumerate(p.frames):
            rec["event"] = {"label_key": ACTIVITY_CLASSES[int(labels[i])], "confidence": float(conf[i])}
        result = {
            "video": p.meta,
            "models": {
                "detector": self.detector.weights + ("" if self.detector.fine_tuned else " (COCO fallback)"),
                "roles": "RoleNet + pitch geometry" if self.role_classifier else "pitch geometry prior only",
                "activity": source,
            },
            "events": [s.to_dict(fps) for s in segments],
            "clip_prediction": clip_pred,
            "frames": p.frames,
        }
        if output_video:
            self.render(video_path, p.frames, segments, output_video, fps, show_progress)
        if output_json:
            write_json(output_json, result, self.cfg.get("export", {}).get("json_indent", 1))
        if output_csv:
            write_csv(output_csv, p.frames)
        if summary_dir:
            stem = Path(video_path).stem
            write_activity_summary(summary_dir, stem, result)
            write_detection_summary(summary_dir, stem, result)
        LOG.info("Processed %s (%d frames) in %.1fs; clip prediction: %s (%.2f)",
                 video_path, len(p.frames), time.time() - t0, clip_pred[0], clip_pred[1])
        return result

    def render(self, video_path, frames: list[dict], segments: list, output_video, fps: float, show_progress: bool = True) -> None:
        meta = probe(video_path)
        writer = VideoWriter(output_video, fps, (meta.width, meta.height),
                             self.cfg.get("visualization", {}).get("reencode_h264", True))
        ends = sorted((s.end_frame, s.label, s.confidence) for s in segments)
        last, k = None, 0
        it = iter_frames(video_path)
        if show_progress:
            it = tqdm(it, total=len(frames), desc="render", unit="f")
        for idx, frame in it:
            if idx >= len(frames):
                break
            while k < len(ends) and ends[k][0] < idx:
                last = (ends[k][1], ends[k][2])
                k += 1
            writer.write(self.renderer.draw(frame, frames[idx], last, fps))
        writer.close()
