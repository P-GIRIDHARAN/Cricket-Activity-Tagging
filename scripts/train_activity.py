"""Train the temporal activity classifier on cached features (scripts/extract_activity_features.py).

Each epoch samples fresh windows: `windows_per_event` temporally-jittered windows around every
labelled event (positives must contain >= min_event_overlap of the event) and
`background_windows_per_video` windows that do not overlap any event (no_event). Validation uses
deterministic windows (one centred per event + non-overlapping background windows). Features are
z-normalised with statistics from the TRAIN split only; the statistics are stored in the checkpoint.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import _bootstrap  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score

from src.activity_classification.dataset import (
    background_starts, deterministic_windows, event_window_range, label_index, load_features, slice_window,
)
from src.activity_classification.audio import AUDIO_DIM
from src.activity_classification.features import CUE_DIM, VISUAL_DIM
from src.activity_classification.model import ActivityNet
from src.utils.config import REPO_ROOT, deep_update, load_yaml, parse_overrides, resolve, seed_everything, select_device
from src.utils.labels import ACTIVITY_CLASSES


def build_batch(samples, feats, seq_len, stats, train, cfg, rng):
    vm, vs, cm, cs, am, as_ = stats
    V = np.stack([(slice_window(feats[v].visual, st, seq_len) - vm) / vs for v, st, _ in samples]).astype(np.float32)
    C = np.stack([(slice_window(feats[v].cues, st, seq_len) - cm) / cs for v, st, _ in samples]).astype(np.float32)
    A = np.stack([(slice_window(feats[v].audio, st, seq_len) - am) / as_ if feats[v].audio_present
                  else np.zeros((seq_len, AUDIO_DIM), np.float32) for v, st, _ in samples]).astype(np.float32)
    M = np.array([[True, True, feats[v].audio_present] for v, _, _ in samples])
    if train:
        V += rng.normal(0, cfg["feature_noise"], V.shape).astype(np.float32)
        C += rng.normal(0, cfg["feature_noise"], C.shape).astype(np.float32)
        A += rng.normal(0, cfg["feature_noise"], A.shape).astype(np.float32)
        drop = rng.random((len(samples), 1, CUE_DIM)) < cfg["cue_dropout"]
        C = np.where(drop, 0.0, C).astype(np.float32)
        # visual-stream dropout: with few training clips the 576-d frozen embedding is easy to
        # overfit; dropping it forces the model to also use the low-dimensional cue/audio evidence
        pv = cfg.get("visual_dropout", 0.5)
        for i in range(len(samples)):
            if rng.random() < pv:
                M[i, 0] = False
        # modality dropout: drop one whole stream per sample with prob p, keeping >= 1 stream
        p = cfg.get("modality_dropout", 0.2)
        for i in range(len(samples)):
            if rng.random() < p:
                avail = np.flatnonzero(M[i])
                if len(avail) > 1:
                    M[i, rng.choice(avail)] = False
    y = np.array([label_index(l) for _, _, l in samples])
    return torch.from_numpy(V), torch.from_numpy(C), torch.from_numpy(A), torch.from_numpy(M), torch.from_numpy(y)


def sample_epoch(feats, ids, cfg, rng):
    seq_len = cfg["seq_len"]
    out = []
    for vid in ids:
        v = feats[vid]
        for ev in v.events:
            cands = event_window_range(v, ev, seq_len, cfg["min_event_overlap"])
            if cands:
                # hard-example oversampling: e.g. {"noballs": 3} triples the windows drawn from no-ball clips
                # (the one-arm no-ball signal is the main confusion with Wide)
                rep = int(np.prod([f for k, f in (cfg.get("oversample") or {}).items() if k in vid] or [1]))
                for st in rng.choice(cands, size=cfg["windows_per_event"] * rep, replace=True):
                    out.append((vid, int(st), ev[0]))
        bg = background_starts(v, seq_len)
        if bg:
            for st in rng.choice(bg, size=cfg["background_windows_per_video"], replace=True):
                out.append((vid, int(st), "no_event"))
    rng.shuffle(out)
    return out


def predict(model, samples, feats, seq_len, stats, cfg, device, bs=128):
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(samples), bs):
            V, C, A, M, _ = build_batch(samples[s:s + bs], feats, seq_len, stats, False, cfg, None)
            preds.append(model(V.to(device), C.to(device), A.to(device), M.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(preds) if preds else np.zeros(0, int)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train_activity.yaml")
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()
    cfg = deep_update(load_yaml(args.config), parse_overrides(args.override))
    assert cfg["classes"] == ACTIVITY_CLASSES, "class list must match src/utils/labels.py"
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = select_device(cfg["device"])
    seq_len = cfg["seq_len"]

    with open(resolve(cfg["splits"])) as fh:
        splits = json.load(fh)
    fdir = resolve(cfg["features_dir"])
    feats = {v: load_features(fdir / f"{v}.npz") for v in splits["train"] + splits["val"]}
    strides = {f.stride for f in feats.values()}
    assert len(strides) == 1, f"inconsistent feature strides {strides}"
    stride = strides.pop()

    tr_vis = np.concatenate([feats[v].visual for v in splits["train"]])
    tr_cue = np.concatenate([feats[v].cues for v in splits["train"]])
    tr_aud = [feats[v].audio for v in splits["train"] if feats[v].audio_present]
    if tr_aud:
        tr_aud = np.concatenate(tr_aud)
        aud_stats = (tr_aud.mean(0), tr_aud.std(0) + 1e-4)
    else:
        aud_stats = (np.zeros(AUDIO_DIM, np.float32), np.ones(AUDIO_DIM, np.float32))
    print(f"train videos with audio: {sum(feats[v].audio_present for v in splits['train'])}/{len(splits['train'])}")
    stats = (tr_vis.mean(0), tr_vis.std(0) + 1e-4, tr_cue.mean(0), tr_cue.std(0) + 1e-4, *aud_stats)

    val_samples = [(v, st, lab) for v in splits["val"] for st, lab in deterministic_windows(feats[v], seq_len, cfg["min_event_overlap"])]
    print("val windows:", dict(Counter(l for _, _, l in val_samples)))

    model = ActivityNet(VISUAL_DIM, CUE_DIM, AUDIO_DIM, len(ACTIVITY_CLASSES), cfg["hidden"], cfg["layers"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])

    best_f1, best_state, bad, history = -1.0, None, 0, []
    for ep in range(cfg["epochs"]):
        samples = sample_epoch(feats, splits["train"], cfg, rng)
        counts = Counter(l for _, _, l in samples)
        # inverse-frequency weights over the classes PRESENT in this epoch; absent classes get weight 0
        # (otherwise label smoothing pushes probability mass onto classes the data never contains)
        present = [c for c in ACTIVITY_CLASSES if counts[c] > 0]
        w = torch.tensor([len(samples) / (len(present) * counts[c]) if counts[c] else 0.0 for c in ACTIVITY_CLASSES], dtype=torch.float32)
        crit = nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=cfg["label_smoothing"])
        model.train()
        tot = 0.0
        for s in range(0, len(samples), cfg["batch_size"]):
            V, C, A, M, y = build_batch(samples[s:s + cfg["batch_size"]], feats, seq_len, stats, True, cfg, rng)
            loss = crit(model(V.to(device), C.to(device), A.to(device), M.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(y)
        sched.step()
        yv = np.array([label_index(l) for _, _, l in val_samples])
        pv = predict(model, val_samples, feats, seq_len, stats, cfg, device)
        f1 = f1_score(yv, pv, average="macro", labels=sorted(set(yv))) if len(yv) else 0.0
        history.append({"epoch": ep + 1, "train_loss": tot / max(len(samples), 1), "val_macro_f1": float(f1)})
        print(f"epoch {ep + 1:3d}  loss {tot / max(len(samples), 1):.4f}  val macro-F1 {f1:.4f}")
        if f1 > best_f1:
            best_f1, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print("early stopping")
                break

    model.load_state_dict(best_state)
    yv = np.array([label_index(l) for _, _, l in val_samples])
    pv = predict(model, val_samples, feats, seq_len, stats, cfg, device)
    labels = list(range(len(ACTIVITY_CLASSES)))
    print(classification_report(yv, pv, labels=labels, target_names=ACTIVITY_CLASSES, zero_division=0))
    meta = {
        "classes": ACTIVITY_CLASSES, "seq_len": seq_len, "feature_stride": stride, "visual_dim": VISUAL_DIM,
        "cue_dim": CUE_DIM, "audio_dim": AUDIO_DIM, "hidden": cfg["hidden"], "layers": cfg["layers"],
        "vis_mean": stats[0].tolist(), "vis_std": stats[1].tolist(), "cue_mean": stats[2].tolist(), "cue_std": stats[3].tolist(),
        "aud_mean": stats[4].tolist(), "aud_std": stats[5].tolist(),
        "frame_encoder": "torchvision mobilenet_v3_small IMAGENET1K_V1 (frozen)", "val_macro_f1": float(best_f1),
    }
    dst = resolve(cfg["export_to"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "meta": meta, "config": cfg}, dst)
    with open(dst.parent / "val_metrics.json", "w") as fh:
        json.dump({"val_macro_f1": float(best_f1),
                   "report": classification_report(yv, pv, labels=labels, target_names=ACTIVITY_CLASSES, zero_division=0, output_dict=True),
                   "history": history}, fh, indent=2)
    print(f"saved {dst.relative_to(REPO_ROOT)} (val macro-F1 {best_f1:.4f})")


if __name__ == "__main__":
    main()
