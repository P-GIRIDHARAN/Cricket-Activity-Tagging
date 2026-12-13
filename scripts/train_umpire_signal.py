"""Train the umpire-signal classifier on two public real-image datasets.

    kaggle datasets download -d sudarshan24byte/cricket-umpire-signal-dataset -p data/raw/cricket-umpire-signal-dataset --unzip
    kaggle datasets download -d warcoder/cricket-umpires-action-classification -p data/raw/cricket-umpires-action-classification --unzip
    python scripts/train_umpire_signal.py

* "Cricket Umpire Signal Dataset" (sudarshan24byte, MIT): folders noball / out / six / wide.
* "Cricket Umpires Action Classification" (warcoder, CC0; a re-packaging of the SNOW umpire-pose
  dataset of Ravi et al. 2018): file prefixes no_action / no_ball / out / sixes / wide.

The two sources may contain the same images, so the original splits are ignored: all images are
de-duplicated into groups by 64-bit dHash (Hamming <= 6, also mirror-invariant), and a grouped
70/15/15 split is drawn, so no near-duplicate image appears in two splits.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.role_classification.appearance import preprocess_crops
from src.role_classification.umpire_signal import SIGNAL_CLASSES, SIGNAL_SIZE, SignalNet
from src.utils.config import REPO_ROOT, resolve, seed_everything, select_device

FOLDER_MAP = {"noball": "no_ball", "out": "out", "six": "six", "wide": "wide"}
PREFIX_MAP = {"no_action": "no_signal", "no_ball": "no_ball", "out": "out", "sixes": "six", "wide": "wide"}


def collect(sig_root: Path, snow_root: Path) -> list[tuple[Path, str, str]]:
    items = []
    for p in sorted(sig_root.glob("*/*/*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.parent.name.lower() in FOLDER_MAP:
            items.append((p, FOLDER_MAP[p.parent.name.lower()], "umpire-signal-dataset"))
    for p in sorted(snow_root.glob("umpire/*/*")):
        m = re.match(r"(no_action|no_ball|out|sixes|wide)_", p.name)
        if m and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            items.append((p, PREFIX_MAP[m.group(1)], "snow"))
    return items


def dhash(img: np.ndarray) -> list[int]:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    out = []
    for a in (g, g[:, ::-1]):
        bits = (a[:, 1:] > a[:, :-1]).flatten()
        out.append(int(sum(1 << k for k, b in enumerate(bits) if b)))
    return out


class SignalImages(Dataset):
    def __init__(self, items, train: bool):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, lab, _ = self.items[i]
        img = cv2.imread(str(p))
        if img is None:
            img = np.zeros((224, 224, 3), np.uint8)
        if self.train:
            h, w = img.shape[:2]
            s = np.random.uniform(0.7, 1.0)
            ch, cw = int(h * s), int(w * np.clip(s * np.random.uniform(0.85, 1.15), 0.5, 1.0))
            y0, x0 = np.random.randint(0, h - ch + 1), np.random.randint(0, w - cw + 1)
            img = img[y0:y0 + ch, x0:x0 + cw]
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            img = np.clip(img.astype(np.float32) * np.random.uniform(0.75, 1.25) + np.random.uniform(-20, 20), 0, 255).astype(np.uint8)
            if np.random.rand() < 0.3:  # simulate small, blurry umpires in wide shots
                f = np.random.uniform(0.15, 0.4)
                small = cv2.resize(img, (max(8, int(img.shape[1] * f)), max(8, int(img.shape[0] * f))))
                img = cv2.resize(small, (img.shape[1], img.shape[0]))
        x = preprocess_crops([np.ascontiguousarray(img)], SIGNAL_SIZE)[0]
        return x, SIGNAL_CLASSES.index(lab)


def run_eval(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(model(x.to(device)).argmax(1).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signal-root", default="data/raw/cricket-umpire-signal-dataset")
    ap.add_argument("--snow-root", default="data/raw/cricket-umpires-action-classification")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--export-to", default="weights/umpire_signal/signal_net.pt")
    args = ap.parse_args()
    seed_everything(args.seed)
    device = select_device(args.device)

    items = collect(REPO_ROOT / args.signal_root, REPO_ROOT / args.snow_root)
    hashes = []
    for p, _, _ in items:
        img = cv2.imread(str(p))
        hashes.append(dhash(img) if img is not None else [0, 0])
    # union-find de-duplication groups
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    H = np.array([h[0] for h in hashes], dtype=np.uint64)
    Hm = np.array([h[1] for h in hashes], dtype=np.uint64)
    for i in range(len(items)):
        for other in (H, Hm):
            x = np.bitwise_xor(other[i + 1:], H[i])
            d = np.array([bin(int(v)).count("1") for v in x])
            for j in np.flatnonzero(d <= 6):
                parent[find(i)] = find(i + 1 + int(j))
    groups = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    n_dup = len(items) - len(groups)
    rng = np.random.default_rng(args.seed)
    keys = list(groups)
    rng.shuffle(keys)
    split = {}
    acc, total = 0, len(items)
    for k in keys:
        frac = acc / total
        s = "train" if frac < 0.7 else ("val" if frac < 0.85 else "test")
        for i in groups[k]:
            split[i] = s
        acc += len(groups[k])
    parts = {s: [items[i] for i in range(len(items)) if split[i] == s] for s in ("train", "val", "test")}
    for s, v in parts.items():
        print(s, len(v), {c: sum(1 for _, l, _ in v if l == c) for c in SIGNAL_CLASSES})
    print(f"{len(items)} images, {n_dup} near-duplicates grouped")

    tr = SignalImages(parts["train"], True)
    labels = np.array([SIGNAL_CLASSES.index(l) for _, l, _ in parts["train"]])
    w = 1.0 / np.bincount(labels, minlength=len(SIGNAL_CLASSES))[labels]
    tl = DataLoader(tr, batch_size=args.batch_size, sampler=WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(tr), True))
    vl = DataLoader(SignalImages(parts["val"], False), batch_size=64)
    te = DataLoader(SignalImages(parts["test"], False), batch_size=64)

    model = SignalNet(pretrained=True).to(device)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": args.lr * 0.3},
                             {"params": model.head.parameters(), "lr": args.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        for x, y in tl:
            loss = crit(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        y, p = run_eval(model, vl, device)
        f1 = f1_score(y, p, average="macro")
        print(f"epoch {ep + 1:2d} val macro-F1 {f1:.4f}")
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    y, p = run_eval(model, te, device)
    rep = classification_report(y, p, labels=list(range(len(SIGNAL_CLASSES))), target_names=SIGNAL_CLASSES, zero_division=0, output_dict=True)
    print(classification_report(y, p, labels=list(range(len(SIGNAL_CLASSES))), target_names=SIGNAL_CLASSES, zero_division=0))
    dst = resolve(args.export_to)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "classes": SIGNAL_CLASSES, "val_macro_f1": best}, dst)
    with open(dst.parent / "metrics.json", "w") as fh:
        json.dump({"val_macro_f1": best, "test_report": rep, "num_images": len(items), "near_duplicates_grouped": n_dup,
                   "split_sizes": {s: len(v) for s, v in parts.items()}}, fh, indent=2)
    print(f"saved {dst} (val macro-F1 {best:.3f}, test macro-F1 {rep['macro avg']['f1-score']:.3f})")


if __name__ == "__main__":
    main()
