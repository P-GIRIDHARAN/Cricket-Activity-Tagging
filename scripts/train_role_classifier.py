"""Train the role classifier (MobileNetV3-Small crop encoder + pitch-geometry MLP).

Data: data/processed/roles/{train,val}.csv from scripts/prepare_dataset.py (crops padded by 25%).
Augmentation: random re-crop (simulates detector box jitter), brightness/contrast jitter, blur,
horizontal flip. Hue is NOT jittered: kit colour is a primary cue (umpire vs. teams).
Imbalance: class-balanced sampling + label smoothing. Model selection: best validation macro-F1.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.role_classification.appearance import RoleNet, preprocess_crops
from src.role_classification.geometry import GEO_DIM
from src.utils.config import REPO_ROOT, deep_update, load_yaml, parse_overrides, resolve, seed_everything, select_device
from src.utils.labels import ROLE_CLASSES

GEO_COLS = [f"g{i}" for i in range(GEO_DIM)]


class RoleCrops(Dataset):
    def __init__(self, csv_path, root, crop_size, train: bool, geo_dropout: float = 0.0):
        self.df = pd.read_csv(csv_path)
        self.root = root
        self.crop_size = tuple(crop_size)
        self.train = train
        self.geo_dropout = geo_dropout
        self.labels = self.df["role"].map(ROLE_CLASSES.index).to_numpy()
        self.geo = self.df[GEO_COLS].to_numpy(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = cv2.imread(str(self.root / self.df.at[i, "path"]))
        if img is None:
            img = np.zeros((self.crop_size[0], self.crop_size[1], 3), np.uint8)
        h, w = img.shape[:2]
        # stored crops have 25% padding; inference uses 10% -> inner region is 1.2/1.5 = 0.8 of the crop
        rng = np.random
        s = rng.uniform(0.72, 0.88) if self.train else 0.8
        ch, cw = max(1, int(h * s)), max(1, int(w * s))
        if self.train:
            y0 = int(np.clip((h - ch) / 2 + rng.uniform(-0.06, 0.06) * h, 0, h - ch))
            x0 = int(np.clip((w - cw) / 2 + rng.uniform(-0.06, 0.06) * w, 0, w - cw))
        else:
            y0, x0 = (h - ch) // 2, (w - cw) // 2
        img = img[y0:y0 + ch, x0:x0 + cw]
        geo = self.geo[i].copy()
        if self.train:
            if rng.random() < 0.5:
                img = img[:, ::-1]
            alpha, beta = rng.uniform(0.75, 1.25), rng.uniform(-25, 25)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if rng.random() < 0.3:
                img = cv2.GaussianBlur(img, (3, 3), 0)
            if rng.random() < self.geo_dropout:
                geo[:] = 0.0
            else:
                geo += rng.normal(0, 0.02, geo.shape).astype(np.float32)
        x = preprocess_crops([np.ascontiguousarray(img)], self.crop_size)[0]
        return x, torch.from_numpy(geo), int(self.labels[i])


def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, g, y in loader:
            ps.append(model(x.to(device), g.to(device)).argmax(1).cpu().numpy())
            ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return y, p, f1_score(y, p, average="macro", labels=sorted(set(y)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train_roles.yaml")
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()
    cfg = deep_update(load_yaml(args.config), parse_overrides(args.override))
    seed_everything(cfg["seed"])
    device = select_device(cfg["device"])
    root = resolve(cfg["data_dir"])

    tr = RoleCrops(root / "train.csv", root, cfg["crop_size"], True, cfg["geometry_dropout"])
    va = RoleCrops(root / "val.csv", root, cfg["crop_size"], False)
    print("train class counts:", dict(zip(ROLE_CLASSES, np.bincount(tr.labels, minlength=5).tolist())))
    print("val   class counts:", dict(zip(ROLE_CLASSES, np.bincount(va.labels, minlength=5).tolist())))
    if cfg["class_balanced_sampling"]:
        counts = np.bincount(tr.labels, minlength=len(ROLE_CLASSES)).astype(float)
        w = 1.0 / np.maximum(counts[tr.labels], 1)
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(tr), replacement=True)
        tl = DataLoader(tr, batch_size=cfg["batch_size"], sampler=sampler, num_workers=cfg["num_workers"])
    else:
        tl = DataLoader(tr, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"])
    vl = DataLoader(va, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    model = RoleNet(pretrained=cfg["pretrained"]).to(device)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": cfg["lr"] * cfg["backbone_lr_mult"]},
        {"params": list(model.geo.parameters()) + list(model.head.parameters()), "lr": cfg["lr"]},
    ], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    best_f1, best_state, bad = -1.0, None, 0
    history = []
    for ep in range(cfg["epochs"]):
        model.train()
        tot, n = 0.0, 0
        for x, g, y in tl:
            x, g, y = x.to(device), g.to(device), y.to(device)
            loss = crit(model(x, g), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        _, _, f1 = evaluate(model, vl, device)
        history.append({"epoch": ep + 1, "train_loss": tot / max(n, 1), "val_macro_f1": f1})
        print(f"epoch {ep + 1:3d}  loss {tot / max(n, 1):.4f}  val macro-F1 {f1:.4f}")
        if f1 > best_f1:
            best_f1, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print("early stopping")
                break

    model.load_state_dict(best_state)
    y, p, f1 = evaluate(model, vl, device)
    report = classification_report(y, p, labels=list(range(len(ROLE_CLASSES))), target_names=ROLE_CLASSES, zero_division=0, output_dict=True)
    print(classification_report(y, p, labels=list(range(len(ROLE_CLASSES))), target_names=ROLE_CLASSES, zero_division=0))
    dst = resolve(cfg["export_to"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "classes": ROLE_CLASSES, "crop_size": list(cfg["crop_size"]), "geo_dim": GEO_DIM,
                "val_macro_f1": f1, "config": cfg}, dst)
    with open(dst.parent / "val_metrics.json", "w") as fh:
        json.dump({"val_macro_f1": f1, "report": report, "history": history}, fh, indent=2)
    print(f"saved {dst.relative_to(REPO_ROOT)} (val macro-F1 {f1:.4f})")


if __name__ == "__main__":
    main()
