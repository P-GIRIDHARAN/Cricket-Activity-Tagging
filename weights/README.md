# Weights

```
weights/
├── manifest.yaml                     # release URLs + sha256 used by scripts/fetch_weights.py
├── detector/best.pt                  # YOLO11 fine-tuned single-class "person" detector
├── role_classifier/role_net.pt       # RoleNet (MobileNetV3-Small crop encoder + geometry MLP)
├── umpire_signal/signal_net.pt       # umpire-signal CNN (wide / six / no-ball / out / no signal)
└── activity/activity_net.pt          # ActivityNet (visual + cue + audio streams, BiGRU) + normalisation stats
```

The `.pt` files (4–6 MB each) are committed in this repository, so the results reproduce right after cloning.

* **Download:** `python scripts/fetch_weights.py`. This reads `manifest.yaml`, downloads the files
  and verifies their sha256.
* **Train:** run `scripts/train_detector.py`, `scripts/train_role_classifier.py` and
  `scripts/train_activity.py`. See the README. Each script writes its checkpoint here together with a
  `val_metrics.json`.
* **Publish:** `gh release create v1.0 weights/detector/best.pt weights/role_classifier/role_net.pt weights/activity/activity_net.pt`.
  Then fill in `url` and `sha256` in `manifest.yaml`.

If a file is missing, inference still runs with reduced capability, and a warning is logged:

| missing | fallback |
|---|---|
| `detector/best.pt` | COCO-pretrained `yolo11n.pt` (person class) |
| `role_classifier/role_net.pt` | Roles from the pitch-geometry prior only |
| `activity/activity_net.pt` | The rule-based activity baseline (B0) |
| `umpire_signal/signal_net.pt` | The signal cues are 0; arm span and aspect cues remain |

All released weights are trained on **real** footage and images only; see docs/datasets.md.
