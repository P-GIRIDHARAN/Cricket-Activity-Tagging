# Evaluation report (test split)

- videos: 2
- weights: `C:\Users\pgiri\Downloads\EdgeFleetAI\weights`
- detector: `C:\Users\pgiri\Downloads\EdgeFleetAI\weights\detector\best.pt`
- roles: RoleNet + pitch geometry
- activity: ActivityNet (visual + cues + audio, modality attention -> BiGRU); mean modality weights visual=0.96 cues=0.04 audio=0.00 (no audio track)

## 1. Activity classification

Not evaluated: this dataset has no delivery-outcome labels (perception-only evaluation).

## 2. Detection and role classification

mAP@0.5 = **0.464**, mAP@0.5:0.95 = **0.387** (mean over roles); class-agnostic person AP@0.5 = 0.944, AP@0.5:0.95 = 0.731

| role | AP@0.5 | AP@0.5:0.95 | precision | recall | F1 | GT boxes |
|---|---|---|---|---|---|---|
| striker | 0.020 | 0.016 | 0.197 | 0.092 | 0.125 | 1000 |
| non_striker | n/a | n/a | 0.000 | 0.000 | 0.000 | 0 |
| umpire | 0.990 | 0.879 | 0.956 | 0.996 | 0.976 | 1000 |
| wicketkeeper | 0.015 | 0.005 | 0.241 | 0.054 | 0.088 | 776 |
| other | 0.831 | 0.649 | 0.747 | 0.885 | 0.811 | 4722 |

## 3. Tracking

| MOTA | MOTP (IoU) | IDF1 | ID switches | fragmentations | FP | FN | GT ids | predicted ids |
|---|---|---|---|---|---|---|---|---|
| 0.937 | 0.885 | 0.855 | 26 | 24 | 112 | 332 | 24 | 25 |

GT-free stability (mean over videos): num_tracks = 12.50, tracks_per_100_frames = 2.50, mean_track_length = 291.32, median_track_length = 305.25, short_tracks_lt10 = 0.00, mean_gaps_per_track = 0.78, mean_role_purity = 0.93, role_switches_per_track = 2.00
