# Evaluation report (test split)

- videos: 5
- weights: `C:\Users\pgiri\Downloads\EdgeFleetAI\weights`
- detector: `C:\Users\pgiri\Downloads\EdgeFleetAI\weights\detector\best.pt`
- roles: RoleNet + pitch geometry
- activity: ActivityNet (visual + cues + audio, modality attention -> BiGRU); mean modality weights visual=0.93 cues=0.05 audio=0.02

## 1. Activity classification

### Window level, trained model, 5-class view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_event | 0.000 | 0.000 | 0.000 | 0 |
| normal | 1.000 | 0.667 | 0.800 | 3 |
| wide | 0.000 | 0.000 | 0.000 | 0 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 0.000 | 0.000 | 0.000 | 2 |

macro F1 = **0.400**, accuracy = 0.400, n = 5

### Window level, trained model, target view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| wide | 0.000 | 0.000 | 0.000 | 0 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 0.000 | 0.000 | 0.000 | 2 |
| other_event | 1.000 | 0.667 | 0.800 | 3 |

macro F1 = **0.400**, accuracy = 0.400, n = 5

### Window level, rule-based baseline B0, target view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| wide | 0.000 | 0.000 | 0.000 | 0 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 1.000 | 0.500 | 0.667 | 2 |
| other_event | 1.000 | 0.333 | 0.500 | 3 |

macro F1 = **0.583**, accuracy = 0.400, n = 5

### Clip level (full pipeline), 5-class view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_event | 0.000 | 0.000 | 0.000 | 0 |
| normal | 1.000 | 0.667 | 0.800 | 3 |
| wide | 0.000 | 0.000 | 0.000 | 0 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 0.000 | 0.000 | 0.000 | 2 |

macro F1 = **0.400**, accuracy = 0.400, n = 5

### Clip level (full pipeline), target view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| wide | 0.000 | 0.000 | 0.000 | 0 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 0.000 | 0.000 | 0.000 | 2 |
| other_event | 1.000 | 0.667 | 0.800 | 3 |

macro F1 = **0.400**, accuracy = 0.400, n = 5

### Frame level (full pipeline), 5-class view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_event | 0.000 | 0.000 | 0.000 | 0 |
| normal | 1.000 | 0.502 | 0.668 | 795 |
| wide | 0.000 | 0.000 | 0.000 | 0 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 0.000 | 0.000 | 0.000 | 122 |

macro F1 = **0.334**, accuracy = 0.435, n = 917

## 2. Detection and role classification

No ground-truth person boxes in this split (clip-label-only data): detection, role and tracking metrics are not computed.

GT-free tracking stability (mean over videos): num_tracks = 12.40, tracks_per_100_frames = 12.60, mean_track_length = 81.97, median_track_length = 72.00, short_tracks_lt10 = 4.60, mean_gaps_per_track = 0.22, mean_role_purity = 0.89, role_switches_per_track = 1.72
