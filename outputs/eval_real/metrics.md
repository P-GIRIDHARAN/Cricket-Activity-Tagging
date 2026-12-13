# Evaluation report (test split)

- videos: 10
- weights: `C:\Users\pgiri\Downloads\EdgeFleetAI\weights`
- detector: `C:\Users\pgiri\Downloads\EdgeFleetAI\weights\detector\best.pt`
- roles: RoleNet + pitch geometry
- activity: ActivityNet (visual + cues + audio, modality attention -> BiGRU); mean modality weights visual=0.78 cues=0.00 audio=0.21

## 1. Activity classification

### Window level, trained model, 5-class view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_event | 0.000 | 0.000 | 0.000 | 0 |
| normal | 1.000 | 0.714 | 0.833 | 7 |
| wide | 0.600 | 1.000 | 0.750 | 3 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 0.000 | 0.000 | 0.000 | 0 |

macro F1 = **0.792**, accuracy = 0.800, n = 10

### Window level, trained model, target view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| wide | 0.600 | 1.000 | 0.750 | 3 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 0.000 | 0.000 | 0.000 | 0 |
| other_event | 1.000 | 0.714 | 0.833 | 7 |

macro F1 = **0.792**, accuracy = 0.800, n = 10

### Window level, rule-based baseline B0, target view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| wide | 0.500 | 0.333 | 0.400 | 3 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 0.000 | 0.000 | 0.000 | 0 |
| other_event | 0.750 | 0.857 | 0.800 | 7 |

macro F1 = **0.600**, accuracy = 0.700, n = 10

### Clip level (full pipeline), 5-class view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_event | 0.000 | 0.000 | 0.000 | 0 |
| normal | 1.000 | 0.714 | 0.833 | 7 |
| wide | 0.600 | 1.000 | 0.750 | 3 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 0.000 | 0.000 | 0.000 | 0 |

macro F1 = **0.792**, accuracy = 0.800, n = 10

### Clip level (full pipeline), target view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| wide | 0.600 | 1.000 | 0.750 | 3 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 0.000 | 0.000 | 0.000 | 0 |
| other_event | 1.000 | 0.714 | 0.833 | 7 |

macro F1 = **0.792**, accuracy = 0.800, n = 10

### Frame level (full pipeline), 5-class view

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_event | 0.000 | 0.000 | 0.000 | 0 |
| normal | 1.000 | 0.548 | 0.708 | 352 |
| wide | 0.553 | 1.000 | 0.712 | 197 |
| leg_bye | 0.000 | 0.000 | 0.000 | 0 |
| boundary | 0.000 | 0.000 | 0.000 | 0 |

macro F1 = **0.710**, accuracy = 0.710, n = 549

## 2. Detection and role classification

No ground-truth person boxes in this split (clip-label-only data): detection, role and tracking metrics are not computed.

GT-free tracking stability (mean over videos): num_tracks = 6.90, tracks_per_100_frames = 14.58, mean_track_length = 31.82, median_track_length = 31.55, short_tracks_lt10 = 1.70, mean_gaps_per_track = 0.20, mean_role_purity = 0.86, role_switches_per_track = 0.75
