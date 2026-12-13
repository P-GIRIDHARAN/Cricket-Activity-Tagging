# Image-level detection and role evaluation

- ground truth: `data/roboflow/gt_test.json` (12 images)
- detector: `C:\Users\pgiri\Downloads\EdgeFleetAI\weights\detector\best.pt`

## full (RoleNet + geometry + constraints)

mAP@0.5 = **0.410**, mAP@0.5:0.95 = **0.324** (mean over roles with GT); person AP@0.5 = 0.815, AP@0.5:0.95 = 0.601

| role | AP@0.5 | AP@0.5:0.95 | precision | recall | F1 | GT boxes |
|---|---|---|---|---|---|---|
| striker | 0.109 | 0.054 | 1.000 | 0.100 | 0.182 | 10 |
| non_striker | n/a | n/a | 0.000 | 0.000 | 0.000 | 0 |
| umpire | 1.000 | 0.861 | 1.000 | 1.000 | 1.000 | 12 |
| wicketkeeper | n/a | n/a | 0.000 | 0.000 | 0.000 | 0 |
| other | 0.122 | 0.058 | 0.429 | 0.250 | 0.316 | 12 |

## geometry prior + constraints only (ablation)

mAP@0.5 = **0.035**, mAP@0.5:0.95 = **0.014** (mean over roles with GT); person AP@0.5 = 0.819, AP@0.5:0.95 = 0.589

| role | AP@0.5 | AP@0.5:0.95 | precision | recall | F1 | GT boxes |
|---|---|---|---|---|---|---|
| striker | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 10 |
| non_striker | n/a | n/a | 0.000 | 0.000 | 0.000 | 0 |
| umpire | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 12 |
| wicketkeeper | n/a | n/a | 0.000 | 0.000 | 0.000 | 0 |
| other | 0.104 | 0.043 | 0.200 | 0.500 | 0.286 | 12 |
