# Processed videos

Generate the demonstration video with one clip per scenario (Wide, Leg Bye, Boundary). The clips are
taken from the **test** split, and each has a title card:

```bash
# real footage (after training, or after fetching weights)
python scripts/generate_demo_videos.py --weights-dir weights

# explicit clips
python scripts/generate_demo_videos.py --clips wide=data/raw/m07_c02.mp4 leg_bye=data/raw/m08_c05.mp4 boundary=data/raw/m07_c09.mp4

# real Kaggle broadcast test clips (wide + normal), as produced by scripts/run_real_pipeline.py
python scripts/generate_demo_videos.py --annotations data/kaggle/annotations --splits data/kaggle/splits.json \
    --name real_demo_kaggle_test --labels wide normal --per-label 2

# real, CC BY Wikimedia Commons club footage (mined + verified clips)
python scripts/generate_demo_videos.py --annotations data/commons/annotations --splits data/commons/splits.json \
    --split all --name real_demo_commons --labels wide boundary normal
```

Each processed clip is written as `<clip>_annotated.mp4`, plus the showcase `<name>.mp4`. When
ffmpeg is on PATH the videos are H.264, so they play in browsers and on GitHub.

Overlay legend:
* Box colour = role: Striker orange, Non-Striker yellow, Umpire magenta, Wicketkeeper blue,
  Other grey.
* Box label = `#track_id Role role_confidence | det detection_confidence`.
* Top banner = predicted activity, confidence bar, last completed outcome, frame number and time.
* During a Wide, Leg Bye or Boundary, the frame border flashes in the event colour: purple, blue or
  green.

All videos here are processed **real** footage:
* `commons_*`: Wikimedia Commons, PattmanSport, CC BY 3.0; attribute when sharing.
* `kg_*`: Kaggle "Cricket Videos of Legal, Wide, LBW and No Balls". These are screen-recorded broadcasts, for assessment only.

## Files in this folder (all real footage, all from held-out test data)

| file | source | ground truth | prediction |
|---|---|---|---|
| `real_demo_kaggle_test.mp4` | Showcase of the 4 Kaggle clips below, with title cards | | |
| `kg_wide_w16_annotated.mp4` | Kaggle test split | Wide | Wide (0.99) |
| `kg_wide_v12_annotated.mp4` | Kaggle test split (the original "train" folder is ignored; see docs/datasets.md) | Wide | Wide (0.99) |
| `kg_normal_lbw13_annotated.mp4` | Kaggle test split (an LBW delivery, labelled normal) | Normal | Normal (1.00) |
| `kg_normal_lbw17_annotated.mp4` | Kaggle test split (an LBW delivery, labelled normal) | Normal | Normal (1.00) |
| `real_demo_commons_cc_by.mp4` | Showcase of the 2 Commons clips below | | |
| `commons_buderim_2016_t00349_normal_annotated.mp4` | Wikimedia Commons, PattmanSport, CC BY 3.0, at 349 s | Normal (verified by eye) | Normal (0.99) |
| `commons_buderim_2016_t00691_normal_annotated.mp4` | Wikimedia Commons, PattmanSport, CC BY 3.0, at 691 s | Normal (verified by eye) | Normal (0.99) |

There are no **Leg Bye** or **Boundary** videos: no real labelled clip of either could be found (docs/technical_report.md §5.6).
DeepSportradar videos are used for evaluation only. Their licence (CC BY-NC-ND) does not allow publishing processed versions.

Attribution for the Commons clips: "Buderim second division premiers 2015-16 - early day 2 footage" by PattmanSport,
Wikimedia Commons, CC BY 3.0, https://commons.wikimedia.org/wiki/File:Buderim_second_division_premiers_2015-16_-_early_day_2_footage.webm.
The clips were cut and overlays added.
