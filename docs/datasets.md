# Datasets, pretrained weights and third-party references

No raw footage or images are committed to this repository. Every dataset is downloaded by the user
with the commands below.

## 1. Datasets used

| dataset | what it provides here | split policy | licence / provenance |
|---|---|---|---|
| **Cricket Equipment Detection** v1, Roboflow Universe, workspace *khel* ([link](https://universe.roboflow.com/khel/cricket-equipment-detection-b2g0m/dataset/1)). The YOLOv8 export is also shipped in [sainiking/khel_cricket_object_detection](https://github.com/sainiking/khel_cricket_object_detection) | **Real, role-labelled person boxes**: 72 source frames × 3 Roboflow augmentations, from 9 club-match camera recordings filmed from behind the wicketkeeper. Classes are mapped as Batter → Striker, Non-Striker → Non-Striker, Umpire → Umpire, Wicket Keeper → Wicketkeeper, Bowler/Fielder → Other. Annotations are segmentation polygons, converted to boxes. It trains the **detector** and the **role classifier** and gives the real image-level detection and role metrics | Grouped **by recording**: 5 train, 2 val, 2 test. Augmented copies stay with their source frame, and val/test keep only the original copy (`scripts/import_roboflow_roles.py`) | Declared **Public Domain** on Roboflow. The repository that ships the zip has no licence; only the dataset is used |
| **Cricket Videos of Legal, Wide, LBW and No Balls**, Kaggle, Shujaan Azhar ([link](https://www.kaggle.com/datasets/shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls)) | **Real broadcast delivery clips**: 239 MP4s of 0.6–3.6 s at 852×480 or 1920×1080, with audio. Wide → `wide`. Legal, LBW and No-ball → the helper class `normal`. Labels are per clip. It trains and evaluates the **activity model** on real footage | The dataset's own train/test folders are **not used**, because 15 clip groups appear in both and mirrored copies (`*_mirr`) cross folders. Clips are grouped into 40 pseudo-matches with mirror-invariant dHash and colour-histogram linking. The split is grouped (24/8/8 groups), mirrored copies are used in train only, and `validate_splits.py` passes with no cross-split near-duplicate frames | Declared **CC0** on Kaggle. **Caveat:** the clips are screen recordings of official broadcasts, e.g. the Cricket West Indies YouTube stream of West Indies Women v Pakistan Women, 3rd T20I. The uploader's CC0 declaration cannot waive the broadcaster's rights, so processed videos made from these clips are shared for assessment and research only |
| **Cricket Umpire Signal Dataset** (sudarshan24byte, Kaggle) + **Cricket Umpires Action Classification** (warcoder, Kaggle; a repackaging of the SNOW umpire-pose set, Ravi et al. 2018) | Real umpire images: wide / six / no-ball / out / no-signal. They train the **umpire-signal classifier** (`scripts/train_umpire_signal.py`). Its wide and six probabilities are evidence for Wide and Boundary | Both sources are merged, de-duplicated with mirror-invariant dHash (near-duplicates grouped), and given a grouped 70/15/15 split | MIT and CC0 respectively |
| **DeepSportradar Cricket Bowl Release** ([challenge repo](https://github.com/DeepSportradar/cricket-bowl-release-challenge); Kaggle mirror `dzambrano/cricket-bowlrelease-dataset`) | **Real broadcast video with per-frame person boxes, persistent IDs and roles**. Of its 40 two-over videos, 26 are annotated; 5 are used here. DeepSportradar labels only the facing batter as "batsman", which maps to Striker. The non-striker is inside its "other" class, so non-striker is merged into Other when evaluating on this data. Bowler maps to Other. It gives the **real detection, role and tracking (MOTA, IDF1, ID switches) evaluation**, plus extra real role crops for training. It has no outcome labels | DeepSportradar's own split: 2 *test* videos are used for evaluation only, and 3 *train* videos (one used as validation) for role crops. Evaluation uses a 500-frame window per test video starting at its first delivery | **CC BY-NC-ND 4.0**, research use. Used for training and evaluation only. **No processed video derived from it is published** |
| **Wikimedia Commons, "Category:Videos of cricket"**: *Nambour v USC, 2021-22 SCCA Division 3 Round 15* (46.7 min, 720p) and *Buderim second division premiers 2015-16, early day 2 footage* (12.1 min, 1080p), both by **PattmanSport** | Real, openly licensed club-match footage with **no labels**. `scripts/mine_commons_clips.py scan` proposes wide/six moments with the umpire-signal classifier, plus random moments. Each proposal is **verified by eye** from a contact sheet. `export` cuts the verified moments into 8 s labelled clips | One match group per source video | **CC BY 3.0**, attribution "PattmanSport / Wikimedia Commons". Unlike the Kaggle broadcasts, processed clips from these videos **can be published** with attribution. **Result of mining:**
* *Buderim* (an end-on view from square of the wicket): 2 proposed "wide" moments were checked by eye. The umpire was touching his hat in one and had his arms down in the other. They were relabelled **normal**. With the randomly proposed moments, 9 of 12 Buderim proposals were accepted as verified **normal** deliveries. They are used for training in the combined activity set and as a CC BY demo set.
* *Nambour v USC*: a distant side-on view with players about 20 px tall. No signal scored above 0.25, and outcomes cannot be verified by eye, so no clips were taken. |
| **Wikimedia Commons one-delivery club videos** by **Acabashi** (54 files downloaded to `data/raw/commons_club/`, e.g. *Aythorpe Roding CC v Terling CC, Essex, England Video 4 bowler hit for six*) | **Real club-cricket deliveries, one per file**. Labelled from the uploader's title, or from the file description for untitled files: four / six → `boundary`; "wide ball" / "signals a wide" → `wide`; other described deliveries → `normal`; dead balls skipped (`scripts/import_commons_club.py`). 29 clips kept: 13 boundary, 12 normal, 4 wide. They give the activity model its only real **Boundary** clips | Grouped **by fixture** (14 fixtures). Fixtures with a wide, then with a boundary, are dealt round-robin over train/test/train/val/train (`scripts/make_combined_activity_set.py`) | **CC BY-SA 4.0**, attribution "Acabashi / Wikimedia Commons". Derived clips must carry the same licence |
| **Wikimedia Commons** *This is cricket*, *This is batting* (Edward Fox) and *Adam Gilchrist MCG v India* (Nomadtales) | 4 hand-cut clips, labelled by eye from 4 fps contact sheets: 3 boundary (umpire signals six / ball into the crowd), 1 normal (`scripts/add_commons_extra.py`) | By source video: *This is cricket* → train, *This is batting* → val, Gilchrist → test | **CC BY-SA 3.0** |

### Download commands

```bash
# Kaggle (needs ~/.kaggle/kaggle.json)
kaggle datasets download -d shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls -p data/raw/kaggle_deliveries --unzip
python scripts/import_kaggle_deliveries.py
python scripts/make_splits.py --annotations data/kaggle/annotations --out data/kaggle/splits.json --exclude-eval-pattern _mirr
python scripts/validate_splits.py --annotations data/kaggle/annotations --splits data/kaggle/splits.json --frame-step 5

# Roboflow "Cricket Equipment Detection" (YOLOv8 export)
mkdir -p data/raw/roboflow_cricket_equipment && cd data/raw/roboflow_cricket_equipment
curl -L -o ds.zip "https://raw.githubusercontent.com/sainiking/khel_cricket_object_detection/main/Cricket%20Equipment%20Detection.v1i.yolov8.zip"
unzip ds.zip && cd -
python scripts/import_roboflow_roles.py --striker-end bottom
```

### Other candidate sources (not used; check licences first)

- **Cricsheet** ball-by-ball data (ODC-By 1.0) records each delivery's extras, including wides and leg byes. Aligning it to footage by over and ball would give exact outcome labels, including real **Leg Byes**. That needs full-match footage whose broadcast is identified, so it is future work.
- **SportsMOT** and **SoccerNet-Tracking** are cross-sport MOT benchmarks with HOTA evaluation. They could validate the tracker beyond cricket, but both need registration and large downloads.
- **rokmr/cricket-shot** (Hugging Face): 10 batting-shot classes. Shot type is not an outcome class here.
- Published umpire-signal sets with a **leg-bye** class (SNWOLF, IJACSA 2022; CUAVd) have no public download link that could be found.

- **Pexels** "cricket match" stock videos: free under the Pexels licence. Not used, for two reasons. Bulk download needs an API key, and stock clips are short b-roll that rarely contains a complete, judgeable delivery outcome.
- **Internet Archive** full broadcasts, e.g. *ICC T20 India vs Pakistan 2022* (7.5 GB): user uploads of copyrighted broadcasts. Suitable only for local testing, never for committing or publishing. Not used.
- The 36-minute 1080p Commons video *USC v Palmwoods, 2021-22 SCCA Division 6 Semi Final* (CC BY 4.0, 4.3 GB) and the 76-minute *Nambour v Landsborough* video (CC BY 3.0). Both can be mined with the same script when more time is available.

- **SNOW umpire-pose images** (Ravi et al., arXiv:1809.06217): umpire signals including Wide. No licence is stated.
- **CEA benchmark** (Hussain et al., CVPRW 2024; github.com/Altaf-hucn/Cricket-Excited-Actions-Benchmark): Four, Six, Catch and Bowled clips. These would give real **Boundary** examples.
- [anujdevsingh/cricket-object-detection-yolov8](https://github.com/anujdevsingh/cricket-object-detection-yolov8) (MIT): self-annotated Ball, Stumps, Player and Umpire boxes. It could add umpire boxes and a ball class.

## 2. Pretrained weights

| weights | source | licence | use |
|---|---|---|---|
| YOLO11n, COCO | Ultralytics (auto-download) | AGPL-3.0 | Initialisation of the person detector, fine-tuned in two stages |
| MobileNetV3-Small, ImageNet-1k | torchvision | BSD-3-Clause (weights: ImageNet terms) | Role-classifier crop encoder (fine-tuned); frozen frame encoder of the activity model |

## 3. Code and ideas from other projects

No code was copied from the projects below. Each one provided an idea, or a dataset as listed above.

| project | licence | what was taken |
|---|---|---|
| [nandeeshib/Multimodal-Action-Recognition-on-Cricket-Dataset](https://github.com/nandeeshib/Multimodal-Action-Recognition-on-Cricket-Dataset) | none stated | Visual + audio streams with attention-based fusion, used for cricket events such as Four, Six and Wicket. Adapted here as per-time-step modality attention over visual, cue and audio streams, followed by a temporal BiGRU (`src/activity_classification/model.py`, `audio.py`) |
| [sainiking/khel_cricket_object_detection](https://github.com/sainiking/khel_cricket_object_detection) | none stated | Pointer to the Roboflow role-labelled dataset used above |
| [jaya6400/cricket-drs-ai](https://github.com/jaya6400/cricket-drs-ai) | none stated | Using YOLO11-pose keypoints of players. Listed as future work for an explicit umpire wide-signal detector from wrist and shoulder keypoints |
| [uditarora/cricket-umpire-assistance](https://github.com/uditarora/cricket-umpire-assistance) | GPL-3.0 | Classical ball tracking and bounce-point detection. Listed as future work for judging wides by the ball's line |
| [anujdevsingh/cricket-object-detection-yolov8](https://github.com/anujdevsingh/cricket-object-detection-yolov8) | MIT | YOLOv8 + ByteTrack for players, umpire, stumps and ball. The same family of approach as the detector and tracker here |

Algorithms re-implemented from papers: ByteTrack (Zhang et al., ECCV 2022), the SORT Kalman filter (Bewley et al., 2016),
CLEAR-MOT (Bernardin & Stiefelhagen, 2008), IDF1 (Ristani et al., 2016), and COCO 101-point AP (Lin et al., 2014).

This repository's own code is MIT-licensed. Ultralytics is AGPL-3.0. If you distribute this
system, or offer it as a network service, together with Ultralytics, the AGPL terms apply to the combined work.
