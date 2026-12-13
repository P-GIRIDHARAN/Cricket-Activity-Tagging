# Technical report: cricket activity tagging

## 1. Problem and scope

From a cricket broadcast clip, the system must:

1. Classify the delivery outcome as **Wide**, **Leg Bye** or **Boundary**.
2. Detect every person on the field and assign a role: **Striker**, **Non-Striker**, **Umpire**, **Wicketkeeper** or
   **Other Person**. Each person keeps a consistent track ID.
3. Render the results on the video and export structured per-frame annotations.

Two helper activity classes were added: **Normal Delivery** (dot balls and runs off the bat) and **No Event**
(between deliveries). Without them, every delivery is forced into one of the three target classes,
and a classifier trained only on targets has no way to say "nothing happened". The evaluation
reports a 5-class view and a *target view*. In the target view the helper classes are merged into
`other_event`, so the three required classes are measured directly.

## 2. Architecture

```
            ┌──────────────── pass 1: perception (causal, per frame) ────────────────┐
frame ──► scene-cut ──► YOLO11 person ──► ByteTrack ──► pitch ──► role assignment ──► cues
          detector      detector          (+reset on    locali-   (CNN × geometry,     (13-d)
          (HSV hist)    (fine-tuned)      cuts)         sation    EMA, Hungarian)
   └──► every 2nd frame: MobileNetV3-Small frame embedding (576-d, frozen)
            └──────────────── pass 2: activity (offline, whole clip) ───────────────┐
 [embeddings ‖ cues] ─► windows of 32 steps (2.6 s) ─► BiGRU + attention ─► overlap-add
                    ─► temporal smoothing ─► hysteresis segmentation ─► events + per-frame labels
            └──────────────── pass 3: output ───────────────────────────────────────┐
 re-read video ─► overlay renderer ─► MP4 (H.264);  JSON / CSV / summaries
```

### 2.1 Person detection (`src/detection/`)

* A YOLO11n detector, initialised from COCO and **fine-tuned as a single-class "person" detector** on
  668 real cricket frames from Roboflow and DeepSportradar. The training script supports two stages: first the backbone is
  frozen while the neck and head adapt, then the whole network is unfrozen at a lower learning rate. The released
  weights are from stage 1 (§4).
* **Why single-class.** Roles are very imbalanced: one striker against up to nine "other" people per frame. Roles also
  depend on context (pitch position, the other people) more than on what is inside the box. A
  class-agnostic detector uses every annotated box for localisation. Role inference is moved to a module
  that sees geometry and time.
* The detection threshold is low (0.15). The low-score boxes feed ByteTrack's second association
  stage, which recovers players partly occluded by the umpire or the stumps.

### 2.2 Tracking (`src/tracking/`)

* **ByteTrack** is re-implemented from the paper: a Kalman filter in (cx, cy, aspect, h),
  two-stage association (high-score boxes with IoU×score, then low-score boxes with IoU), an
  unconfirmed-track stage, and a lost-track buffer scaled by fps.
* **Scene-cut reset.** Broadcast cricket cuts to close-ups, replays and boundary cameras. A
  Bhattacharyya distance on HSV histograms detects hard cuts. On a cut the tracker, the role
  smoother and the pitch estimator are all reset. Carrying tracks across a cut is the main source
  of identity switches on broadcast video, so after a cut the IDs are new by design. The annotation
  protocol defines identities within a shot to match.
* Each output track carries the index of the detection it matched, so the role module and the
  exporter use the raw detection score and the crop for that frame.

### 2.3 Role classification (`src/role_classification/`)

Roles are inferred from three sources of evidence.

1. **Pitch geometry** (`geometry.py`). The pitch is a tan, strongly elongated, near-vertical strip
   in the centre of the main camera view. It is segmented in HSV, and the most pitch-like connected
   component is kept, scored by elongation, verticality, centrality and fill. A PCA axis gives the
   striker's end and the bowler's end, smoothed with an EMA. Each person's **foot point** is
   expressed in pitch coordinates: *t* along the pitch (0 at the striker's stumps, 1 at the bowler's
   end) and *lat* across it. These give a 10-d feature vector and a hand-designed soft prior:

   | role | prior (t, lateral) |
   |---|---|
   | Striker | t ≈ 0.05 (popping crease), lat ≈ 0 |
   | Wicketkeeper | t ≈ −0.14 (behind the stumps), lat ≈ 0 |
   | Non-Striker | t ≈ 0.97, slightly off the centre line |
   | Umpire | bowler's end, t ≈ 1.1, lat ≈ 0; or square leg, t ≈ 0.05, lateral offset about 0.9 pitch lengths |
   | Other | everything else |

   When no pitch is found (close-ups, outfield shots), the prior is flat and appearance decides.
2. **Appearance** (`appearance.py`). **RoleNet** has an ImageNet MobileNetV3-Small crop encoder,
   fine-tuned, and an MLP over the same 10-d geometry features. The two are concatenated and passed
   to a classifier. The CNN learns kit cues: the umpire's white shirt, dark trousers and hat; pads and
   helmets; the keeper's gloves; team shirt colour. Geometry features are randomly dropped during
   training (p = 0.2), so the CNN cannot rely on position alone.
3. **Time and constraints** (`role_assigner.py`).
   * Fusion is log-linear: `log p = log p_CNN + 0.6 · log p_geometry`.
   * An **EMA per track ID** over log-probabilities (α = 0.25) stops a single blurred or occluded
     frame from flipping a role.
   * A **constrained assignment** runs over all tracks in the frame. The Hungarian algorithm
     enforces at most one striker, one non-striker, one keeper and two umpires, with unlimited
     "other". Each track gets a stickiness bonus for its previous role. Two batters standing
     together therefore cannot both be "striker".

### 2.4 Activity classification (`src/activity_classification/`)

The inputs per step (every 2nd frame) come in three streams:

* A **576-d frame embedding** from a frozen ImageNet MobileNetV3-Small. This carries scene context:
  outfield and rope, close-up, replay graphics.
* **15 perception cues**, computed from the tracked and role-labelled people:

  | cue | evidence for |
  |---|---|
  | **umpire-signal CNN** P(wide), P(six) (max-pooled) | **Wide** and **Boundary**. A MobileNetV3-Small (`umpire_signal.py`) is fine-tuned on 690 real umpire-signal images (two public Kaggle sets, de-duplicated, grouped split). Its classes are wide / six / no-ball / out / no signal; no-ball and out are distractor classes. It is applied to umpire-role tracks and, in close-up shots, to the dominant person, using a crop widened to 1.3 × height so extended arms are included |
  | umpire arm span (max-pooled) | **Wide**: the shoulder-height band is scanned outward from the umpire's box and compared with the background just above the head. The cue is the length of the contiguous non-background run, divided by box height. It reads about 1 with both arms extended and about 0.3–0.45 otherwise. Other people's boxes are masked out |
  | umpire bbox aspect (max-pooled) | **Wide**: a secondary signal, effective only when the detector's box includes the extended arms |
  | striker and non-striker velocity along the pitch axis | **Leg Bye**: both batters run in opposite directions |
  | camera pan (phase correlation), grass fraction, "other" players' speed | **Boundary**: the camera follows the ball to the rope, the outfield fills the frame, fielders chase |
  | scene-cut flag, frame difference, number of people, pitch visible, striker present | Context: deliveries begin with the pitch in view, and events are followed by cuts to replays |

* **66-d audio** (`audio.py`): 64 log-mel bands, RMS energy and spectral flux of the clip's soundtrack, resampled to the step rate. Crowd roar and commentary emphasis rise after boundaries and wides. Clips without audio get an all-zero stream and a mask.

**Model.** The design follows the visual + audio attention-fusion idea of nandeeshib/Multimodal-Action-Recognition-on-Cricket-Dataset; no code was taken from it. Each stream is projected to a common width. A **per-step modality attention**
computes softmax weights over {visual, cues, audio}, masking absent streams, and forms their weighted sum. That sum passes through a 2-layer **BiGRU** (128 hidden per
direction), then attention pooling plus max pooling, then an MLP over 5 classes. The mean modality weights are reported with every prediction.
In training, the whole visual stream is dropped for 50 % of samples and one random stream for another 20 %. With only about 190 training clips,
the 576-d embedding is otherwise easy to memorise, and the dropout forces use of the low-dimensional cue and audio evidence.

**Training.** It runs on cached features, so the frozen encoder and the perception stack run only once per clip. Each epoch draws
fresh windows: 12 jittered windows per labelled event, each containing at least 50 % of the event,
plus background windows that overlap no event. The loss is class-weighted cross-entropy with label smoothing. Gaussian noise is added to the
features and cues are randomly dropped. Features are z-normalised with train-split
statistics, which are stored in the checkpoint. The checkpoint with the best validation macro-F1 is kept.

The cues are computed from **predicted** detections, tracks and roles, not from ground truth. The model therefore
trains on the same noisy inputs it sees at test time.

**Inference.** Overlapping 32-step windows, stride 4, are scored. Their probabilities are combined by triangular-weighted
overlap-add, then smoothed (9 frames). Hysteresis on P(event) uses enter 0.55 and exit 0.40, and segments shorter than 12 frames are dropped.
Each remaining segment takes the label with the highest mean probability. The *clip prediction* is the target-class segment with the most
evidence, measured as duration × confidence.

**Baseline B0** (`rules.py`). Hand-written rules on the same cues: umpire arm span or aspect for Wide, opposite
batter running for Leg Bye, pan × grass for Boundary. It is used when no trained model is available, and it is
reported in the evaluation as the baseline.

### 2.5 Visualisation and export

* Box colour encodes the role. Each label shows `#track_id Role role_conf | det det_conf`.
* The HUD banner shows the activity name, its confidence and a confidence bar, a colour-coded event
  indicator, and the last completed outcome. During a target event a border flashes in the event colour.
* The per-frame JSON and CSV schema is documented in [annotation_schema.md](annotation_schema.md). The per-detection
  `confidence` is `det_confidence × role_confidence`, and this score ranks boxes for role-aware mAP.

## 3. Data

### 3.1 Sources

The sources, licences and attribution are in [datasets.md](datasets.md). No broadcast footage is
redistributed. Public cricket datasets cover umpire signals and some event classes as images or short clips. None of them
provide per-frame role-labelled person tracks or leg-bye events, so these annotations must be created; see
§3.2.

Every number in this report therefore comes from **real** footage or images. Each source covers a different part of the problem:

| part | real data used | labels |
|---|---|---|
| Person detector, role classifier | Roboflow *Cricket Equipment Detection* (Public Domain): 72 club-match frames (×3 augmentations) from 9 recordings, filmed from behind the keeper | Role boxes (Batter → Striker, Non-Striker, Umpire, Wicket Keeper, Bowler/Fielder → Other), as polygons converted to boxes |
| Detector, roles, **tracking** (train + evaluation) | DeepSportradar Cricket Bowl Release (CC BY-NC-ND 4.0, research use): 1280×720 broadcast-style club videos; 5 of its annotated videos are used | Per-frame person boxes with persistent ids and roles (batsman / bowler / umpire / wicketkeeper / other) |
| Umpire-signal classifier | Kaggle *Cricket Umpire Signal Dataset* (MIT) + *Cricket Umpires Action Classification* (CC0; SNOW, Ravi et al. 2018): 702 images | wide / six / no-ball / out / no signal |
| Activity model | Kaggle *Cricket Videos of Legal, Wide, LBW and No Balls*: 239 broadcast delivery clips with audio | Per clip. Wide → wide; Legal, LBW and No-ball → normal |
| Openly licensed demo and extra activity clips | Wikimedia Commons club-match recordings by PattmanSport (CC BY 3.0) | None at source. Umpire-signal moments are mined automatically and **verified by eye**, then cut into labelled clips (`mine_commons_clips.py`) |
| Activity model (Boundary, extra Wide) | Wikimedia Commons one-delivery club videos by Acabashi (CC BY-SA 4.0): 29 clips from 14 Essex fixtures; plus 4 hand-cut clips from *This is cricket*, *This is batting* (Edward Fox) and *Adam Gilchrist MCG v India* (Nomadtales), CC BY-SA 3.0 | Per clip, from the uploader's title or description: four/six → boundary, "wide ball" → wide, other described deliveries → normal, dead balls skipped (`import_commons_club.py`). The 4 extra clips are labelled by eye (`add_commons_extra.py`) |

Coverage gaps, stated plainly: no public source provides labelled **Leg Bye** clips. Real **Boundary** clips (16) come only from
Wikimedia Commons; none was found by mining the PattmanSport recordings. DeepSportradar does not label the non-striker separately,
so evaluation on it merges non-striker into other.

### 3.2 Annotation methodology

No new frame-level annotation was created for the released models. The labels come from public
datasets and are converted by documented, deterministic scripts. Every mapping decision is listed here.

| source | original labels | conversion (script) | manual step |
|---|---|---|---|
| Roboflow Cricket Equipment | YOLO segmentation polygons, 12 classes | Polygon → tight box. Batter → striker, Non-Striker → non-striker, Umpire → umpire, Wicket Keeper → wicketkeeper, Bowler/Fielder → other. Equipment classes dropped (`import_roboflow_roles.py`) | None |
| DeepSportradar | Per-frame boxes with persistent ids and roles | batsman (the facing batter only) → striker; bowler/other → other. Role segments of one id share a track_id. A 500-frame window from the first "is bowling" event per test video (`import_deepsportradar.py`) | None |
| Kaggle deliveries | Folder label per clip | Wide → wide; Legal, LBW, No-ball → normal. The event spans the whole clip (`import_kaggle_deliveries.py`) | Pseudo-match grouping is automatic; spot checks confirmed the near-duplicate links |
| Umpire signals | Folder or file-name class | noball/no_ball → no_ball, six/sixes → six, no_action → no_signal (`train_umpire_signal.py`) | None |
| Wikimedia Commons (PattmanSport) | **None** | The umpire-signal CNN proposes moments; an 8-frame contact sheet is written per proposal (`mine_commons_clips.py scan`) | **Each proposal is verified by eye** and labelled wide / boundary / normal / reject. Of 18 proposals, 9 were accepted, all as normal. The verified labels are kept in `data/commons/review/*.csv` |
| Wikimedia Commons (Acabashi club videos) | Uploader's file title / description, one delivery per file | Keyword rules (`import_commons_club.py`); the description is kept in each annotation's `source_label` | None beyond the rules. Labels follow the uploader's own account of the delivery |

For new footage, [annotation_guidelines.md](annotation_guidelines.md) gives a full protocol: CVAT video tracks with roles, keyframes about every 10 frames, outcome
frame tags, leg byes checked against replays or the scorecard, and a 20 % second-annotator review. `convert_cvat.py` converts
those exports to the same schema. Aligning Cricsheet ball-by-ball records to identified broadcasts is the
recommended way to obtain exact Wide and Leg Bye outcome labels at scale.

### 3.3 Splits

`scripts/make_splits.py` splits **by match**. All clips of a match share players, kits, ground and
camera set-up, so a frame-level or clip-level split would leak. Among 2,000 random grouped partitions
(60/20/20 by match), the script keeps the one whose per-split class histogram is closest to the global one.

`scripts/validate_splits.py` checks four things and fails on hard violations:

* each video is in exactly one split;
* no match_id appears in two splits;
* no identical file appears in two splits;
* there are no near-duplicate frames across splits, judged by 64-bit dHash with Hamming distance ≤ 4. This catches the same footage re-uploaded under another id.

It also reports class coverage per split.

The Kaggle clips carry no match ids, and the dataset's own train/test folders leak: 15 clip groups appear in both, and
mirrored copies (`*_mirr`) cross folders. `import_kaggle_deliveries.py` therefore builds **pseudo-matches** with union-find. Two clips are linked if:

* one is a mirrored copy of the other;
* both have the same resolution and HSV colour-histogram Bhattacharyya distance < 0.3; or
* any pair of their frames has mirror-invariant dHash Hamming distance ≤ 5, at any resolution.

This gives 40 groups, split 24/8/8, with mirrored copies used in train only. `validate_splits.py` then passes with no cross-split near-duplicate frames.
The Roboflow images are split by recording: augmented copies stay with their source frame, and val/test keep one copy each. The signal images are
grouped by dHash, which also catches images present in both Kaggle sets.

## 4. Training

| model | init | data | schedule |
|---|---|---|---|
| Detector | YOLO11n, COCO | 668 real train images: 132 Roboflow + 536 DeepSportradar frames (every 40th frame of 2 train videos); single class "person" | Stage 1 only, backbone frozen (10 layers): AdamW, 10 epochs, 640 px, CPU. The stage-2 unfrozen run was killed by an out-of-memory event and is not part of the release | Stage 1: backbone frozen (10 layers), AdamW lr 3e-3, cosine. Stage 2: all layers unfrozen, lr ×0.3. Mosaic 0.5, flips, scale jitter |
| RoleNet | MobileNetV3-Small, ImageNet | GT person crops, padded 25 % and randomly re-cropped to about 10 % padding to simulate detector jitter | AdamW lr 5e-4 (backbone ×0.2), class-balanced sampling, label smoothing 0.05, geometry dropout 0.2. No hue jitter, because kit colour is a cue. Early stopping on val macro-F1 |
| Umpire-signal CNN | MobileNetV3-Small, ImageNet | 487 train / 111 val / 104 test real signal images (grouped split) | AdamW lr 5e-4 (backbone ×0.3), class-balanced sampling, crop, flip, brightness and down-scale blur augmentation, 15 epochs |
| ActivityNet | Random init over a frozen ImageNet encoder | Cached features from the trained perception stack | AdamW lr 1e-3, cosine, class-weighted CE, feature noise and cue dropout. Early stopping on val macro-F1 |

All random seeds are fixed (42). Each training script writes `val_metrics.json` next to its checkpoint.

## 5. Results

All numbers come from **real** footage or images. Each is measured on data held out by group (match, recording or
pseudo-match) from everything used in training. Test sets are small, so the confidence intervals are wide. The
full reports are in `outputs/eval_real/` (`metrics.md`, `metrics.json` and confusion-matrix PNGs).

### 5.1 Component models (validation / held-out test)

| model | data | metric |
|---|---|---|
| Person detector (YOLO11n, COCO → real) | Validation: Roboflow val (16 images) + DeepSportradar val video (218 frames) | **mAP@0.5 0.938, mAP@0.5:0.95 0.649**. The first detector, trained on Roboflow only, scored 0.853 / 0.492 |
| Umpire-signal CNN | Grouped test split, 104 images | macro-F1 **0.77**, accuracy 0.83. F1 by class: **wide 0.89**, **six 0.90**, no-ball 0.94, out 0.53, no signal 0.60. 420 of the 702 images were near-duplicates across the two source sets and were grouped before splitting |
| RoleNet | Validation: Roboflow val + DeepSportradar val crops (1,170) | macro-F1 0.63. F1 by class: umpire 0.91, non-striker 0.81 (n = 16), other 0.70, striker 0.65, wicketkeeper 0.07. The first RoleNet, trained on Roboflow only, scored 0.42 |
| ActivityNet | Combined val: 16 Kaggle + 7 Commons clips (14 normal, 6 wide, 3 boundary) | macro-F1 **0.84** over normal / wide / boundary. F1: normal 0.92, wide 0.83, boundary 0.75 (all 3 recalled) |

### 5.2 Activity classification: combined real test clips (10 Kaggle + 5 Commons)

The released ActivityNet is trained on the combined set (`make_combined_activity_set.py`): Kaggle keeps its grouped
pseudo-match split, and Commons clips are split by fixture or source video, so no fixture appears in two splits. Train / val / test
hold 217 / 23 / 15 clips. No-ball clips are oversampled ×3 in training. Clip-level results (`eval_activity_clips.py`):

| test set | model | macro-F1 | accuracy | wide P / R / F1 | boundary P / R / F1 | normal P / R / F1 |
|---|---|---|---|---|---|---|
| All 15 clips (8 normal, 4 wide, 3 boundary) | **Combined ActivityNet** | **0.729** | 0.73 | 0.60 / 0.75 / 0.67 | 0.60 / **1.00** / 0.75 | 1.00 / 0.63 / 0.77 |
| All 15 clips | Previous model (Kaggle-only) | 0.400 | 0.53 | | 0.00 / 0.00 / 0.00 | |
| Kaggle 10 clips (7 normal, 3 wide) | **Combined ActivityNet** | **0.792** | 0.80 | 0.60 / **1.00** / 0.75 | n/a | 1.00 / 0.71 / 0.83 |
| Kaggle 10 clips | Previous model (Kaggle-only) | 0.697 | 0.70 | 0.50 / 1.00 / 0.67 | n/a | 1.00 / 0.57 / 0.73 |
| Kaggle 10 clips | Rule baseline B0 (same cues, including the umpire-signal CNN) | 0.600 (target view) | 0.70 | 0.50 / 0.33 / 0.40 | n/a | n/a |

On the Kaggle clips, frame-level macro-F1 is 0.71. The 2 Kaggle errors are **no-ball** clips predicted as wide. The umpire's
no-ball signal is one arm held horizontally, which looks like half of the wide signal, and those clips are labelled `normal`.
The previous model misread three no-balls; the new one gets one of them right (no-ball oversampling is one change, but no ablation isolates its effect). The 2 Commons errors are the one Commons wide test
clip (predicted boundary) and the Gilchrist broadcast clip (normal, predicted boundary). The previous model predicted
wide for every Commons clip. With 15 test clips, one changed prediction moves macro-F1 by about 0.07, so the confidence
intervals are wide. The model's mean modality attention on the Kaggle test clips is visual 0.78, cues 0.00, audio 0.21.

**Leg Bye.** No real labelled clip could be found (§3.1 and datasets.md). The model supports the class and the decoding
and HUD handle it, but **it is not evaluated on real footage**. **Boundary** is evaluated on only 3 real test clips, all
from Commons club fixtures.

### 5.3 Detection, roles and tracking: DeepSportradar broadcast test videos (2 videos × 500 frames, 7,498 GT boxes, 24 identities)

| metric | value |
|---|---|
| Person AP@0.5 / AP@0.5:0.95 (class-agnostic) | **0.944 / 0.731** |
| Role mAP@0.5 / mAP@0.5:0.95 (4 roles; non-striker merged into other, because DeepSportradar does not label it) | 0.464 / 0.387 |
| AP@0.5 by role | **umpire 0.990**, other 0.831, striker 0.020, wicketkeeper 0.015 |
| **MOTA / MOTP (IoU) / IDF1** | **0.937 / 0.885 / 0.855** |
| ID switches / fragmentations / FP / FN | 26 / 24 / 112 / 332 |
| Predicted vs GT identities | 25 vs 24 |

Tracking and person detection are strong on real broadcast video. The **striker and wicketkeeper roles fail** on this
footage. A diagnosis on GT boxes, sampled every 25 frames, shows why:

* The pitch segmenter found the pitch in **0 %** of frames. These pitches are pale green and white rather than tan, so the geometric cue that
  separates the batter from the keeper behind him is unavailable.
* RoleNet appearance alone gets umpires right 40 of 40, but strikers only 14 of 40 and keepers 4 of 32. Striker and keeper wear the same pads and
  helmets and stand at the same end. Most of their boxes are predicted as non-striker or other.

The remedy is a learned pitch and crease keypoint model, which would replace the colour segmentation (§7, future work).

### 5.4 Image-level roles: Roboflow held-out recordings (12 images, 2 recordings)

| variant | person AP@0.5 | role mAP@0.5 / @0.5:0.95 | AP@0.5 by role |
|---|---|---|---|
| Full (RoleNet + geometry + constraints) | 0.815 | **0.410 / 0.324** | umpire 1.000, other 0.122, striker 0.109 |
| Ablation: geometry prior + constraints only | 0.819 | 0.035 / 0.014 | close to 0 for every role |

The ablation shows that, on real footage, the learned appearance model carries the role decision. The hand-designed geometry
prior alone does not.

### 5.5 Openly licensed demo clips (Wikimedia Commons, CC BY)

Two verified normal deliveries from the Buderim recording are processed in
`outputs/videos/real_demo_commons_cc_by.mp4`. Their predicted labels are listed in `outputs/videos/README.md`.

### 5.6 What the PDF's scenarios are demonstrated on

| scenario | real processed video | real quantitative evidence |
|---|---|---|
| Wide | ✅ Kaggle test wides (`real_demo_kaggle_test.mp4`) | Activity wide recall 1.00 on Kaggle test, 0.75 on the combined test; signal-CNN wide F1 0.89 |
| Leg Bye | ❌ No real labelled footage found | None (class implemented, not evaluated) |
| Boundary | ⚠️ Real Commons clips (CC BY-SA), not yet rendered as a demo video | Activity boundary recall 1.00 on 3 test clips (§5.2); signal-CNN *six* F1 0.90 |
| Player detection, roles, tracking | ✅ All demo videos | §5.3 and §5.4 |


## 6. Assumptions, failure modes and limitations

* **The main camera view is assumed for roles.** The geometric prior assumes the end-on view with the striker at the far (top) end
  (`roles.striker_end`). In side-on, reverse-angle or close-up shots the pitch is not found, the prior
  becomes flat, and roles depend on the CNN alone. Striker and non-striker look identical in kit, so in
  those shots the two are often confused.
* **Pitch segmentation depends on colour.** Very green or dark pitches, heavy shadows, or a pitch covered by
  advertising logos can break the HSV mask. The HSV range is configurable. A learned pitch or crease
  keypoint model is the natural replacement.
* **Bat contact versus pad contact (Leg Bye).** At 25 fps and broadcast resolution, contact with the pad or the
  bat is usually not visible. The model uses the observable consequence (no shot played, the batters run)
  and the scene context. It will confuse leg byes with *byes* (no body contact) and with quick singles
  off a defensive bat. Ball tracking, or audio for the sound of bat on ball, would be needed to separate them reliably.
* **Wide versus the umpire's other signals.** The arm-span and aspect cues fire for any arms-out pose, and the arm-span scan can be fooled by a
  busy background (advertising boards, crowd) at shoulder height. The no-ball
  signal is one arm. The bye signal is one raised open hand, and four is a waving arm. These are partly separable by aspect and duration only. A
  pose model, for example YOLO11-pose keypoints on the umpire track, would make this explicit.
* **Boundary versus a long chase.** A ball chased to the rope and stopped looks like a boundary
  until the umpire's signal or the scoreboard graphic. The model has seen neither, so OCR of the score
  overlay is an easy future cue.
* **Camera cuts.** Hard cuts are detected, but dissolves and wipes in replays are not. Track IDs are not
  re-identified across cuts, by design. A player who reappears after a replay gets a new ID.
* **Occlusion.** The bowler's-end umpire often hides the non-striker. ByteTrack's low-score stage and
  the lost-track buffer (1 s) cover short occlusions. Longer ones produce a new ID, which shows up as fragmentation in the metrics.
* **Offline activity decoding.** Activity labels use the whole clip: the windows are bidirectional and the
  overlap-add looks ahead. For a live stream the same model can run causally with about 2.6 s latency, at
  some cost in boundary accuracy.
* **Striker versus wicketkeeper on unfamiliar pitches.** See §5.3. The colour-based pitch segmenter fails on green or white
  pitches, and appearance alone cannot separate the two padded players at the far end.
* **No-ball signals read as wide.** See §5.2. A dedicated no-ball class in the activity model (the signal CNN already has one) and
  more no-ball training clips would address this.
* **Small real datasets.** Role crops come from 5 Roboflow recordings and 3 DeepSportradar videos. Role and tracking test sets are 12 images and 2 videos. The activity model has 217 training clips:
  187 from one broadcast series and 30 from Commons. Test sets are small (15 activity clips, 3 of them Boundary; 12 role images), so every metric carries a wide confidence interval.
  Leg Bye is untested on real footage.
* **Label noise in Kaggle "normal".** Legal, LBW and No-ball deliveries are merged into "normal". A no-ball clip contains
  a one-arm umpire signal, which is a hard negative for Wide.

## 7. Development iterations

1. **Detector-only roles were rejected in design.** A 5-class YOLO role detector was considered first. It
   would need the same person to be "striker" and then "non-striker" after a run, with identical
   appearance. That is a contextual decision, not a visual one, so the detector became single-class and
   roles moved to a module that uses geometry and time.
2. **On real footage, the pitch prior was weaker than expected.** The HSV pitch segmentation found the pitch in only 3.8 % of sampled
   Kaggle broadcast frames, where tight framing cuts the pitch, and in 12 % of the Roboflow frames, which have a reverse angle and a worn club pitch.
   Geometry-only role accuracy on real crops was 21–41 %, near chance. Two changes followed. First, when the pitch is not
   segmented, the prior now uses the typical end-on pitch position and is *tempered* (p^0.35), so it informs but never
   dominates. Second, the learned RoleNet carries the real role decisions. The image ablation in §5 shows the difference.
3. **Per-frame argmax roles flickered**, and two adjacent batters were both labelled striker. Two changes fixed this:
   the per-track EMA in log space and the Hungarian assignment with role capacities and stickiness.
4. **Tracks were glued across camera cuts**, so a replay close-up inherited the ID and role of a far
   player. A scene-cut detector now resets tracker, role memory and pitch estimate.
5. **The activity model lacked a "nothing happened" output.** Training only on the three targets forced every delivery into a target class.
   The helper classes Normal and No Event were added, with background-window sampling and the 5-class and
   target-view evaluation.
6. **The wide cue had to be replaced.** During development, before any real footage was available, a simulated
   test-clip generator was used; it has since been removed from the release. On those clips, the first activity model used the umpire's bbox aspect as its only wide
   cue. It reached a validation macro-F1 of 0.62, and Wide was confused with Normal. Diagnosis on a
   wide clip showed the ground-truth umpire box had aspect 1.3 with arms out, while the fine-tuned
   detector's box stayed at 0.38. The detector had learned a tight torso box, because the arms-out pose
   appears in only about 40 of 330 training images. The tracker passed the detector's box through
   unchanged, so the error was in detection, not tracking. Instead of relying on box extent, the
   direct arm-span measurement above was added. It is about 0.75 during the signal and 0.31–0.45
   otherwise. The features were re-extracted and the model retrained; the results are in §5.
7. **The Roboflow labels were polygons.** The first import produced 0 role boxes, because the YOLO-format label lines hold
   segmentation polygons, not 5-field boxes. They are now converted to tight boxes.
8. **The Kaggle splits leaked.** See §3.3. The first two grouping attempts still left near-duplicate pairs across splits,
   because hashes were only compared within one resolution. Cross-resolution, mirror-invariant hashing fixed it.
9. **A learned wide/six detector replaced hand-made arm cues as the main evidence.** The arm-span heuristic is fooled by
   busy backgrounds in real broadcasts. A CNN trained on real umpire-signal images (test macro-F1 0.77; wide F1 0.89, six F1 0.90)
   now provides P(wide) and P(six) cues. The same classifier mines unlabelled Commons footage for real wide and boundary moments.
10. **The first real detector over-fitted.** Trained on 132 Roboflow images, it reached val mAP@0.5 0.853. On DeepSportradar
   broadcasts it boxed groups of players as one person and fired on a logo, giving person AP 0.13 and MOTA −0.05. Adding 536 DeepSportradar
   frames raised person AP to 0.944 and MOTA to 0.937 on the held-out DeepSportradar videos.
11. **Class weighting broke on real data.** The Kaggle training set has no no_event, leg_bye or boundary windows. Inverse-frequency
   weights with a floor of 1 gave those *absent* classes the largest weights, and label smoothing then pushed all predictions onto
   them (val macro-F1 0). Weights are now computed over the classes present only.
12. **Commons mining.** Most proposals were false positives: the umpire adjusting his hat, or a distant view. Every one was verified by eye before use.
13. **A rule baseline came before the learned model.** Hand-written cue rules (B0) came first. They show which cues carry the
   signal, and the learned BiGRU is compared against them in the evaluation.

Future work:

* more labelled real data, especially Leg Bye, Boundary and per-frame tracks; importing more one-delivery Commons uploads and mining the remaining Commons recordings are the cheapest next steps;
* umpire pose keypoints, as in jaya6400/cricket-drs-ai (YOLO11-pose);
* ball detection and tracking, e.g. the classical bounce-point method of uditarora/cricket-umpire-assistance, to judge wides by the ball's line;
* OCR of the scoreboard;
* end-to-end fine-tuning of a video backbone (VideoMAE or X3D) once enough labelled clips exist;
* a learned pitch-keypoint model;
* appearance-based re-identification across cuts.

## 8. Acknowledgements

* Ultralytics YOLO11 (AGPL-3.0) for detector training and inference.
* torchvision MobileNetV3-Small with ImageNet weights.
* ByteTrack (Zhang et al., ECCV 2022), SORT and DeepSORT (Bewley et al., 2016; Wojke et al., 2017).
* CLEAR-MOT (Bernardin & Stiefelhagen, 2008), IDF1 (Ristani et al., 2016), and COCO evaluation (Lin et al., 2014).
* Public cricket datasets listed in [datasets.md](datasets.md), in particular the SNOW umpire-pose dataset
  (Ravi et al., 2018) and the CEA benchmark (Hussain et al., 2024).
