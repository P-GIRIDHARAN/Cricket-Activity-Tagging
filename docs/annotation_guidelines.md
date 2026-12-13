# Annotation guidelines

These are the rules for labelling real broadcast footage. The tool is CVAT (self-hosted or app.cvat.ai). Use the
"CVAT for video 1.1" export, then run `scripts/convert_cvat.py`.

## Project set-up in CVAT

* **Track labels (rectangle):** `striker`, `non_striker`, `umpire`, `wicketkeeper`, `other`.
* **Tag labels:** `wide`, `leg_bye`, `boundary`, `normal`.
* Create one task per clip. Name the task `<match_id>_<clip_no>`, e.g. `m03_c07`.

## Clip selection

* One clip covers one delivery, from roughly 2 s before the bowler's delivery stride until the outcome is
  complete, plus about 1 s. Keep the following replay or close-up if it is in the source; the scene-cut
  logic handles it.
* Record the **match** of every clip. Clips from one match share players, kit, ground and camera
  set-up, so they must stay in the same split.
* Aim for a balanced class distribution per match where the footage allows. Include `normal`
  deliveries (dot balls and runs off the bat) and between-ball footage. Without these helper classes the
  model calls every delivery a wide, leg bye or boundary.

## Bounding boxes

* Box **every visible person on the playing area**: players, both on-field umpires, and substitutes
  or staff who walk on. Do not box spectators in the stands or people on graphics or replays shown in
  picture-in-picture.
* Boxes are tight around the visible body, including helmet, pads and the bat when held close to the body.
  A bat extended in a shot is excluded.
* A person smaller than 10 px in height is skipped. A person more than 60 % occluded gets
  `occluded = true`.
* Use the CVAT *track* mode with keyframes about every 10 frames, plus an extra keyframe at every
  change of direction, and check the interpolation. Mark `outside` when a person leaves the frame.
* After a camera cut, start new tracks. Identities are defined within a shot.

## Role rules

| role | rule |
|---|---|
| Striker | The batter at the end where the bowler is delivering *to*, from the start of the delivery until the ball is dead. During runs the label stays on the same person, even as they reach the other end |
| Non-Striker | The other batter |
| Wicketkeeper | The fielder wearing keeping gloves and pads, standing behind the striker's stumps |
| Umpire | Both on-field umpires: the one at the bowler's end and the one at square leg. Third or TV umpires are never on the field |
| Other Person | The bowler, the fielders, substitutes, and any staff on the field |

## Event rules

| event | start | end | notes |
|---|---|---|---|
| `wide` | bowler's delivery stride | end of the umpire's arms-out signal | Label it even when the signal is not visible but the scoreboard or commentary confirms the wide |
| `leg_bye` | delivery stride | batters complete their last run, or the ball is dead | The ball hits pad or body, not the bat, and runs are taken. Check the replay or scorecard, because bat and pad contact are often indistinguishable at broadcast resolution |
| `boundary` | delivery stride | ball crosses the rope, or the umpire's signal | Fours and sixes are both `boundary` |
| `normal` | delivery stride | ball dead | Dot balls and runs off the bat. A helper class |

A second annotator reviews about 20 % of clips. Event boundaries must agree within ±5 frames,
and box IoU must be at least 0.7. Clips that disagree are re-annotated.

## Provenance

Every clip must have an entry in `configs/data_sources.yaml` with its licence and attribution.
`scripts/download_data.py` refuses entries without a licence.
