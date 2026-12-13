"""Unit tests for the model-free parts of the pipeline (run: pytest -q)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.activity_classification.features import CUE_DIM, CUE_NAMES, arm_span  # noqa: E402
from src.activity_classification.rules import rule_based_probs  # noqa: E402
from src.activity_classification.temporal import decode, gather_windows, overlap_add, window_starts  # noqa: E402
from src.evaluation.activity_metrics import full_and_target_reports  # noqa: E402
from src.evaluation.detection_metrics import average_precision, evaluate_detection  # noqa: E402
from src.evaluation.tracking_metrics import clear_mot  # noqa: E402
from src.export.writers import CSV_FIELDS, write_csv, write_json  # noqa: E402
from src.role_classification.geometry import PitchGeometry, geometric_features, geometric_prior  # noqa: E402
from src.role_classification.role_assigner import RoleAssigner  # noqa: E402
from src.tracking.byte_tracker import ByteTracker  # noqa: E402
from src.utils.boxes import iou_matrix  # noqa: E402
from src.utils.labels import ACTIVITY_CLASSES, ROLE_CLASSES, normalize_activity, normalize_role  # noqa: E402

TRACK_CFG = {"track_high_thresh": 0.45, "track_low_thresh": 0.1, "new_track_thresh": 0.5, "match_thresh": 0.8, "track_buffer": 30}


def test_iou():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-6)


def test_tracker_keeps_ids_and_survives_low_score_frames():
    trk = ByteTracker(TRACK_CFG)
    ids_per_frame = []
    for t in range(30):
        score_a = 0.9 if t not in (10, 11, 12) else 0.2      # occlusion -> low score, handled by 2nd stage
        dets = np.array([[10 + 2 * t, 50, 30 + 2 * t, 100, score_a], [200 - t, 40, 220 - t, 95, 0.85]])
        ids_per_frame.append(sorted(tr.track_id for tr in trk.update(dets)))
    assert ids_per_frame[-1] == ids_per_frame[2]
    assert len({i for ids in ids_per_frame for i in ids}) == 2


def test_tracker_reset_on_cut_gives_new_ids():
    trk = ByteTracker(TRACK_CFG)
    d = np.array([[10, 10, 50, 100, 0.9]])
    first = trk.update(d)[0].track_id
    trk.start_new_shot()
    assert trk.update(d)[0].track_id != first


def test_geometry_prior_prefers_expected_roles():
    geo = PitchGeometry(np.array([500.0, 200.0]), np.array([500.0, 500.0]), 40.0)
    boxes = np.array([
        [490, 170, 510, 215],   # striker: at striker's crease
        [490, 120, 510, 160],   # keeper: behind striker's stumps
        [520, 460, 540, 495],   # non-striker: bowler's end
        [900, 170, 920, 210],   # far out: other
    ])
    pri = geometric_prior(geometric_features(boxes, geo, 1280, 720))
    assert ROLE_CLASSES[int(np.argmax(pri[0]))] == "striker"
    assert ROLE_CLASSES[int(np.argmax(pri[1]))] == "wicketkeeper"
    assert ROLE_CLASSES[int(np.argmax(pri[2]))] in ("non_striker", "umpire")
    assert ROLE_CLASSES[int(np.argmax(pri[3]))] in ("other", "umpire")


def test_role_assigner_enforces_capacities():
    ra = RoleAssigner({"capacities": {"striker": 1, "non_striker": 1, "wicketkeeper": 1, "umpire": 2}}, None)
    geo = PitchGeometry(np.array([500.0, 200.0]), np.array([500.0, 500.0]), 40.0)
    boxes = np.array([[490, 170, 510, 215], [492, 172, 512, 214], [494, 171, 514, 216]], float)  # three "strikers"
    res = ra.assign(np.zeros((720, 1280, 3), np.uint8), [1, 2, 3], boxes, geo)
    assert sum(r.role == "striker" for r in res) == 1


def test_windows_and_decode_produce_segment():
    S, T = 60, 16
    starts = window_starts(S, T, 4)
    assert starts[0] == 0 and starts[-1] == S - T
    probs = np.zeros((len(starts), len(ACTIVITY_CLASSES)), np.float32)
    for i, s in enumerate(starts):
        centre = s + T // 2
        probs[i, ACTIVITY_CLASSES.index("wide" if 20 <= centre <= 40 else "no_event")] = 1.0
    step = overlap_add(probs, starts, T, S)
    labels, conf, segs = decode(step, 2, S * 2, {"min_segment_frames": 6, "smoothing_frames": 3})
    assert len(segs) == 1 and segs[0].label == "wide"
    assert labels[60] == ACTIVITY_CLASSES.index("wide")
    assert gather_windows(np.zeros((5, 3)), [0], 8).shape == (1, 8, 3)


def test_rule_baseline_detects_wide_signal():
    cues = np.zeros((40, CUE_DIM), np.float32)
    cues[10:30, CUE_NAMES.index("umpire_arm_span")] = 1.0   # umpire arms out
    p = rule_based_probs(cues)
    assert ACTIVITY_CLASSES[int(np.argmax(p[20]))] == "wide"


def test_arm_span_detects_extended_arms():
    frame = np.full((200, 300, 3), (60, 140, 60), np.uint8)          # grass
    box = np.array([140, 80, 160, 140], float)                        # person, h = 60
    frame[80:140, 140:160] = 240                                      # body
    assert arm_span(frame, box, np.zeros((0, 4))) < 0.1
    frame[92:98, 110:190] = 240                                       # both arms out (30 px each side)
    assert arm_span(frame, box, np.zeros((0, 4))) == pytest.approx(1.0, abs=0.1)


def test_ap_perfect_and_detection_eval():
    assert average_precision(np.array([0.9, 0.8]), np.array([True, True]), 2) == pytest.approx(1.0)
    gt = {0: [([0, 0, 10, 10], "striker"), ([20, 20, 30, 30], "umpire")]}
    pred = {0: [([0, 0, 10, 10], "striker", 0.9), ([20, 20, 30, 30], "other", 0.8)]}
    r = evaluate_detection([(gt, pred)])
    assert r["per_class"]["striker"]["AP50"] == pytest.approx(1.0)
    assert r["per_class"]["umpire"]["recall"] == 0.0
    assert r["person_AP50"] == pytest.approx(1.0)


def test_clear_mot_counts_id_switch():
    gt = {f: [(1, [0, 0, 10, 10])] for f in range(4)}
    pred = {0: [(7, [0, 0, 10, 10])], 1: [(7, [0, 0, 10, 10])], 2: [(8, [0, 0, 10, 10])], 3: [(8, [0, 0, 10, 10])]}
    m = clear_mot(gt, pred)
    assert m["ID_switches"] == 1
    assert m["MOTA"] == pytest.approx(0.75)
    assert m["IDF1"] == pytest.approx(0.5)


def test_activity_report_views():
    rep = full_and_target_reports(["wide", "boundary", "normal"], ["wide", "normal", "normal"])
    assert rep["target"]["per_class"]["wide"]["f1"] == 1.0
    assert "other_event" in rep["target"]["classes"]


def test_label_normalisation():
    assert normalize_role("Non-Striker") == "non_striker"
    assert normalize_role("Other Person") == "other"
    assert normalize_activity("Leg Bye") == "leg_bye"
    assert normalize_activity("six") == "boundary"


def test_export_schema(tmp_path):
    frames = [{"frame_index": 0, "timestamp": 0.0, "scene_cut": False, "event": {"label_key": "wide", "confidence": 0.8},
               "detections": [{"track_id": 3, "bbox": [1, 2, 3, 4], "role_key": "umpire", "confidence": 0.7,
                               "role_confidence": 0.9, "det_confidence": 0.78}]},
              {"frame_index": 1, "timestamp": 0.04, "scene_cut": False, "event": {"label_key": "no_event", "confidence": 0.6}, "detections": []}]
    result = {"video": {"path": "x.mp4", "fps": 25.0, "width": 10, "height": 10, "num_frames": 2}, "models": {},
              "clip_prediction": ("wide", 0.8), "events": [], "frames": frames}
    write_json(tmp_path / "a.json", result)
    write_csv(tmp_path / "a.csv", frames)
    d = json.loads((tmp_path / "a.json").read_text())
    det = d["frames"][0]["detections"][0]
    assert set(det) >= {"track_id", "bbox", "role", "confidence"} and det["role"] == "Umpire"
    assert d["frames"][0]["event"]["label"] == "Wide"
    lines = (tmp_path / "a.csv").read_text().strip().splitlines()
    assert lines[0].split(",") == CSV_FIELDS and len(lines) == 3


def test_deepsportradar_role_mapping():
    import importlib.util
    spec = importlib.util.spec_from_file_location("dsr", Path(__file__).resolve().parents[1] / "scripts" / "import_deepsportradar.py")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    dsr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dsr)
    persons = [{"id": "1", "role": "batsman", "box": [100, 100, 130, 200, 0]},
               {"id": "2", "role": "wicketkeeper", "box": [100, 60, 130, 140, 0]},
               {"id": "3", "role": "bowler", "box": [300, 300, 330, 400, 0]},
               {"id": "4", "role": "umpire", "box": [400, 300, 430, 400, 0]}]
    roles = {pid: r for pid, r, _ in dsr.frame_roles(persons, {})}
    assert roles == {"1": "striker", "2": "wicketkeeper", "3": "other", "4": "umpire"}


def test_widened_signal_crop_includes_arms():
    from src.role_classification.umpire_signal import widened_crop
    frame = np.zeros((400, 600, 3), np.uint8)
    c = widened_crop(frame, [280, 100, 320, 300])  # narrow torso box, 200 px tall
    assert c.shape[1] >= 1.25 * 200 and c.shape[0] > 190
