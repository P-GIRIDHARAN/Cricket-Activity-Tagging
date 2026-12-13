"""Mine labelled delivery clips from long, openly licensed, UNLABELLED match recordings
(Wikimedia Commons, "Category:Videos of cricket"; see docs/datasets.md).

Long club-match videos carry no event labels. This script turns them into labelled clips in
two human-in-the-loop steps:

  1. scan    sample the video at ~3 fps, detect people, and score every person with the
             umpire-signal classifier (crops widened so that extended arms are included). Peaks of
             P(wide) and P(six) become *candidates*; a set of random low-signal moments is added as
             candidates for normal deliveries or no event. For each candidate a contact sheet (8 frames
             from t-6 s to t+2 s) is written for manual verification, together with a review CSV.
  2. export  read the review CSV after a human has filled in the `verified_label` column
             (wide / boundary / normal / no_event / reject) and cut each accepted window into a clip
             (H.264 + AAC audio), writing an annotation in the standard schema. Each source video is
             one match group, so a grouped split never separates clips of one match.

    python scripts/mine_commons_clips.py scan   --video data/raw/commons/x.webm --match-id commons_x
    python scripts/mine_commons_clips.py export --review data/commons/review/commons_x.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from src.detection import PersonDetector
from src.role_classification.umpire_signal import SIGNAL_CLASSES, UmpireSignalClassifier, widened_crop
from src.utils.config import REPO_ROOT, load_yaml, resolve, select_device
from src.utils.video import probe as probe_video

PRE_S, POST_S = 6.0, 2.0
# local file name -> words that identify its Wikimedia Commons file page (for licence + attribution)
SOURCE_KEYWORDS = {
    "buderim_2015_16_day2.webm": ["buderim second division premiers 2015-16"],
    "nambour_v_usc_2021_22_r15.webm": ["nambour v usc", "division 3 round 15"],
}  # the delivery precedes the umpire's signal


def peaks(t, s, thr, min_gap):
    order = np.argsort(-s)
    keep = []
    for i in order:
        if s[i] < thr:
            break
        if all(abs(t[i] - t[j]) >= min_gap for j in keep):
            keep.append(i)
    return sorted(keep, key=lambda i: t[i])


def contact_sheet(path, t0, fps, out):
    cap = cv2.VideoCapture(str(path))
    tiles = []
    for dt in np.linspace(-PRE_S, POST_S, 8):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int((t0 + dt) * fps)))
        ok, f = cap.read()
        f = cv2.resize(f, (480, 270)) if ok else np.zeros((270, 480, 3), np.uint8)
        cv2.putText(f, f"{dt:+.1f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(f)
    cap.release()
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    cv2.imwrite(str(out), sheet)


def scan(args):
    cfg = load_yaml(args.config)
    cfg["detector"]["device"] = select_device(args.device or cfg["detector"].get("device", "auto"))
    wdir = resolve(args.weights_dir or cfg.get("weights_dir", "weights"))
    det = PersonDetector(cfg["detector"], wdir)
    sig = UmpireSignalClassifier.load(resolve("umpire_signal/signal_net.pt", wdir), cfg["detector"]["device"])
    if sig is None:
        raise SystemExit("train the umpire-signal classifier first (scripts/train_umpire_signal.py)")
    meta = probe_video(resolve(args.video))
    fps = meta.fps
    step = max(1, int(round(fps / args.sample_fps)))
    cap = cv2.VideoCapture(str(resolve(args.video)))
    ts, pw, ps = [], [], []
    k = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if k % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            boxes = det.detect(frame)
            boxes = boxes[(boxes[:, 3] - boxes[:, 1]) > 0.08 * frame.shape[0]] if len(boxes) else boxes
            probs = sig.predict([widened_crop(frame, b) for b in boxes]) if len(boxes) else np.zeros((0, len(SIGNAL_CLASSES)))
            ts.append(k / fps)
            pw.append(probs[:, SIGNAL_CLASSES.index("wide")].max() if len(probs) else 0.0)
            ps.append(probs[:, SIGNAL_CLASSES.index("six")].max() if len(probs) else 0.0)
            if len(ts) % 500 == 0:
                print(f"  {k / fps / 60:5.1f} min scanned", flush=True)
        k += 1
    cap.release()
    t, pw, ps = np.array(ts), np.array(pw), np.array(ps)
    # smooth over ~1 s: a real signal is held, a single-frame spike is noise
    ker = np.ones(3) / 3
    pw_s, ps_s = np.convolve(pw, ker, "same"), np.convolve(ps, ker, "same")
    cands = [(t[i], "wide", pw_s[i]) for i in peaks(t, pw_s, args.thr, 15.0)][: args.max_per_class]
    cands += [(t[i], "boundary", ps_s[i]) for i in peaks(t, ps_s, args.thr, 15.0)][: args.max_per_class]
    rng = np.random.default_rng(0)
    low = np.flatnonzero((pw_s < 0.2) & (ps_s < 0.2) & (t > PRE_S) & (t < t[-1] - POST_S))
    for i in rng.choice(low, size=min(args.num_random, len(low)), replace=False):
        if all(abs(t[i] - c[0]) > 15 for c in cands):
            cands.append((t[i], "normal?", 0.0))
    out = REPO_ROOT / "data/commons/review"
    (out / args.match_id).mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{args.match_id}_scores.npz", t=t, p_wide=pw, p_six=ps)
    rows = []
    for j, (tc, kind, score) in enumerate(sorted(cands)):
        sheet = out / args.match_id / f"cand{j:03d}_{kind.strip('?')}_{tc:07.1f}s.jpg"
        contact_sheet(resolve(args.video), tc, fps, sheet)
        rows.append({"cand": j, "video": args.video, "match_id": args.match_id, "time_s": f"{tc:.1f}", "proposed": kind,
                     "score": f"{score:.3f}", "sheet": str(sheet.relative_to(REPO_ROOT)).replace("\\", "/"), "verified_label": ""})
    with open(out / f"{args.match_id}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} candidates -> {out / (args.match_id + '.csv')}  (fill in verified_label, then run export)")


def export(args):
    out_v = REPO_ROOT / "data/commons/clips"
    out_a = REPO_ROOT / "data/commons/annotations"
    out_v.mkdir(parents=True, exist_ok=True)
    out_a.mkdir(parents=True, exist_ok=True)
    md = json.load(open(REPO_ROOT / "data/raw/commons/commons_metadata.json"))
    lic = {}
    for p in md["query"]["pages"].values():
        em = p["imageinfo"][0].get("extmetadata", {})
        lic[p["title"]] = (em.get("LicenseShortName", {}).get("value", ""), p["imageinfo"][0].get("descriptionurl", ""))
    n = 0
    for r in csv.DictReader(open(resolve(args.review))):
        lab = r["verified_label"].strip().lower()
        if lab not in ("wide", "boundary", "normal", "no_event", "leg_bye"):
            continue
        t = float(r["time_s"])
        vid = f"{r['match_id']}_t{int(round(t)):05d}_{lab}"
        dst = out_v / f"{vid}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, t - PRE_S):.2f}", "-i", str(resolve(r["video"])),
                        "-t", f"{PRE_S + POST_S:.2f}", "-vf", "scale=-2:720", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                        "-c:a", "aac", "-ac", "1", str(dst)], check=True)
        m = probe_video(dst)
        stem = r["video"].split("/")[-1]
        src_title = next((k for k in lic if all(w in k.lower() for w in SOURCE_KEYWORDS.get(stem, ["\0"]))), None)
        ann = {"video_id": vid, "match_id": r["match_id"], "video_path": str(dst.relative_to(REPO_ROOT)).replace("\\", "/"),
               "fps": m.fps, "width": m.width, "height": m.height, "num_frames": m.num_frames,
               "source": {"url": lic.get(src_title, ("", ""))[1] or "https://commons.wikimedia.org/wiki/Category:Videos_of_cricket",
                          "license": lic.get(src_title, ("see Wikimedia Commons file page", ""))[0],
                          "attribution": "PattmanSport / Wikimedia Commons", "source_time_s": t},
               "source_label": f"mined: {r['proposed']} (signal score {r['score']}), verified as {lab}",
               "annotated_frames": [], "events": [{"label": lab, "start_frame": 0, "end_frame": max(0, m.num_frames - 1)}], "tracks": []}
        json.dump(ann, open(out_a / f"{vid}.json", "w", encoding="utf-8"), indent=1)
        n += 1
    print(f"exported {n} verified clips -> {out_v}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--video", required=True)
    s.add_argument("--match-id", required=True)
    s.add_argument("--config", default="configs/default.yaml")
    s.add_argument("--weights-dir", default=None)
    s.add_argument("--device", default=None)
    s.add_argument("--sample-fps", type=float, default=3.0)
    s.add_argument("--thr", type=float, default=0.6)
    s.add_argument("--max-per-class", type=int, default=20)
    s.add_argument("--num-random", type=int, default=12)
    e = sub.add_parser("export")
    e.add_argument("--review", required=True)
    args = ap.parse_args()
    scan(args) if args.cmd == "scan" else export(args)


if __name__ == "__main__":
    main()
