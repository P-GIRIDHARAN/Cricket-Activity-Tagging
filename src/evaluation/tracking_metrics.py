"""Tracking metrics: CLEAR-MOT (MOTA, MOTP, ID switches, fragmentations) and IDF1.

Implemented directly (rather than via py-motmetrics) to keep dependencies small; the definitions
follow Bernardin & Stiefelhagen 2008 (CLEAR MOT) and Ristani et al. 2016 (IDF1). Also reports
ground-truth-free stability statistics usable on unannotated clips.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..utils.boxes import iou_matrix


def clear_mot(gt: dict[int, list[tuple[int, list]]], pred: dict[int, list[tuple[int, list]]], iou_thr: float = 0.5) -> dict:
    """gt / pred: frame -> list of (id, bbox). Frames are those annotated in GT."""
    frames = sorted(gt.keys())
    mapping: dict[int, int] = {}          # gt id -> pred id (last match)
    last_tracked: dict[int, bool] = {}    # gt id -> matched in its previous annotated frame
    n_gt = fp = fn = idsw = frag = 0
    iou_sum, n_match = 0.0, 0
    # IDF1 accumulators
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    gt_count: dict[int, int] = defaultdict(int)
    pred_count: dict[int, int] = defaultdict(int)

    for f in frames:
        g = gt.get(f, [])
        p = pred.get(f, [])
        n_gt += len(g)
        for gid, _ in g:
            gt_count[gid] += 1
        for pid, _ in p:
            pred_count[pid] += 1
        gids = [x[0] for x in g]
        pids = [x[0] for x in p]
        ious = iou_matrix(np.array([x[1] for x in g]).reshape(-1, 4), np.array([x[1] for x in p]).reshape(-1, 4))

        # IDF1: per-frame IoU matching is accumulated per (gt id, pred id) pair
        if len(g) and len(p):
            r, c = linear_sum_assignment(-ious)
            for i, j in zip(r, c):
                if ious[i, j] >= iou_thr:
                    pair_counts[(gids[i], pids[j])] += 1

        # CLEAR MOT: keep previous correspondences if still valid, then Hungarian for the rest
        matched_g, matched_p, matches = set(), set(), []
        for i, gid in enumerate(gids):
            if gid in mapping and mapping[gid] in pids:
                j = pids.index(mapping[gid])
                if ious[i, j] >= iou_thr and j not in matched_p:
                    matches.append((i, j))
                    matched_g.add(i)
                    matched_p.add(j)
        rem_g = [i for i in range(len(g)) if i not in matched_g]
        rem_p = [j for j in range(len(p)) if j not in matched_p]
        if rem_g and rem_p:
            sub = ious[np.ix_(rem_g, rem_p)]
            r, c = linear_sum_assignment(-sub)
            for a, b in zip(r, c):
                if sub[a, b] >= iou_thr:
                    i, j = rem_g[a], rem_p[b]
                    gid = gids[i]
                    if gid in mapping and mapping[gid] != pids[j]:
                        idsw += 1
                    matches.append((i, j))
                    matched_g.add(i)
                    matched_p.add(j)
        for i, j in matches:
            gid = gids[i]
            if gid in last_tracked and not last_tracked[gid]:
                frag += 1
            mapping[gid] = pids[j]
            last_tracked[gid] = True
            iou_sum += ious[i, j]
            n_match += 1
        for i in range(len(g)):
            if i not in matched_g:
                fn += 1
                if gids[i] in last_tracked:
                    last_tracked[gids[i]] = False
        fp += len(p) - len(matched_p)

    # IDF1 via optimal one-to-one id assignment
    gl, pl = sorted(gt_count), sorted(pred_count)
    idtp = 0
    if gl and pl and pair_counts:
        M = np.zeros((len(gl), len(pl)))
        gi = {g: i for i, g in enumerate(gl)}
        pi = {p: i for i, p in enumerate(pl)}
        for (g_, p_), n in pair_counts.items():
            M[gi[g_], pi[p_]] = n
        r, c = linear_sum_assignment(-M)
        idtp = int(M[r, c].sum())
    tot_gt, tot_pred = sum(gt_count.values()), sum(pred_count.values())
    idf1 = 2 * idtp / (tot_gt + tot_pred) if tot_gt + tot_pred else float("nan")

    return {
        "num_gt_boxes": n_gt,
        "num_gt_ids": len(gt_count),
        "num_pred_ids": len(pred_count),
        "MOTA": 1.0 - (fn + fp + idsw) / n_gt if n_gt else float("nan"),
        "MOTP_iou": iou_sum / n_match if n_match else float("nan"),
        "IDF1": idf1,
        "ID_switches": idsw,
        "fragmentations": frag,
        "false_positives": fp,
        "false_negatives": fn,
    }


def track_stability(frames: list[dict]) -> dict:
    """GT-free statistics from a prediction JSON's frames: track lengths, fragmentation (gaps
    within a track's lifetime) and role purity per track."""
    seen: dict[int, list[int]] = defaultdict(list)
    roles: dict[int, list[str]] = defaultdict(list)
    for fr in frames:
        for d in fr["detections"]:
            seen[d["track_id"]].append(fr["frame_index"])
            roles[d["track_id"]].append(d["role"])
    if not seen:
        return {"num_tracks": 0}
    lengths = np.array([len(v) for v in seen.values()])
    gaps = [int(np.sum(np.diff(sorted(v)) > 1)) for v in seen.values()]
    purity = [max(roles[t].count(r) for r in set(roles[t])) / len(roles[t]) for t in roles]
    role_switches = [sum(1 for a, b in zip(roles[t], roles[t][1:]) if a != b) for t in roles]
    n_frames = max(1, len(frames))
    return {
        "num_tracks": int(len(seen)),
        "tracks_per_100_frames": round(100.0 * len(seen) / n_frames, 2),
        "mean_track_length": float(lengths.mean()),
        "median_track_length": float(np.median(lengths)),
        "short_tracks_lt10": int((lengths < 10).sum()),
        "mean_gaps_per_track": float(np.mean(gaps)),
        "mean_role_purity": float(np.mean(purity)),
        "role_switches_per_track": float(np.mean(role_switches)),
    }
