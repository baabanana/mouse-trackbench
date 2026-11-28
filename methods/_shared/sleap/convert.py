#!/usr/bin/env python3
"""M03 / X03: SLEAP tracked predictions (.slp) -> unified result CSV  frame_id,track_id,cx,cy,w,h

* frame_id = 4052512 + frame_idx (the .slp frame index is the video frame index k of
  /workspace/data/rec1_0000-0400.mp4, 1024x1024, never rescaled: SLEAP returns original-pixel coordinates).
* Box = extent of the instance's VISIBLE keypoints (non-NaN), centred on that extent, each side at
  least --min-wh (20) px (brief section 4, "pose points only").
* track_id = the SLEAP track number (track name "track_<n>" -> n).
* Dropped and counted: instances without a track (track=None), instances with no visible keypoint,
  and, if any, a second instance with the same track in one frame (the higher instance score is kept).
* Coordinate self-check (not a score): every result box is paired with the nearest v4 detection
  (score >= 0.35) of the same frame by centre distance; median should be < 10 px.

Writes <out_dir>/result.csv and <out_dir>/convert.json; refuses to overwrite.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sleap_io as sio

FRAME0 = 4052512
CHECK_SCORE = 0.35


def track_number(track, labels):
    m = re.fullmatch(r"track_(\d+)", track.name or "")
    if m:
        return int(m.group(1))
    return 100000 + labels.tracks.index(track)   # never happened in our runs; logged via n_nonstandard_track_names


def selfcheck(res, det_df, n_frames):
    """Pair every result box with the nearest v4 detection (score >= 0.35) of the same frame."""
    d = det_df[(det_df.score >= CHECK_SCORE) & (det_df.frame_id >= FRAME0) & (det_df.frame_id < FRAME0 + n_frames)]
    det_by_frame = {int(f): g[["cx", "cy"]].to_numpy(np.float64) for f, g in d.groupby("frame_id")}
    dists, unpaired = [], 0
    for fid, g in res.groupby("frame_id"):
        c = g[["cx", "cy"]].to_numpy(np.float64)
        dc = det_by_frame.get(int(fid))
        if dc is None or len(dc) == 0:
            unpaired += len(c)
            continue
        dm = np.sqrt(((c[:, None, :] - dc[None, :, :]) ** 2).sum(-1))
        dists.append(dm.min(1))
    dist = np.concatenate(dists) if dists else np.array([np.nan])

    def dist_stats(a):
        q = np.nanpercentile(a, [50, 90, 99])
        return {"median": float(q[0]), "p90": float(q[1]), "p99": float(q[2]), "frac_lt10": float((a < 10).mean())}

    def count_stats(a):
        q = np.percentile(a, [0, 5, 25, 50, 75, 95, 100])
        return {"min": float(q[0]), "p5": float(q[1]), "p25": float(q[2]), "median": float(q[3]),
                "p75": float(q[4]), "p95": float(q[5]), "max": float(q[6]), "mean": float(np.mean(a))}

    frames = np.arange(FRAME0, FRAME0 + n_frames)
    n_res = res.groupby("frame_id").size().reindex(frames, fill_value=0).to_numpy()
    n_det = d.groupby("frame_id").size().reindex(frames, fill_value=0).to_numpy()
    out = {
        "pair_distance_px": dist_stats(dist),
        "result_boxes_without_det035_in_frame": int(unpaired),
        "result_boxes_per_frame": count_stats(n_res),
        "det035_boxes_per_frame": count_stats(n_det),
        "frames_with_zero_result_boxes": int((n_res == 0).sum()),
        "n_result_rows": int(len(res)),
        "n_unique_track_ids": int(res.track_id.nunique()),
        "frame_id_min": int(res.frame_id.min()), "frame_id_max": int(res.frame_id.max()),
        "cx_range": [float(res.cx.min()), float(res.cx.max())],
        "cy_range": [float(res.cy.min()), float(res.cy.max())],
        "w_median": float(res.w.median()), "h_median": float(res.h.median()),
    }
    out["pass_median_lt10"] = bool(out["pair_distance_px"]["median"] < 10)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slp", required=True, help="tracked .slp from sleap-nn predict -t")
    ap.add_argument("--out", required=True, help="output dir (result.csv, convert.json)")
    ap.add_argument("--dets", default="/workspace/data/v4_detections_window.csv")
    ap.add_argument("--n-frames", type=int, default=7200)
    ap.add_argument("--min-wh", type=float, default=20.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("result.csv", "convert.json"):
        if (out / f).exists():
            sys.exit(f"refusing to overwrite {out / f}")

    labels = sio.load_slp(a.slp)
    assert len(labels.videos) == 1, [v.filename for v in labels.videos]
    st = collections.Counter()
    rows = []
    nonstd = set()
    for lf in labels.labeled_frames:
        k = int(lf.frame_idx)
        if not (0 <= k < a.n_frames):
            st["instances_outside_window"] += len(lf.instances)
            continue
        cand = {}
        for inst in lf.instances:
            st["instances"] += 1
            if not isinstance(inst, sio.PredictedInstance):
                st["user_instances_skipped"] += 1
                continue
            if inst.track is None:
                st["dropped_untracked"] += 1
                continue
            pts = inst.numpy()[:, :2].astype(np.float64)
            vis = np.isfinite(pts).all(axis=1)
            if not vis.any():
                st["dropped_no_visible_point"] += 1
                continue
            p = pts[vis]
            x1, y1 = p.min(0)
            x2, y2 = p.max(0)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = max(x2 - x1, a.min_wh), max(y2 - y1, a.min_wh)
            tid = track_number(inst.track, labels)
            if tid >= 100000:
                nonstd.add(inst.track.name)
            score = float(inst.score) if inst.score is not None and np.isfinite(inst.score) else -np.inf
            row = (FRAME0 + k, tid, cx, cy, w, h, score, int(vis.sum()))
            if tid in cand:
                st["dropped_duplicate_track_in_frame"] += 1
                if score > cand[tid][6]:
                    cand[tid] = row
            else:
                cand[tid] = row
        rows.extend(cand.values())
    res = pd.DataFrame(rows, columns=["frame_id", "track_id", "cx", "cy", "w", "h", "score", "n_visible"])
    res = res.sort_values(["frame_id", "track_id"], kind="stable").reset_index(drop=True)
    assert not res.duplicated(["frame_id", "track_id"]).any()
    res[["frame_id", "track_id", "cx", "cy", "w", "h"]].to_csv(out / "result.csv", index=False, float_format="%.3f")

    det_df = pd.read_csv(a.dets, usecols=["frame_id", "score", "cx", "cy", "w", "h"])
    info = {
        "slp": a.slp, "sleap_io": sio.__version__, "box_rule": f"visible-keypoint extent, min {a.min_wh} px per side",
        "counts": dict(st), "n_tracks_in_file": len(labels.tracks), "nonstandard_track_names": sorted(nonstd),
        "n_frames_in_file": len(labels.labeled_frames),
        "visible_points_per_row": {str(k): int(v) for k, v in res.n_visible.value_counts().sort_index().items()},
        "frac_rows_w_or_h_floored": float(((res.w <= a.min_wh) | (res.h <= a.min_wh)).mean()),
        "selfcheck": selfcheck(res, det_df, a.n_frames),
    }
    (out / "convert.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
