#!/usr/bin/env python3
"""M05: SAM 2.1 native masks -> unified CSV  frame_id,track_id,cx,cy,w,h  (+ coordinate self-check).

Rules (see README):
  * a mask is the official output thresholded at logit > 0, at the video resolution 1024x1024;
  * mask area (all pixels) < 100 px^2  -> object lost in this frame, no row;
  * box = bounding box of the LARGEST 8-connected component of the mask (masks that split into several
    pieces are counted in convert_stats.json); pixel i covers [i, i+1): cx = x0 + w/2, w = #columns;
  * track_id = obj_id (= index of the frame-0 prompt box, see prompts.csv); frame_id = 4052512 + frame index.
Also writes per-30-s counts of objects that still have a (>= 100 px^2) mask, and a descriptive count of
frames where two track boxes overlap with IoU > 0.5 (two ids on one mouse).  Not a score.
Reads only; writes result.csv, selfcheck.json, convert_stats.json in --run (refuses to overwrite).
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "16")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FRAME0 = 4052512
CHECK_SCORE = 0.35
MIN_AREA = 100
BLOCK = 900          # 30 s at 30 fps


def iter_masks(run):
    for path in sorted(glob.glob(str(Path(run) / "masks" / "chunk_*.npz"))):
        z = np.load(path)
        off = np.concatenate([[0], np.cumsum(z["nbytes"])])
        bits = z["bits"]
        for j in range(len(z["frame_idx"])):
            w, h = int(z["w"][j]), int(z["h"][j])
            crop = np.unpackbits(bits[off[j]:off[j + 1]])[: w * h].reshape(h, w)
            yield (int(z["frame_idx"][j]), int(z["obj_id"][j]), int(z["x0"][j]), int(z["y0"][j]),
                   int(z["area"][j]), crop)


def selfcheck(res, det_df, n_frames):
    """Pair every result box with the nearest v4 detection (score >= 0.35) of the same frame."""
    d = det_df[det_df.score >= CHECK_SCORE]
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


def dup_pairs(g, thr=0.5):
    """number of track pairs in one frame whose boxes overlap with IoU > thr."""
    if len(g) < 2:
        return 0
    x1 = (g.cx - g.w / 2).to_numpy(); x2 = (g.cx + g.w / 2).to_numpy()
    y1 = (g.cy - g.h / 2).to_numpy(); y2 = (g.cy + g.h / 2).to_numpy()
    iw = np.clip(np.minimum(x2[:, None], x2[None]) - np.maximum(x1[:, None], x1[None]), 0, None)
    ih = np.clip(np.minimum(y2[:, None], y2[None]) - np.maximum(y1[:, None], y1[None]), 0, None)
    inter = iw * ih
    ar = (x2 - x1) * (y2 - y1)
    iou = inter / (ar[:, None] + ar[None] - inter)
    return int((np.triu(iou, 1) > thr).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir of run.py (masks/, prompts.csv)")
    ap.add_argument("--dets", required=True)
    ap.add_argument("--n-frames", type=int, default=7200)
    ap.add_argument("--out", default=None, help="default <run>/result.csv")
    a = ap.parse_args()
    run = Path(a.run)
    out_csv = Path(a.out) if a.out else run / "result.csv"
    for p in (out_csv, run / "selfcheck.json", run / "convert_stats.json"):
        if p.exists():
            sys.exit(f"refusing to overwrite {p}")
    n_obj = len(pd.read_csv(run / "prompts.csv"))

    rows = []
    n_small, n_multi, n_multi_big2 = 0, 0, 0
    frac_largest = []
    for fi, oid, x0, y0, area, crop in iter_masks(run):
        assert int(crop.sum()) == area
        if area < MIN_AREA:
            n_small += 1
            continue
        nl, lab, st, _ = cv2.connectedComponentsWithStats(crop.astype(np.uint8), connectivity=8)
        if nl > 2:                                     # background + more than one piece
            n_multi += 1
            areas = st[1:, cv2.CC_STAT_AREA]
            k = 1 + int(np.argmax(areas))
            frac_largest.append(float(areas.max() / area))
            if np.sort(areas)[-2] >= MIN_AREA:
                n_multi_big2 += 1
        else:
            k = 1
        L, T = st[k, cv2.CC_STAT_LEFT], st[k, cv2.CC_STAT_TOP]
        W, H = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
        rows.append((FRAME0 + fi, oid, x0 + L + W / 2.0, y0 + T + H / 2.0, float(W), float(H), area))
    res = pd.DataFrame(rows, columns=["frame_id", "track_id", "cx", "cy", "w", "h", "area"])
    res = res.sort_values(["frame_id", "track_id"], kind="stable").reset_index(drop=True)
    assert not res.duplicated(["frame_id", "track_id"]).any()
    assert res.frame_id.between(FRAME0, FRAME0 + a.n_frames - 1).all()
    with open(out_csv, "x") as fh:
        res[["frame_id", "track_id", "cx", "cy", "w", "h"]].to_csv(fh, index=False, float_format="%.1f")

    det = pd.read_csv(a.dets, usecols=["frame_id", "score", "cx", "cy", "w", "h"])
    det = det[(det.frame_id >= FRAME0) & (det.frame_id < FRAME0 + a.n_frames)]
    sc = selfcheck(res, det, a.n_frames)
    with open(run / "selfcheck.json", "x") as fh:
        json.dump(sc, fh, indent=1)

    # per 30 s: objects with a mask (>= 100 px^2); duplicate boxes (descriptive only)
    frames = np.arange(FRAME0, FRAME0 + a.n_frames)
    per_frame = res.groupby("frame_id").size().reindex(frames, fill_value=0).to_numpy()
    dups = res.groupby("frame_id").apply(dup_pairs, include_groups=False).reindex(frames, fill_value=0).to_numpy()
    present = np.zeros((a.n_frames, n_obj), bool)
    present[res.frame_id.to_numpy() - FRAME0, res.track_id.to_numpy()] = True
    blocks = []
    for b0 in range(0, a.n_frames, BLOCK):
        b1 = min(b0 + BLOCK, a.n_frames)
        blocks.append({
            "t_s": f"{b0 // 30}-{b1 // 30}", "frames": f"{b0}-{b1 - 1}",
            "objs_per_frame_mean": round(float(per_frame[b0:b1].mean()), 2),
            "objs_per_frame_min": int(per_frame[b0:b1].min()), "objs_per_frame_max": int(per_frame[b0:b1].max()),
            "objs_at_block_last_frame": int(per_frame[b1 - 1]),
            "objs_seen_in_block": int(present[b0:b1].any(0).sum()),
            "frames_with_dup_pair": int((dups[b0:b1] > 0).sum()),
            "dup_pairs_per_frame_mean": round(float(dups[b0:b1].mean()), 3),
        })
    last_seen = {int(o): (int(np.flatnonzero(present[:, o])[-1]) if present[:, o].any() else None) for o in range(n_obj)}
    st = {
        "n_objects_prompted": n_obj, "min_area": MIN_AREA,
        "rows": int(len(res)), "masks_below_min_area": n_small,
        "masks_multi_component": n_multi, "masks_multi_component_2nd_piece_ge_min_area": n_multi_big2,
        "multi_component_largest_piece_area_frac_median": (float(np.median(frac_largest)) if frac_largest else None),
        "mask_area_px": {"median": float(res.area.median()), "p5": float(res.area.quantile(0.05)),
                         "p95": float(res.area.quantile(0.95)), "max": float(res.area.max())},
        "per_30s": blocks,
        "last_frame_with_mask_per_obj": last_seen,
        "frames_present_per_obj": {int(o): int(present[:, o].sum()) for o in range(n_obj)},
    }
    with open(run / "convert_stats.json", "x") as fh:
        json.dump(st, fh, indent=1)

    print(f"[convert] {len(res)} rows -> {out_csv}; masks < {MIN_AREA} px^2: {n_small}; "
          f"multi-component: {n_multi} ({n_multi_big2} with a 2nd piece >= {MIN_AREA} px^2)")
    print("[selfcheck]", json.dumps(sc))
    print("| 30 s block | objs/frame mean (min-max) | objs at block end | objs seen | frames w/ dup pair |")
    for b in blocks:
        print(f"| {b['t_s']} s | {b['objs_per_frame_mean']} ({b['objs_per_frame_min']}-{b['objs_per_frame_max']}) | "
              f"{b['objs_at_block_last_frame']} | {b['objs_seen_in_block']} | {b['frames_with_dup_pair']} |")


if __name__ == "__main__":
    main()
