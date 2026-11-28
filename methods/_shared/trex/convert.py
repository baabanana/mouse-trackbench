"""TRex 2.0.1 per-individual NPZ output -> unified result CSV (frame_id,track_id,cx,cy,w,h) + coordinate self-check.

    /workspace/envs/common3/bin/python -I convert.py RUN_DIR [N_FRAMES=7200] [SRC=track|convert] [OUT_CSV]
reads  RUN_DIR/<SRC>/data/rec1_0000-0400_id<i>.npz  (one file per individual, written by auto_quit)
writes OUT_CSV (default RUN_DIR/result.csv for SRC=track, RUN_DIR/result_convert.csv for SRC=convert) and
       RUN_DIR/selfcheck[_convert].json   (refuses to overwrite)
The archived M02/X02 results were made with SRC=convert and no OUT_CSV (-> result_convert.csv); methods/M02|X02/run.sh
pass OUT_CSV=RUN_DIR/result.csv.  The rows are identical either way.

* track_id = the number in the individual's file name.  SRC=track would be the identity after visual identification;
  SRC=convert (what the archived results use, because visual identification fails) is TRex's tracker identity.
* frame_id = 4052512 + TRex frame index (TRex frames are 0-based video frame indices).
* Box = bounds of the blob TRex assigned to the individual in that frame (`blob_x/blob_y/blob_width/
  blob_height`, pixels; for M02 the thresholded mouse pixels, for X02 the v4 box itself, because TRex turns every
  precomputed box into a filled rectangle blob).  If a frame has a position but no blob bounds, a 45x37 box around
  the weighted centroid is used (counted in selfcheck.json; 0 rows in the archived M02 and X02 results).
  Positions X/Y are exported by TRex in cm = px * cm_per_pixel - output_origin
  (OutputLibrary.cpp); they are converted back with cm_per_pixel read from the run's settings file and only
  used for the fallback and for a consistency check against the blob boxes.
* Frames where the individual is missing (missing==1 or non-finite values) are not written.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

F0 = 4052512


def main(run, n=7200, src="track", out_csv=None):
    # src = "track": final output of step 2 (after visual identification); "convert": live tracking of step 1
    sfx = "" if src == "track" else "_" + src
    out_csv, out_js = out_csv or f"{run}/result{sfx}.csv", f"{run}/selfcheck{sfx}.json"
    for p in (out_csv, out_js):
        if os.path.exists(p):
            sys.exit(f"refusing to overwrite {p}")
    settings = open(f"{run}/trex_params.settings").read()
    cpp = float(re.search(r"^cm_per_pixel\s*=\s*([0-9.]+)", settings, re.M).group(1))
    files = sorted(glob.glob(f"{run}/{src}/data/*.npz"))
    pat = re.compile(r"_([A-Za-z]+)(\d+)\.npz$")
    rows, fallback, keys_seen = [], 0, None
    ids = []
    for f in files:
        m = pat.search(os.path.basename(f))
        if not m or "posture" in f or "tracklet" in f or "recognition" in f:
            continue
        tid = int(m.group(2))
        with np.load(f) as z:
            keys_seen = keys_seen or sorted(z.files)
            fr = z["frame"].astype(np.int64)
            miss = z["missing"].astype(bool) if "missing" in z.files else np.zeros(len(fr), bool)
            X = z["X#wcentroid"] if "X#wcentroid" in z.files else z["X"]
            Y = z["Y#wcentroid"] if "Y#wcentroid" in z.files else z["Y"]
            bx, by, bw, bh = (z[k] if k in z.files else np.full(len(fr), np.nan)
                              for k in ("blob_x", "blob_y", "blob_width", "blob_height"))
        ids.append(tid)
        X, Y = X / cpp, Y / cpp
        valid = (~miss) & np.isfinite(X) & np.isfinite(Y) & (fr >= 0) & (fr < n)
        okb = valid & np.isfinite(bx) & np.isfinite(by) & np.isfinite(bw) & np.isfinite(bh) & (bw > 0) & (bh > 0)
        cx = np.where(okb, bx + bw / 2, X)
        cy = np.where(okb, by + bh / 2, Y)
        w = np.where(okb, bw, 45.0)
        h = np.where(okb, bh, 37.0)
        fallback += int((valid & ~okb).sum())
        d = pd.DataFrame({"frame_id": F0 + fr[valid], "track_id": tid, "cx": cx[valid], "cy": cy[valid],
                          "w": w[valid], "h": h[valid], "_X": X[valid], "_Y": Y[valid]})
        rows.append(d)
    if not rows:
        sys.exit(f"no individual npz files in {run}/{src}/data")
    res = pd.concat(rows).sort_values(["frame_id", "track_id"]).reset_index(drop=True)
    assert not res.duplicated(["frame_id", "track_id"]).any()

    # ---- self-check (not scoring): nearest v4 detection (score >= 0.35) per result box, same frame
    v4 = pd.read_csv("/workspace/data/v4_detections_window.csv", usecols=["frame_id", "score", "cx", "cy"])
    v4 = v4[(v4.frame_id >= F0) & (v4.frame_id < F0 + n) & (v4.score >= 0.35)]
    g = {k: v[["cx", "cy"]].to_numpy() for k, v in v4.groupby("frame_id")}
    dist = np.full(len(res), np.nan)
    for k, idx in res.groupby("frame_id").indices.items():
        if k in g:
            dist[idx], _ = cKDTree(g[k]).query(res.loc[idx, ["cx", "cy"]].to_numpy())
    per_frame = res.groupby("frame_id").size().reindex(range(F0, F0 + n), fill_value=0)
    cen_vs_box = np.hypot(res._X - res.cx, res._Y - res.cy)
    sc = {
        "run": run, "source": src, "n_files": len(files), "track_ids": sorted(ids), "npz_keys": keys_seen,
        "cm_per_pixel": cpp, "rows": int(len(res)), "fallback_fixed_boxes": fallback,
        "frames_covered": [int(res.frame_id.min()), int(res.frame_id.max())],
        "frames_with_rows": int((per_frame > 0).sum()),
        "boxes_per_frame_pct": {q: float(np.percentile(per_frame, q)) for q in (0, 5, 25, 50, 75, 95, 100)},
        "v4_boxes_per_frame_median": float(v4.groupby("frame_id").size().median()),
        "nn_dist_to_v4_px": {"median": float(np.nanmedian(dist)), "p90": float(np.nanpercentile(dist, 90)),
                             "frac_lt10": float(np.nanmean(dist < 10))},
        "wcentroid_vs_boxcentre_px_median": float(np.median(cen_vs_box)),
        "box_w_median": float(res.w.median()), "box_h_median": float(res.h.median()),
    }
    with open(out_csv, "x") as f:
        res[["frame_id", "track_id", "cx", "cy", "w", "h"]].to_csv(f, index=False, float_format="%.2f")
    with open(out_js, "x") as f:
        json.dump(sc, f, indent=1)
    print(json.dumps(sc, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 7200, sys.argv[3] if len(sys.argv) > 3 else "track",
         sys.argv[4] if len(sys.argv) > 4 else None)
