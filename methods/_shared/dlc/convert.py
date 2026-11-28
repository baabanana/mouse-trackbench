"""M04: DLC multi-animal tracks (.h5, after stitch_tracklets / transformer_reID) -> unified CSV.

  python convert.py --h5 <..._el.h5 or ..._tr.h5> --config <project config.yaml> --out result.csv \
      [--pcutoff <float>] [--v4 /workspace/data/v4_detections_window.csv] [--frame0 4052512]

Box = bounding box of the keypoints of one individual in one frame whose likelihood >= pcutoff
(default: the project's pcutoff from config.yaml, DLC default 0.6); width / height each at least 20 px
(centred on the keypoint extent); fewer than 2 such keypoints -> no row.
track_id = individual number (individualN -> N; otherwise 1-based position in the h5).
frame_id = frame0 + video frame index. Coordinates are original 1024x1024 pixels (DLC analyses at full size).
Self-check (not scoring): nearest-centre pairing per frame against v4 detections with score >= 0.35.
Refuses to overwrite --out.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree

MIN_WH = 20.0


def convert(h5: Path, pcutoff: float, frame0: int) -> pd.DataFrame:
    df = pd.read_hdf(h5)
    cols = df.columns
    lvl = {n: i for i, n in enumerate(cols.names)}
    inds = list(dict.fromkeys(cols.get_level_values(lvl["individuals"])))
    frames = np.asarray(df.index, dtype=int)
    out = []
    for pos, ind in enumerate(inds):
        m = re.fullmatch(r"individual(\d+)", str(ind))
        tid = int(m.group(1)) if m else pos + 1
        sub = df.xs(ind, axis=1, level="individuals")
        bps = list(dict.fromkeys(sub.columns.get_level_values("bodyparts")))
        x = np.stack([sub.xs((bp, "x"), axis=1, level=("bodyparts", "coords")).iloc[:, 0].to_numpy(float) for bp in bps], 1)
        y = np.stack([sub.xs((bp, "y"), axis=1, level=("bodyparts", "coords")).iloc[:, 0].to_numpy(float) for bp in bps], 1)
        p = np.stack([sub.xs((bp, "likelihood"), axis=1, level=("bodyparts", "coords")).iloc[:, 0].to_numpy(float) for bp in bps], 1)
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(p) & (p >= pcutoff)
        n = ok.sum(1)
        keep = n >= 2
        if not keep.any():
            continue
        xm = np.where(ok, x, np.nan)[keep]
        ym = np.where(ok, y, np.nan)[keep]
        x1, x2 = np.nanmin(xm, 1), np.nanmax(xm, 1)
        y1, y2 = np.nanmin(ym, 1), np.nanmax(ym, 1)
        out.append(pd.DataFrame({
            "frame_id": frames[keep] + frame0, "track_id": tid,
            "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2,
            "w": np.maximum(x2 - x1, MIN_WH), "h": np.maximum(y2 - y1, MIN_WH),
        }))
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["frame_id", "track_id", "cx", "cy", "w", "h"])
    res = res.sort_values(["frame_id", "track_id"]).reset_index(drop=True)
    assert not res.duplicated(["frame_id", "track_id"]).any()
    return res, len(inds), int(len(frames))


def selfcheck(res: pd.DataFrame, v4_csv: Path, nframes: int, frame0: int) -> dict:
    v4 = pd.read_csv(v4_csv, usecols=["frame_id", "score", "cx", "cy"])
    v4 = v4[(v4.score >= 0.35) & (v4.frame_id >= frame0) & (v4.frame_id < frame0 + nframes)]
    g4 = {f: g[["cx", "cy"]].to_numpy() for f, g in v4.groupby("frame_id")}
    d = []
    for f, g in res.groupby("frame_id"):
        if f in g4 and len(g4[f]):
            dist, _ = cKDTree(g4[f]).query(g[["cx", "cy"]].to_numpy())
            d.append(dist)
    d = np.concatenate(d) if d else np.array([np.nan])
    per = res.groupby("frame_id").size().reindex(range(frame0, frame0 + nframes), fill_value=0)
    return {
        "rows": int(len(res)), "frames_in_h5": nframes,
        "frame_id_min": int(res.frame_id.min()) if len(res) else None,
        "frame_id_max": int(res.frame_id.max()) if len(res) else None,
        "n_track_ids": int(res.track_id.nunique()),
        "pair_dist_median_px": float(np.nanmedian(d)),
        "pair_dist_p90_px": float(np.nanpercentile(d, 90)),
        "frac_pair_dist_lt10": float(np.mean(d < 10)),
        "boxes_per_frame": {k: float(v) for k, v in per.describe(percentiles=[.05, .5, .95]).items()},
        "v4_boxes_per_frame_median": float(v4.groupby("frame_id").size().median()),
        "box_w_median": float(res.w.median()), "box_h_median": float(res.h.median()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pcutoff", type=float, default=None)
    ap.add_argument("--v4", default="/workspace/data/v4_detections_window.csv")
    ap.add_argument("--frame0", type=int, default=4052512)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"exists: {out}")
    pc = a.pcutoff if a.pcutoff is not None else float(yaml.safe_load(open(a.config))["pcutoff"])
    res, n_ind, nframes = convert(Path(a.h5), pc, a.frame0)
    res.to_csv(out, index=False, float_format="%.2f")
    chk = {"h5": a.h5, "pcutoff": pc, "n_individuals_in_h5": n_ind, **selfcheck(res, Path(a.v4), nframes, a.frame0)}
    js = out.with_name(out.stem + "_selfcheck.json")
    if not js.exists():
        js.write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))


if __name__ == "__main__":
    main()
