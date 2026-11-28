#!/usr/bin/env python3
"""M06 SAM 3.1 native output (run.py seg*.npz) -> unified CSV frame_id,track_id,cx,cy,w,h  + coordinate self-check.

Box   : outer extent of the mask pixels (x0..x1-1, y0..y1-1) in original 1024x1024 coords -> cx=(x0+x1)/2, w=x1-x0.
        Rows whose box area w*h < 100 px^2 are dropped.
IDs   : track_id = SAM 3.1 obj_id.  With one segment that is all.  With several segments (each a fresh session,
        ids restart), consecutive segments s-1, s overlap by O frames starting at a_s.  Cut point c = a_s + O//2:
        frames < c come from segment s-1, frames >= c from segment s.  Matching window = frames [c, a_s+O)
        (segment s is then >= O//2 frames old, past SAM 3.1's 15-frame hotstart).  For every (old id, new id)
        pair: score = sum of per-frame mask IoU over the window / number of window frames in which either id
        has a mask.  One-to-one Hungarian on the score; a pair with score >= 0.5 gets the old global id,
        every other new id gets a fresh global id (max so far + 1).
usage (common3 env, it has scipy/pandas):
  convert.py <run_dir> <out_csv> [--v4 /workspace/data/v4_detections_window.csv]
"""
import argparse, glob, json, os, sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

FRAME0 = 4052512
MIN_BOX_AREA = 100


def load_seg(p):
    z = np.load(p)
    r = z["rows"]
    df = pd.DataFrame(r, columns=[str(c) for c in z["cols"]])
    for c in ["frame_k", "obj_id", "x0", "y0", "x1", "y1", "area"]:
        df[c] = df[c].astype(np.int64)
    df["row"] = np.arange(len(df))
    return df, z["bits"], z["offs"], tuple(int(v) for v in z["seg"])


def crop(bits, offs, row, w, h):
    return np.unpackbits(bits[offs[row]:offs[row + 1]])[: w * h].reshape(h, w).astype(bool)


def mask_iou(ra, ba, oa, rb, bb, ob):
    ax0, ay0, ax1, ay1 = ra.x0, ra.y0, ra.x1, ra.y1
    bx0, by0, bx1, by1 = rb.x0, rb.y0, rb.x1, rb.y1
    ix0, iy0, ix1, iy1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    if ix0 >= ix1 or iy0 >= iy1:
        return 0.0
    ma = crop(ba, oa, ra.row, ax1 - ax0, ay1 - ay0)[iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0]
    mb = crop(bb, ob, rb.row, bx1 - bx0, by1 - by0)[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
    inter = int((ma & mb).sum())
    return inter / (ra.area + rb.area - inter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("out_csv")
    ap.add_argument("--v4", default="/workspace/data/v4_detections_window.csv")
    a = ap.parse_args()
    if os.path.exists(a.out_csv):
        sys.exit(f"exists: {a.out_csv}")
    args = json.load(open(os.path.join(a.run_dir, "args.json")))
    O = int(args["overlap"])
    segs = [load_seg(p) for p in sorted(glob.glob(os.path.join(a.run_dir, "seg[0-9][0-9][0-9].npz")))]
    print(f"{len(segs)} segment(s), overlap {O}")
    out = []
    stitch_log = []
    gmap_prev = None
    next_gid = 0
    for si, (df, bits, offs, (s, sa, sb)) in enumerate(segs):
        if si == 0:
            gmap = {i: i for i in sorted(df.obj_id.unique())}
            next_gid = max(gmap.values(), default=-1) + 1
            lo = sa
        else:
            pdf, pbits, poffs, (_, pa, pb) = segs[si - 1]
            c = sa + O // 2
            win = range(c, sa + O)
            P = pdf[pdf.frame_k.isin(win)]; N = df[df.frame_k.isin(win)]
            old_ids = sorted(P.obj_id.unique()); new_ids = sorted(df.obj_id.unique())
            S = np.zeros((len(old_ids), len(new_ids)))
            for k in win:
                pk = P[P.frame_k == k]; nk = N[N.frame_k == k]
                for rb in nk.itertuples():
                    for ra in pk.itertuples():
                        if ra.x1 <= rb.x0 or rb.x1 <= ra.x0 or ra.y1 <= rb.y0 or rb.y1 <= ra.y0:
                            continue
                        S[old_ids.index(ra.obj_id), new_ids.index(rb.obj_id)] += mask_iou(ra, pbits, poffs, rb, bits, offs)
            # denominator: frames where either id has a mask
            fo = {i: set(P[P.obj_id == i].frame_k) for i in old_ids}
            fn = {j: set(N[N.obj_id == j].frame_k) for j in new_ids}
            for ii, i in enumerate(old_ids):
                for jj, j in enumerate(new_ids):
                    d = len(fo[i] | fn.get(j, set()))
                    S[ii, jj] = S[ii, jj] / d if d else 0.0
            gmap = {}
            if S.size:
                r_, c_ = linear_sum_assignment(-S)
                for ii, jj in zip(r_, c_):
                    if S[ii, jj] >= 0.5:
                        gmap[new_ids[jj]] = gmap_prev[old_ids[ii]]
            matched = len(gmap)
            for j in new_ids:
                if j not in gmap:
                    gmap[j] = next_gid; next_gid += 1
            stitch_log.append(dict(boundary=si, cut_frame_k=c, old_ids=len(old_ids), new_ids=len(new_ids),
                                   matched=matched, new_global=len(new_ids) - matched))
            print(f"boundary {si}: cut at k={c}, old {len(old_ids)} new {len(new_ids)} matched {matched}")
            # previous segment keeps frames < c
            out[-1] = out[-1][out[-1].frame_k < c]
            lo = c
        d = df[df.frame_k >= lo].copy()
        d["track_id"] = d.obj_id.map(gmap)
        out.append(d)
        gmap_prev = gmap
    res = pd.concat(out, ignore_index=True)
    res["w"] = res.x1 - res.x0; res["h"] = res.y1 - res.y0
    n0 = len(res)
    res = res[res.w * res.h >= MIN_BOX_AREA]
    res["frame_id"] = FRAME0 + res.frame_k
    res["cx"] = (res.x0 + res.x1) / 2; res["cy"] = (res.y0 + res.y1) / 2
    assert not res.duplicated(["frame_id", "track_id"]).any()
    res = res.sort_values(["frame_id", "track_id"])
    res[["frame_id", "track_id", "cx", "cy", "w", "h"]].to_csv(a.out_csv, index=False, float_format="%.1f", mode="x")
    print(f"wrote {a.out_csv}: {len(res)} rows ({n0-len(res)} dropped with box area < {MIN_BOX_AREA}), "
          f"frames {res.frame_id.min()}..{res.frame_id.max()} ({res.frame_id.nunique()} with boxes), "
          f"{res.track_id.nunique()} track ids, prob min/median {res.prob.min():.2f}/{res.prob.median():.2f}")
    if stitch_log:
        print("stitch:", json.dumps(stitch_log))

    # ---- coordinate self-check (not scoring) ----
    v4 = pd.read_csv(a.v4, usecols=["frame_id", "score", "cx", "cy", "w", "h"])
    v4 = v4[(v4.score >= 0.35) & v4.frame_id.isin(set(range(res.frame_id.min(), res.frame_id.max() + 1)))]
    dists = []
    g4 = dict(tuple(v4.groupby("frame_id")))
    for fid, g in res.groupby("frame_id"):
        if fid not in g4:
            continue
        A = g[["cx", "cy"]].to_numpy(); B = g4[fid][["cx", "cy"]].to_numpy()
        D = np.linalg.norm(A[:, None] - B[None], axis=2)
        dists.extend(D.min(1))   # each of our boxes -> nearest v4 centre
    dists = np.array(dists)
    per = res.groupby("frame_id").size()
    per4 = v4.groupby("frame_id").size()
    tl = res.groupby("track_id").size()
    print(f"self-check: nearest-v4 centre distance median {np.median(dists):.2f} px, "
          f"p90 {np.percentile(dists, 90):.1f}, share <10px {np.mean(dists < 10):.3f}  (n={len(dists)})")
    print(f"boxes/frame ours: min {per.min()} median {per.median():.0f} max {per.max()} | "
          f"v4>=0.35: min {per4.min()} median {per4.median():.0f} max {per4.max()}")
    print("boxes/frame histogram ours:", per.value_counts().sort_index().to_dict())
    print(f"track length frames: median {tl.median():.0f}, max {tl.max()}, ids with >=900 frames {int((tl>=900).sum())}")
    print(f"box w/h median {res.w.median():.0f}x{res.h.median():.0f}, area median {(res.w*res.h).median():.0f}")


if __name__ == "__main__":
    main()
