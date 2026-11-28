"""Check which corner convention TRex 2.0.1 uses for `detect_type = precomputed` CSV boxes (X02 input).

    /workspace/envs/common3/bin/python -I check_precomputed_xy.py RUN_DIR
RUN_DIR = an x02coord run of trex_run.sh (archived: /workspace/runs/X02_trex_v4det_coordtest, 60 frames,
detect_threshold 0).  Reads RUN_DIR/v4_precomputed.csv (columns frame,x,y,w,h) and the blobs TRex exported to
RUN_DIR/convert/data/*_id*.npz, pairs every exported blob with the CSV box of the same frame whose centre is
closest to the blob centre, and prints the distance of the blob's top-left corner (blob_x, blob_y) to
  (a) the CSV (x, y)                 -> ~0 if TRex reads x,y as the TOP-LEFT corner
  (b) (x - w/2, y - h/2)             -> ~0 if TRex reads x,y as the box CENTRE
Prints only; writes nothing.
"""
import glob
import sys

import numpy as np
import pandas as pd


def main(run):
    csv = pd.read_csv(f"{run}/v4_precomputed.csv")
    print("csv columns", list(csv.columns), "rows", len(csv))
    g = {k: v[["x", "y", "w", "h"]].to_numpy() for k, v in csv.groupby("frame")}
    d_tl, d_ctr, d_cen, frames = [], [], [], set()
    for f in sorted(glob.glob(f"{run}/convert/data/*_id*.npz")):
        with np.load(f) as z:
            fr, bx, by, bw, bh = (z[k] for k in ("frame", "blob_x", "blob_y", "blob_width", "blob_height"))
            ok = ~z["missing"].astype(bool) & np.isfinite(bx)
        for i in np.where(ok)[0]:
            b = g.get(int(fr[i]))
            if b is None:
                continue
            frames.add(int(fr[i]))
            j = int(np.argmin(np.hypot(b[:, 0] + b[:, 2] / 2 - (bx[i] + bw[i] / 2),
                                       b[:, 1] + b[:, 3] / 2 - (by[i] + bh[i] / 2))))
            d_tl.append(np.hypot(b[j, 0] - bx[i], b[j, 1] - by[i]))
            d_ctr.append(np.hypot(b[j, 0] - b[j, 2] / 2 - bx[i], b[j, 1] - b[j, 3] / 2 - by[i]))
            d_cen.append(np.hypot(b[j, 0] + b[j, 2] / 2 - (bx[i] + bw[i] / 2), b[j, 1] + b[j, 3] / 2 - (by[i] + bh[i] / 2)))
    print(f"blobs {len(d_tl)} in {len(frames)} frames")
    for name, v in (("(a) blob top-left vs CSV (x, y)", d_tl), ("(b) blob top-left vs (x-w/2, y-h/2)", d_ctr),
                    ("blob centre vs CSV box centre (x+w/2, y+h/2)", d_cen)):
        v = np.asarray(v)
        print(f"{name}: median {np.median(v):.2f} px, p95 {np.percentile(v, 95):.2f} px")


if __name__ == "__main__":
    main(sys.argv[1])
