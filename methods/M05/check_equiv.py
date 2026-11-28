#!/usr/bin/env python3
"""Compare the masks of two run.py outputs on their common frames (stream mode vs. official reference).

Prints / writes JSON: number of (frame, obj) masks compared, how many are bit-identical, IoU distribution,
masks present in only one run.  Usage: check_equiv.py <run_a> <run_b> <n_frames> <out.json>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import iter_masks  # noqa: E402

S = 1024


def load(run, n):
    d = {}
    for fi, oid, x0, y0, area, crop in iter_masks(run):
        if fi < n:
            d[(fi, oid)] = (x0, y0, crop.astype(bool))
    return d


def full(m):
    x0, y0, c = m
    z = np.zeros((S, S), bool)
    z[y0:y0 + c.shape[0], x0:x0 + c.shape[1]] = c
    return z


def main():
    ra, rb, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    a, b = load(ra, n), load(rb, n)
    keys = sorted(set(a) | set(b))
    ious, ident, only_a, only_b, first_diff = [], 0, 0, 0, None
    for k in keys:
        if k not in b:
            only_a += 1; first_diff = first_diff or k; continue
        if k not in a:
            only_b += 1; first_diff = first_diff or k; continue
        ma, mb = full(a[k]), full(b[k])
        inter, union = np.logical_and(ma, mb).sum(), np.logical_or(ma, mb).sum()
        iou = inter / union if union else 1.0
        ious.append(iou)
        if (ma == mb).all():
            ident += 1
        elif first_diff is None:
            first_diff = k
    ious = np.array(ious)
    res = {"run_a": ra, "run_b": rb, "n_frames": n, "masks_in_both": int(len(ious)), "bit_identical": ident,
           "only_in_a": only_a, "only_in_b": only_b,
           "iou_min": float(ious.min()) if len(ious) else None,
           "iou_p1": float(np.percentile(ious, 1)) if len(ious) else None,
           "iou_mean": float(ious.mean()) if len(ious) else None,
           "first_differing_frame_obj": first_diff}
    with open(out, "x") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps(res, default=str))


if __name__ == "__main__":
    main()
