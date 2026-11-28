"""Inputs for the TRex runs (M02 / X02).  Run INSIDE the container with the shared tool env (read-only use):
    /workspace/envs/common3/bin/python -I prep.py scene  OUT_DIR      # scene statistics + segmentation previews
    /workspace/envs/common3/bin/python -I prep.py precomputed OUT_CSV  # X02 detect_precomputed_file

scene: scale / speed / size statistics taken from the v4 *detections* (no ground truth, no scoring), and PNG
previews of TRex's background-subtraction rule at several thresholds, so detect_threshold can be chosen by eye
the way the TRex docs suggest (look at the raw segmentation, pick the threshold that separates the animals).
The rule mirrors TRex defaults: background = per-pixel MEAN of `average_samples`=25 frames sampled evenly over
the video (`averaging_method` mean); a pixel is foreground if |frame - background| > detect_threshold
(`detect_threshold_is_absolute` true); objects = 8-connected components.

precomputed: v4 detections, frame_id 4052512..4059711, score >= 0.35 -> columns frame,x,y,w,h with
frame = k = frame_id - 4052512 and (x, y) = TOP-LEFT corner of the box (x = cx - w/2, y = cy - h/2).
TRex 2.0.1 (PrecomuptedDetection.cpp, buildCache) treats x/y as top-left when w/h columns exist and the
x column name does not contain "centroid"; column names are matched by substring, so no other columns
(score, detection_id, ...) may be present.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

VIDEO = "/workspace/data/rec1_0000-0400.mp4"
DETS = "/workspace/data/v4_detections_window.csv"
F0, N = 4052512, 7200
ROI = (45, 35, 1010, 990)  # x0, y0, x1, y1 from the brief


def load_dets(cols=None):
    d = pd.read_csv(DETS, usecols=cols)
    d = d[(d.frame_id >= F0) & (d.frame_id < F0 + N) & (d.score >= 0.35)].copy()
    d["k"] = d.frame_id - F0
    return d


def precomputed(out_csv):
    if os.path.exists(out_csv):
        sys.exit(f"refusing to overwrite {out_csv}")
    d = load_dets(["frame_id", "score", "cx", "cy", "w", "h"])
    o = pd.DataFrame({"frame": d.k.astype(int), "x": d.cx - d.w / 2, "y": d.cy - d.h / 2,
                      "w": d.w, "h": d.h}).sort_values(["frame", "x"])
    with open(out_csv, "x") as f:
        o.to_csv(f, index=False, float_format="%.3f")
    print(f"wrote {out_csv}: {len(o)} rows, frames {o.frame.min()}..{o.frame.max()}, "
          f"{o.frame.nunique()} frames with detections")


def scene(out_dir):
    import cv2
    os.makedirs(out_dir, exist_ok=False)
    st = {}
    d = load_dets(None)
    # 1. scale: nose -> tail_base length of confidently detected animals
    ok = (d.nose_score > 0.5) & (d.tail_base_score > 0.5)
    L = np.hypot(d.nose_x - d.tail_base_x, d.nose_y - d.tail_base_y)[ok]
    st["nose_tailbase_px"] = {q: float(np.percentile(L, q)) for q in (10, 50, 75, 90, 95)}
    area = d.w * d.h
    st["box_area_px2"] = {q: float(np.percentile(area, q)) for q in (1, 5, 50, 95, 99)}
    st["boxes_per_frame"] = {q: float(np.percentile(d.groupby("k").size(), q)) for q in (5, 50, 95)}
    # 2. motion: nearest-neighbour displacement of v4 boxes between consecutive frames
    from scipy.spatial import cKDTree
    g = {k: v[["cx", "cy"]].to_numpy() for k, v in d.groupby("k")}
    disp = []
    for k in range(0, N - 1):
        a, b = g.get(k), g.get(k + 1)
        if a is None or b is None or len(b) == 0:
            continue
        dd, _ = cKDTree(b).query(a)
        disp.append(dd)
    disp = np.concatenate(disp)
    st["nn_disp_px_per_frame"] = {q: float(np.percentile(disp, q)) for q in (50, 90, 99, 99.5, 99.9)}

    # 3. background (TRex default rule) and threshold previews
    cap = cv2.VideoCapture(VIDEO)
    idx = np.linspace(0, N - 1, 25).astype(int)
    acc = np.zeros((1024, 1024), np.float64)
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok_, fr = cap.read()
        acc += cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    bg = (acc / len(idx)).astype(np.float32)
    cv2.imwrite(f"{out_dir}/background_mean25.png", bg.astype(np.uint8))
    x0, y0, x1, y1 = ROI
    thr_list = [15, 25, 35, 50]
    comp = {}
    for k in (0, 2400, 4800, 7000):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok_, fr = cap.read()
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = np.abs(gray - bg)
        nv4 = int((d.k == k).sum())
        tiles = []
        for t in thr_list:
            m = np.zeros((1024, 1024), np.uint8)
            m[y0:y1, x0:x1] = (diff[y0:y1, x0:x1] > t).astype(np.uint8)
            n, lab, stats, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
            areas = stats[1:, cv2.CC_STAT_AREA]
            comp[f"k{k}_t{t}"] = {"n_ge30": int((areas >= 30).sum()), "n_ge300": int((areas >= 300).sum()),
                                  "areas_ge300": sorted(int(a) for a in areas if a >= 300), "v4_boxes": nv4}
            vis = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
            vis[m > 0] = (0.5 * vis[m > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
            for j in range(1, n):
                if stats[j, cv2.CC_STAT_AREA] >= 30:
                    xx, yy, ww, hh = stats[j, :4]
                    cv2.rectangle(vis, (int(xx), int(yy)), (int(xx + ww), int(yy + hh)), (0, 255, 0), 1)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 0, 0), 1)
            cv2.putText(vis, f"k={k} thr={t} comps>=300px:{(areas >= 300).sum()} v4:{nv4}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            tiles.append(vis)
        top = np.hstack(tiles[:2]); bot = np.hstack(tiles[2:])
        panel = cv2.resize(np.vstack([top, bot]), (1600, 1600), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"{out_dir}/seg_k{k:04d}.jpg", panel, [cv2.IMWRITE_JPEG_QUALITY, 85])
        # full-res crops of two busy places (left feeding wall, bottom wall) at every threshold
        for name, (cx0, cy0, cx1, cy1) in {"left": (40, 300, 300, 560), "bottom": (450, 820, 800, 1000)}.items():
            crops = [t_[cy0:cy1, cx0:cx1] for t_ in tiles]
            cv2.imwrite(f"{out_dir}/crop_{name}_k{k:04d}.png",
                        cv2.resize(np.hstack(crops), None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST))
    st["components"] = comp
    st["roi"] = ROI
    with open(f"{out_dir}/scene_stats.json", "x") as f:
        json.dump(st, f, indent=1)
    print(json.dumps({k: v for k, v in st.items() if k != "components"}, indent=1))
    for k, v in comp.items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "areas_ge300"}, "areas>=300:", v["areas_ge300"][:25])


if __name__ == "__main__":
    {"scene": scene, "precomputed": precomputed}[sys.argv[1]](sys.argv[2])
