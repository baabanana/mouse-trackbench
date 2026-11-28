"""Headless stand-in for idtracker.ai's segmentation GUI.

Draws idtracker.ai's own segmentation (it imports idtrackerai.base.animals_detection.segmentation.process_frame,
idtrackerai.utils.build_ROI_mask_from_list and the background code, so the rule is exactly the tracker's:
gray -> inRange(intensity_ths) [or |bkg - frame| > intensity_ths[0] with use_bkg] -> AND ROI mask ->
external contours -> keep area_ths[0] <= area <= area_ths[1]) on a few frames, so the segmentation parameters
can be chosen by looking at the result, as the official workflow does in the GUI.

Run inside the container with the idtracker.ai env:
  /workspace/envs/idtrackerai/bin/python -I preview_segmentation.py --out DIR --frames 0 332 ... \
      --intensity 0 90 --area 400 6000 [--bkg] --roi '+ Polygon [[45,35],[1010,35],[1010,990],[45,990]]'
Writes DIR/k<frame>.png (full frame) and DIR/k<frame>_walls.png (left/right wall strips, 2x) plus DIR/summary.txt.
Refuses to write into an existing directory.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from idtrackerai import Session
from idtrackerai.base.animals_detection.segmentation import compute_background, process_frame, to_gray_scale
from idtrackerai.utils import build_ROI_mask_from_list

ap = argparse.ArgumentParser()
ap.add_argument("--video", default="/workspace/data/rec1_0000-0400.mp4")
ap.add_argument("--out", required=True)
ap.add_argument("--frames", type=int, nargs="+", required=True)
ap.add_argument("--intensity", type=float, nargs=2, required=True)
ap.add_argument("--area", type=float, nargs=2, required=True)
ap.add_argument("--bkg", action="store_true")
ap.add_argument("--bkg-stat", default="median")
ap.add_argument("--bkg-frames", type=int, default=50)
ap.add_argument("--roi", nargs="*", default=None)
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=False)

cap = cv2.VideoCapture(a.video)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
roi_mask = build_ROI_mask_from_list(a.roi, W, H) if a.roi else None

bkg = None
if a.bkg:
    _n, _, _ti, episodes = Session.get_processing_episodes([Path(a.video)], 500, None)
    bkg = compute_background(episodes, a.bkg_frames, a.bkg_stat)
    cv2.imwrite(str(out / "background.png"), bkg)

lines = [f"params: {json.dumps(vars(a))}"]
for k in a.frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, frame = cap.read()
    assert ok, k
    gray = to_gray_scale(frame)
    ith = list(a.intensity)
    if bkg is not None and ith[0] == 0:  # same fix-up as idtrackerai get_blobs_in_frame
        ith = [ith[1], 255]
    areas, contours, _ = process_frame(frame, ith, a.area, roi_mask, bkg)

    # raw foreground (before the area filter) to show what was rejected
    if bkg is None:
        fg = cv2.inRange(gray, ith[0], ith[1])
    else:
        fg = (cv2.absdiff(bkg, gray) > ith[0]).astype(np.uint8) * 255
    if roi_mask is not None:
        fg = cv2.bitwise_and(fg, roi_mask)
    all_cnts = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]

    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    tint = vis.copy()
    tint[fg > 0] = (255, 120, 0)  # blue-ish: foreground pixels
    vis = cv2.addWeighted(vis, 0.6, tint, 0.4, 0)
    if roi_mask is not None:
        rc = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(vis, rc, -1, (0, 255, 255), 1)
    rejected = []
    for c in all_cnts:
        ar = cv2.contourArea(c)
        if not (a.area[0] <= ar <= a.area[1]) and ar >= 30:
            rejected.append(ar)
            cv2.drawContours(vis, [c], -1, (0, 0, 255), 1)
            x, y, _, _ = cv2.boundingRect(c)
            cv2.putText(vis, f"{ar:.0f}", (x, max(10, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    for c, ar in zip(contours, areas):
        c2 = c.reshape(-1, 1, 2).astype(np.int32)
        cv2.drawContours(vis, [c2], -1, (0, 255, 0), 1)
        x, y, w, h = cv2.boundingRect(c2)
        cv2.putText(vis, f"{ar:.0f}", (x, max(10, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 0), 1)
    cv2.putText(vis, f"k={k} blobs={len(contours)} ith={ith} area={a.area} bkg={a.bkg}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    cv2.imwrite(str(out / f"k{k:04d}.png"), vis)
    walls = np.hstack([vis[:, 0:260], vis[:, 764:1024]])
    walls = cv2.resize(walls, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / f"k{k:04d}_walls.png"), walls)

    inroi = gray[roi_mask > 0] if roi_mask is not None else gray.ravel()
    pct = np.percentile(inroi, [1, 2, 5, 10, 25, 50, 75, 95]).round(0).tolist()
    lines.append(
        f"k={k} blobs={len(contours)} areas={sorted(int(x) for x in areas)} "
        f"rejected(>=30px)={sorted(int(x) for x in rejected)} gray_pct[1,2,5,10,25,50,75,95]={pct}"
    )
(out / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
