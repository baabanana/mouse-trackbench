"""Alignment check (D01): decoded window frame k <-> frame_id 4052512 + k, and the box coordinate space.

usage (container trackbench, env common2):
  python align_check.py VIDEO OUT_DIR [--model X1.pt]      OUT_DIR must not exist

1. Pictures: old boxes (segments/tracks_window.csv, green) and v4 detections (score >= 0.35, red) drawn on decoded frames
   at chunk boundaries and a few other places -> OUT_DIR/k<index>_f<frame_id>.jpg
2. Numbers: re-run the v4 detector (X1.pt, imgsz 1024, conf 0.35, iou 0.6) on sampled decoded frames and match its boxes
   (IoU >= 0.5) to detections.csv at frame offsets -3..+3. The best offset must be 0 everywhere -> OUT_DIR/offsets.csv
   Same for the old boxes vs the re-run detector (different detector, lower match, but the best offset must still be 0).
"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

F0 = 4052512
D = "/workspace/data"


def boxes(d):
    return np.c_[d.cx - d.w / 2, d.cy - d.h / 2, d.cx + d.w / 2, d.cy + d.h / 2]


def iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter)


def share(a, b, thr):
    M = iou(a, b)
    return float((M.max(1) >= thr).mean()) if len(a) and len(b) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--model", default="/workspace/data/X1.pt")  # = mouse-pose8 pose8v4-x.pt
    a = ap.parse_args()
    os.makedirs(a.out)
    old = pd.read_csv(f"{D}/old_tracks_window.csv")
    det = pd.read_csv(f"{D}/v4_detections_window.csv", usecols=["frame_id", "score", "cx", "cy", "w", "h"])
    det = det[det.score >= 0.35]
    og, dg = dict(tuple(old.groupby("frame_id"))), dict(tuple(det.groupby("frame_id")))
    empty = old.iloc[:0]

    rng = np.random.default_rng(0)
    pics = [] if os.environ.get("NO_PICS") else [0, 899, 900, 3599, 3600, 6300, 7199]
    sample = sorted(set([0, 1, 2, 3] + [c * 900 + d for c in range(1, 8) for d in (-2, -1, 0, 1)] + [7197, 7198, 7199]
                        + list(rng.integers(0, 7200, 20))))
    want = set(pics) | set(sample)
    frames = {}
    cap = cv2.VideoCapture(a.video); k = 0
    while k <= max(want):
        ok, img = cap.read()
        if not ok:
            break
        if k in want:
            frames[k] = img
        k += 1
    n_read = k
    for k in pics:
        img = frames[k].copy(); f = F0 + k
        for d, col in ((og.get(f, empty), (0, 255, 0)), (dg.get(f, empty), (0, 0, 255))):
            for x1, y1, x2, y2 in boxes(d).astype(int):
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 1)
        cv2.putText(img, f"k={k} frame_id={f} green=old red=v4det", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(f"{a.out}/k{k:04d}_f{f}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        # 3x zoom of a busy 256x256 patch around the median box position, for a close look
        d = og.get(f, empty)
        if len(d):
            cx, cy = int(np.clip(d.cx.median(), 128, 896)), int(np.clip(d.cy.median(), 128, 896))
            crop = cv2.resize(img[cy - 128:cy + 128, cx - 128:cx + 128], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(f"{a.out}/k{k:04d}_f{f}_zoom.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])

    from ultralytics import YOLO
    model = YOLO(a.model)
    rows = []
    for k in sample:
        r = model.predict(frames[k], imgsz=1024, conf=0.35, iou=0.6, half=True, verbose=False, device=0)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        row = {"k": k, "frame_id": F0 + k, "rerun_boxes": len(xyxy)}
        for off in range(-3, 4):
            f = F0 + k + off
            row[f"det{off:+d}"] = share(xyxy, boxes(dg.get(f, empty)), 0.5)
            row[f"old{off:+d}"] = share(xyxy, boxes(og.get(f, empty)), 0.3)
            M = iou(xyxy, boxes(dg.get(f, empty)))
            row[f"detiou{off:+d}"] = float(M.max(1).mean()) if M.size else np.nan   # mean best IoU: peaks sharply at the true offset
            c = (xyxy[:, :2] + xyxy[:, 2:]) / 2; dd = dg.get(f, empty)
            row[f"detdist{off:+d}"] = float(np.median(np.min(np.hypot(c[:, None, 0] - dd.cx.values[None], c[:, None, 1] - dd.cy.values[None]), 1))) if len(dd) and len(c) else np.nan
        rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(f"{a.out}/offsets.csv", index=False)
    detc = [f"det{o:+d}" for o in range(-3, 4)]; oldc = [f"old{o:+d}" for o in range(-3, 4)]
    s = {"video": a.video, "frames_read": n_read, "sampled": len(sample),
         "det_mean_by_offset": t[detc].mean().round(4).to_dict(), "old_mean_by_offset": t[oldc].mean().round(4).to_dict(),
         "det_best_offset_counts": t[detc].idxmax(axis=1).value_counts().to_dict(),
         "old_best_offset_counts": t[oldc].idxmax(axis=1).value_counts().to_dict(),
         "det_at_0_min": float(t["det+0"].min()),
         "detiou_mean_by_offset": t[[f"detiou{o:+d}" for o in range(-3, 4)]].mean().round(4).to_dict(),
         "detdist_median_by_offset": t[[f"detdist{o:+d}" for o in range(-3, 4)]].median().round(3).to_dict(),
         "detiou_best_offset_counts": t[[f"detiou{o:+d}" for o in range(-3, 4)]].idxmax(axis=1).value_counts().to_dict()}
    json.dump(s, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
