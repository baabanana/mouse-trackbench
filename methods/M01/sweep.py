# Threshold comparison used to pick intensity_ths / area_ths (blob counts and areas only, no ground truth).
# Run inside the container: /workspace/envs/idtrackerai/bin/python -I sweep.py   (cluster copy: /workspace/runs/M01_idtrackerai_segprev/sweep.py)
import cv2, numpy as np
from idtrackerai.base.animals_detection.segmentation import process_frame
from idtrackerai.utils import build_ROI_mask_from_list
roi = build_ROI_mask_from_list(["+ Polygon [[45, 35], [1010, 35], [1010, 990], [45, 990]]"], 1024, 1024)
cap = cv2.VideoCapture("/workspace/data/rec1_0000-0400.mp4")
frames = []
for k in range(0, 7200, 120):
    cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, f = cap.read(); frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
for th in (70, 75, 80, 85, 90, 95, 100, 110):
    for amin in (150, 250, 350):
        n = []; small = 0; tot = 0; big = []
        for g in frames:
            areas, cnts, _ = process_frame(g, (0, th), (amin, 1e9), roi, None)
            n.append(len(areas)); tot += len(areas); small += sum(a < 400 for a in areas); big += [a for a in areas if a > 1300]
        n = np.array(n)
        print(f"th={th:3d} amin={amin} blobs/frame mean={n.mean():.2f} min={n.min()} max={n.max()} >19:{(n>19).sum()} blobs<400px:{small/tot:.3f} merged(>1300px) per frame:{len(big)/len(frames):.2f}")
