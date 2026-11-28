"""Extract given window frames (k = frame_id - 4052512) from a window video as JPEG (quality 95). OUT_DIR must not exist.
usage: python extract_frames.py VIDEO OUT_DIR k1 k2 ...
"""
import os, sys
import cv2
video, out, ks = sys.argv[1], sys.argv[2], sorted(set(int(k) for k in sys.argv[3:]))
os.makedirs(out)
cap = cv2.VideoCapture(video); k = 0
while k <= ks[-1]:
    ok, img = cap.read()
    if not ok:
        sys.exit(f"read failed at {k}")
    if k in ks:
        cv2.imwrite(f"{out}/k{k:04d}_f{4052512 + k}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    k += 1
print("ok", len(ks))
