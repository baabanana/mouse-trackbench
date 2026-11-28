# Common instructions for every run (public version)

Every method was installed and run by a separate agent working from the same written brief; scoring was done afterwards,
centrally, by `eval/`. This is the public version of that brief (translated from Chinese; section numbers kept, because the
run READMEs cite them). Sections 1 and 2 (how to reach the GPU server, and the house rules there: no deletion or overwriting,
absolute paths, shared environments read-only, no upload of data to any external service) are summarised in one line each.

## 1. Server access

Through the lab's jump host; only small files (scripts, CSV, logs, < 50 MB per transfer) go through it. Code, weights and
packages are downloaded by the server itself from GitHub, PyPI mirrors, a PyTorch wheel mirror (cu124), hf-mirror.com and
conda-forge.

## 2. Server rules

Nothing is deleted or overwritten (an existing output directory is an error; a wrong file is reported, not removed); only
the container `trackbench` is used; the shared environments are used but never modified (a broken dependency means a new
environment directory); no data, annotations or results are uploaded anywhere.

## 3. Inputs (inside the container, `/workspace` = the work directory)

| path | content |
|---|---|
| `/workspace/data/rec1_0000-0400.mp4` | 0:00–4:00, H.264, constant 30 fps, 1024×1024, 7,200 frames, GOP 30. **Decoded frame k (from 0) = frame_id 4052512 + k.** The preferred input |
| `/workspace/data/rec1_0000-0400_copy.mp4` | the same 4 minutes, original HEVC chunks concatenated without re-encoding |
| `/workspace/data/v4_detections_window.csv` | our v4 detector's detections: `frame_id, detection_id, score, cx, cy, w, h` and 8 keypoints `nose, left_ear, right_ear, neck, back, tail_base, head, lumbar`, each `_x, _y, _score`. (The brief said "score ≥ 0.2"; the file's minimum score is in fact 0.3504; the v4 pipeline's own tracker uses 0.35) |
| `/workspace/data/old_tracks_window.csv` | the previous tracker's boxes (reference only, never an input) |
| `/workspace/data/frames_window.csv` | frame_id ↔ window index ↔ original chunk / frame in chunk |
| the 8-keypoint pose dataset | Ultralytics YOLO-pose format, train 1237 / val 142 / test 138 images, one class (mouse), keypoint order as above, `flip_idx [0,2,1,3,4,5,6,7]`; read only; the v4 detector was trained on it (the public mouse-pose8 dataset v4 is this dataset without its 626 `legacy2025` images) |
| `/workspace/data/X1.pt` | the v4 detector weights (= mouse-pose8 `pose8v4-x.pt`, imgsz 1024), read only |
| `/workspace/envs/common3` | shared tools env (torch 2.6.0+cu124, ultralytics, boxmot, opencv, pandas, scipy): `data/make_common_env.sh` |

Scene: infrared, grey (three equal channels), light bedding, black mice, good contrast. Square arena with doorways in all
four walls (mice enter the wall holes and are partly visible), feeding and drinking areas along the left and right walls
(mice often pile up there), a long slanted trough in the middle, a large ramp / hut on the right, a few small blocks and
toys. Mice are small: median box about 45×37 px (area median 1620 px², 5–95 %: 1070–2480 px²); 16–17 visible boxes per
frame (19 mice, some hidden in wall holes or the hut, or on top of each other). Arena ROI (a scene parameter methods may
use): every v4 box lies within x 45–1010, y 35–990.

## 4. Common output format

Each run writes one CSV:

```
frame_id,track_id,cx,cy,w,h[,mouse_id]
```

- `frame_id` = 4052512 + decoded frame index k; must cover at least 4052512–4059711.
- `track_id`: integer, the method's own identity label, unchanged (anonymous labels are fine); at most once per frame.
- `cx, cy, w, h`: box centre and size in original 1024×1024 pixels (scaled back if the method resized the video).
  - methods that give boxes or masks: the box, or the mask's bounding box;
  - methods that give only keypoints: the bounding box of the confident keypoints, each side at least 20 px;
  - methods that give only centroids: a fixed 45×37 box centred on the centroid;
  - which of these was used is stated in the run's README.
- A method that reports "animal missing in this frame" writes no row (no NaN).
- `mouse_id` only if the method itself outputs RFID card ids (none of the published methods does).

Each converter runs a **coordinate self-check** (not a score): match its boxes frame by frame to the v4 detections
(score ≥ 0.35) by nearest centre and report the median distance (should be < 10 px) and the distribution of boxes per
frame. A large median means a coordinate or frame-index error.

## 5. GPU

Only the two RTX 3090 (24 GB) of one server. Each card has two slots with lock files (`flock`); every GPU job takes its
slot's lock and sets `CUDA_VISIBLE_DEVICES`; because another method may use the card's other slot, a single job should stay
below about 9 GB (smaller training batches, inference in segments). Other users' resident processes took 3–8 GB per card.
CPU threads ≤ 16.

## 6. Deliverables per method

`setup.sh` (new environment, code and weights at fixed versions / commits), `run.sh` (video and optional v4 detections →
the method's native output, parameters fixed in the script), `convert.py` (native output → the CSV of section 4, with the
coordinate self-check), `README.md` (versions, settings and where each comes from — official recommendation or our scene
parameter —, whether anything was trained or tuned on our data and for how long, what had to be changed to make it run,
time and GPU per step, problems, and the reason if it could not be run). No accuracy is computed by the method agents.

## 7. Budget and stopping

About 3 hours per method in total. A 900-frame (30 s) smoke test first, then the full 4 minutes. Stuck on one problem for
more than 45 minutes → stop and report. A method that cannot be run is a valid result if the reason (the error, what is
missing) is written down.
