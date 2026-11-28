# G01 - ByteTrack (boxmot) on the v4 detector boxes

## 1. What

- **Method:** ByteTrack, Zhang et al., ECCV 2022 (`bytetrack2022` in `docs/references.bib`; candidate table, section 二.6 and the reference list in section 五 of `docs/0002-candidates-research.md`). Run through the **boxmot 26.0.0** implementation (`boxmot` in `docs/references.bib`, https://github.com/mikel-brostrom/boxmot, AGPL-3.0).
- **Experiment ID:** G01 (generic multi-object-tracking baseline, series G; siblings: G02 BoT-SORT, G03 OC-SORT).
- **This run:** tracking-by-detection. The boxes of our v4 detector (X1, YOLO-pose; only the boxes and scores are used, not the key points) for the 4-minute window are fed frame by frame to boxmot's `ByteTrack` with **every parameter at its boxmot default**. No training, no tuning, no appearance model, no camera-motion compensation, no RFID. The tracker returns anonymous track ids.

Shared code used by this ID: `methods/_shared/mot_baselines/run.py` (shared with G02 and G03). `setup.sh` in the same directory is not used (it only fetches G02's ReID weights).

## 2. Entry point

```bash
# inside the container `trackbench` on gpu-server (CPU only, no GPU, no lock); about 25 s for all 7200 frames
bash methods/G01/run.sh <out_dir> [N_FRAMES=7200]
```

`<out_dir>` must be new (the script refuses to overwrite `run.log`, `done` or `result.csv`). Optional environment variables: `PY` (python of the tool env), `VIDEO`, `DETS`; the defaults are the container layout below. Run it in the background with `docker exec -d trackbench bash -c '...'` when needed.

| | |
|---|---|
| Where | gpu-server, container `trackbench` (uid 1048, no root). `/workspace` = `<workdir>` on the host. |
| Video | `/workspace/data/rec1_0000-0400.mp4`: 0:00-4:00 of the recording, H.264 (libx264, crf 14, GOP 30, yuv420p), constant 30 fps, 1024x1024, 7200 frames, sha256 `ba6e4f754c86ccb9417e33f8827e5dd4b202fc59205ee7b5d742539728bae5be`. Video frame k = `frame_id` 4052512 + k. Made by `data/prepare_inputs_v2.sh`. |
| Detections | `/workspace/data/v4_detections_window.csv` (sha256 `7bb9be6050dcc73cdf9c9015f147e12cbb236a682c6d655973eb4e1ee9d8a321`; columns `frame_id, detection_id, score, cx, cy, w, h` + 8 key points). It holds the first 10 minutes (frame_id 4052512-4070511, 293,783 rows) of the detector output; this run uses **frame_id 4052512-4059711: 120,156 boxes, all 7200 frames have at least one box**, scores 0.3504-0.7918 (median 0.7186). |
| Tool env | `/workspace/envs/common3` (shared, used read-only), see section 4. |
| Output | `<out_dir>/result.csv` (`frame_id,track_id,cx,cy,w,h`), `selfcheck.json` (coordinate self-check), `params.json` (the tracker configuration that boxmot reports, versions, argv), `run.log`, `done` (`exit=<rc>`). |

What `run.sh` does: (1) checks that the env exists and has boxmot 26.0.0 (if the env is missing it is built with `data/make_common_env.sh`; this branch was not exercised); (2) `python -I methods/_shared/mot_baselines/run.py --tracker bytetrack --video ... --dets ... --out <out_dir> --max-frames N`. `run.py` decodes the video sequentially with OpenCV, calls `tracker.update(dets_k, frame_k)` once per frame (an empty array for frames without boxes), writes the unified CSV and runs the self-check.

## 3. Configuration

Nothing was tuned. All tracker parameters are the boxmot 26.0.0 defaults (`boxmot/configs/trackers/bytetrack.yaml`, `boxmot/trackers/bytetrack/config.py` in the env; the values reported by the running tracker are in `params.json` of the archived run). The tracker is created with `create_tracker("bytetrack")`, i.e. without any argument.

Differences from "boxmot called with its documented defaults" (also in `config.json`):

| Parameter | Value used | Default | Why |
|---|---|---|---|
| input score filter | none; all 120,156 boxes of the window are passed in | not a boxmot parameter | fairness / scene: the same boxes go to every tracker, the tracker's own thresholds decide |
| class column | 0 for every box | boxmot input is `[x1,y1,x2,y2,score,class]` | needed to run (single class); `per_class=False` |
| `frame_rate` | not set | boxmot 26.0.0 ByteTrack has no such parameter | lifetimes are counted in frames (`max_lost_frames=30`), which is the original frame_rate 30 / track_buffer 30 for this 30 fps video (the experiment card `exp/configs/G01.json` says "frame_rate=30") |

Effective tracker parameters (all defaults):

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| `track_thresh` (first-pass matching; minimum score to start a new track) | 0.6 | `min_conf` (lower bound of the low-score second pass) | 0.1 |
| `match_thresh` (first pass, IoU distance) | 0.9 | `second_match_thresh` | 0.5 |
| `unconfirmed_match_thresh` | 0.7 | `max_lost_frames` | 30 |
| `fuse_first_associate` / `fuse_unconfirmed_associate` | True / True | `duplicate_distance_thresh` | 0.15 |
| `max_age` / `min_hits` / `max_obs` | 30 / 3 / 50 | `asso_func` / `iou_threshold` | iou / 0.3 |
| Kalman filter | `xyah`, all noise scales 1.0, `variable_dt=False` | `use_cmc` (camera-motion compensation) | False |
| `motion_fusion` | off | `per_class` | False |

Effect of the thresholds on this input (the detector's lowest score is 0.3504, so `min_conf` 0.1 never excludes a box): 94.87 % of the 120,156 boxes have score >= 0.6. The 6161 boxes (5.13 %) below `track_thresh` can only extend existing tracks in the second pass, they can never start a track.

## 4. Environment

- No method-specific env: the shared tool env **`/workspace/envs/common3`** (CPython 3.11.15, uv 0.11.7 venv), used read-only. Exact package list: [`env.txt`](env.txt) (`uv pip freeze`, identical to `envs/common3.freeze.txt` written when the env was built).
- Relevant versions: boxmot 26.0.0 (PyPI release; no git commit, installed from the Tsinghua PyPI mirror), numpy 2.2.6, pandas 2.3.3, scipy 1.17.1, scikit-learn 1.9.1, lapcpp 1.2.1, filterpy 1.4.5, opencv-python-headless 5.1.0.95 (cv2 5.1.0), torch 2.6.0+cu124 (imported by `run.py` only to record versions; not used for tracking in G01).
- Install commands: `data/make_common_env.sh` (it is the script that built the env; the same on the cluster as `/workspace/code/make_common_env_v3.sh`): `uv venv /workspace/envs/common3 --python 3.11`, then `uv pip install ... "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" -f https://mirrors.aliyun.com/pytorch-wheels/cu124/ -i https://pypi.tuna.tsinghua.edu.cn/simple`, then `uv pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --override no-gui-opencv.overrides.txt ... "numpy<2.3" pandas scipy opencv-python-headless ultralytics boxmot lap`. That script does **not** pin versions, so a rebuild later can give other versions; `run.sh` stops if boxmot is not 26.0.0, and `env.txt` is the reference list.
- Reproduced with the same list: not tried (the env existed).

## 5. Weights / models

None. ByteTrack in boxmot has no learned component (Kalman filter + IoU association). Nothing is downloaded.

## 6. Compute and time

From the archived log/selfcheck of the run that produced `results/G01.csv` (2026-11-26, 17:33:44-17:34:08 UTC):

| | |
|---|---|
| Node / device | gpu-server, CPU only (AMD EPYC 7F52, 2 sockets x 16 cores, 64 logical CPUs; the run sets 16 threads). No GPU, no lock. GPU memory: none. CPU RAM: not recorded. |
| Load detections | 1.3 s |
| Video decode (7200 frames) | 5.9 s |
| Tracking (`update` x 7200) | 10.4 s |
| Loop total | 16.5 s (437 frames/s) |
| `run.sh` start to end (incl. imports and CSV writing) | 24 s |

The reproduction run with this directory's `run.sh` took 17.1 s for the loop (see section 9).

## 7. Changes and patches to the original method, and failures

- **No change to boxmot or to ByteTrack.** The tracker is used through its public `create_tracker` / `update` API.
- Environment patch: boxmot pins `opencv-python==4.11.0.86` (a GUI build that needs libGL, missing in the container). The shared env replaces it by `opencv-python-headless 5.1.0.95` through an override file (`data/make_common_env.sh`). OpenCV only decodes the video and passes the frame to the tracker.
- The video frame is passed to `update()` as boxmot's API requires; boxmot reads the frame size from it. With `use_cmc=False` and no ReID, pixels are not otherwise used (`params.json`: `"cmc": null`).
- Telemetry / network: boxmot 26.0.0 contains no analytics or telemetry code (searched the installed package for telemetry, analytics, sentry, posthog and similar). `ultralytics`, `huggingface_hub`, `gdown` and `requests` are not imported by this pipeline (checked with `sys.modules` after building a tracker and calling `update`). `run.sh` still sets `YOLO_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1` defensively; the archived runs did not set them, which cannot change the result because nothing reads them.
- **Failure in the first run (no effect on the result):** `run.sh` v1 (`/workspace/methods/mot_baselines/run.sh`) wrapped the job in `{ ...; exit $rc; } > log`, so the `exit` ended the script before `done` was written. The first run `G01_bytetrack` completed (`run.log`: `rc=0`); `done` was written by hand with a note. The fixed script (`/workspace/methods/mot_baselines_b/`) was used for the complete rerun `G01_bytetrack_b`, whose `result.csv` is byte-identical.
- Two code versions existed on the cluster: `mot_baselines/run.py` (sha256 `ff8ebabc...`, used for the first G01 run) and `mot_baselines_b/run.py` (sha256 `db7401ad...`, used for the G01 rerun, G02 and G03). They differ only in the docstring, the `--tracker` choices (`ocsort` added), and a shape assertion on the tracker output instead of `reshape(-1, 8)`. The version in `methods/_shared/mot_baselines/run.py` is the second one, byte for byte.
- Notes in older docs that no longer hold: the card `exp/configs/G01.json` says "boxes with score >= 0.2" (the file has no box below 0.3504, so these are all boxes in the file) and points to `methods/bytetrack/README.md` (this directory replaces it).

## 8. Outputs

- No native file format: boxmot returns, per frame, an array `x1,y1,x2,y2,id,conf,cls,ind`, which `run.py` converts directly.
- `result.csv`: `frame_id,track_id,cx,cy,w,h`, 117,433 rows, 7200 frames (4052512-4059711), 3 decimals. `frame_id = 4052512 + k`; coordinates are in the original 1024x1024 pixel frame (the video is not rescaled); `track_id` is boxmot's anonymous integer id, at most once per frame (asserted); a frame without a track for an animal simply has no row; no NaN; no `mouse_id` column.
- **Box rule:** the method gives boxes, so the box returned by the tracker is used (not the raw detection). ByteTrack returns the Kalman-filter state box: its center is within a median of 0.25 px of the detection it was matched to. Rows are written only for activated tracks that are in the tracked state in the current frame (`boxmot/trackers/bytetrack/tracker.py`, last lines of `update`); a lost track is not extrapolated into a row.
- Coordinate self-check (not a score; nearest detection with score >= 0.35 in the same frame; all rows had a detection in their frame): pair distance median 0.25 px, p90 1.05, p99 3.45, 99.98 % below 10 px; boxes per frame median 16 (5th-95th percentile 15-18, max 19; detections >= 0.35: median 17); no empty frame; 103 distinct `track_id` values; box size median 45.5 x 37.3 px. Passed.

## 9. Provenance

- **Archived run that produced `results/G01.csv`:** `<workdir>/runs/G01_bytetrack/` (container `/workspace/runs/G01_bytetrack/`), code `/workspace/methods/mot_baselines/run.py` v1, run on 2026-11-26.
- **sha256 of its `result.csv`:** `7a5c54e1e088d0481092f00f4ef20cb16a38171c5e74ab8c454fb57e15ec41b4` (md5 `45a36dd1d546657797adb2ff922e7dc0`). The copy on the local machine, `results/G01.csv (results package)`, has the same sha256.
- **Rerun with the fixed code:** `runs/G01_bytetrack_b/` (`mot_baselines_b`), `result.csv` byte-identical (same sha256).
- **Reproduction with this directory (2026-11-27):** `bash methods/G01/run.sh /workspace/runs/G01_paperprep` on gpu-server, CPU, full 7200 frames: `/workspace/runs/G01_paperprep/result.csv` has sha256 `7a5c54e1e088d0481092f00f4ef20cb16a38171c5e74ab8c454fb57e15ec41b4`, **byte-identical** to the archived file; `selfcheck.json` equal except the timings (loop 17.1 s). The run is deterministic.
- **Archived notes:** `experiments/G01_bytetrack_v4det/` (`notes.md`, `G01_bytetrack_params.json`, `G01_bytetrack_selfcheck.json`, `G01_bytetrack_run.log`, and `rerun_b/` for the rerun); experiment card `exp/configs/G01.json`.
