# G03 - OC-SORT (boxmot) on the v4 detector boxes

## 1. What

- **Method:** OC-SORT (Observation-Centric SORT), Cao et al., CVPR 2023 (`ocsort2023` in `docs/references.bib`; candidate table and reference list in section 五 of `docs/0002-candidates-research.md`; original code https://github.com/noahcao/OC_SORT, MIT). Run through the **boxmot 26.0.0** implementation (`boxmot` in `docs/references.bib`, https://github.com/mikel-brostrom/boxmot, AGPL-3.0).
- **Experiment ID:** G03 (generic multi-object-tracking baseline, series G; siblings: G01 ByteTrack, G02 BoT-SORT). It is the second published (CVPR) general baseline next to ByteTrack.
- **This run:** tracking-by-detection. The boxes of our v4 detector (X1, YOLO-pose; only the boxes and scores are used, not the key points) for the 4-minute window are fed frame by frame to boxmot's `OcSort` with **every parameter at its boxmot default**. No training, no tuning, no appearance model, no camera-motion compensation, no RFID. The tracker returns anonymous track ids.
- **Important property of the default:** `use_byte=False`, so every box with score below `det_thresh=0.6` is **discarded** (6161 of 120,156 boxes, 5.13 %). ByteTrack (G01) and BoT-SORT (G02) use such low-score boxes to extend existing tracks. G01 and G03 therefore differ both in the association algorithm and in which boxes are used at all.

Shared code used by this ID: `methods/_shared/mot_baselines/run.py` (shared with G01 and G02). `setup.sh` in the same directory is not used (it only fetches G02's ReID weights).

## 2. Entry point

```bash
# inside the container `trackbench` on gpu-server (CPU only, no GPU, no lock); about 35 s for all 7200 frames
bash methods/G03/run.sh <out_dir> [N_FRAMES=7200]
```

`<out_dir>` must be new (the script refuses to overwrite `run.log`, `done` or `result.csv`). Optional environment variables: `PY` (python of the tool env), `VIDEO`, `DETS`; the defaults are the container layout below. Run it in the background with `docker exec -d trackbench bash -c '...'` when needed.

| | |
|---|---|
| Where | gpu-server, container `trackbench` (uid 1048, no root). `/workspace` = `<workdir>` on the host. |
| Video | `/workspace/data/rec1_0000-0400.mp4`: 0:00-4:00 of the recording, H.264 (libx264, crf 14, GOP 30, yuv420p), constant 30 fps, 1024x1024, 7200 frames, sha256 `ba6e4f754c86ccb9417e33f8827e5dd4b202fc59205ee7b5d742539728bae5be`. Video frame k = `frame_id` 4052512 + k. Made by `data/prepare_inputs_v2.sh`. |
| Detections | `/workspace/data/v4_detections_window.csv` (sha256 `7bb9be6050dcc73cdf9c9015f147e12cbb236a682c6d655973eb4e1ee9d8a321`; columns `frame_id, detection_id, score, cx, cy, w, h` + 8 key points). It holds the first 10 minutes (frame_id 4052512-4070511, 293,783 rows) of the detector output; this run uses **frame_id 4052512-4059711: 120,156 boxes, all 7200 frames have at least one box**, scores 0.3504-0.7918 (median 0.7186). |
| Tool env | `/workspace/envs/common3` (shared, used read-only), see section 4. |
| Output | `<out_dir>/result.csv` (`frame_id,track_id,cx,cy,w,h`), `selfcheck.json` (coordinate self-check), `params.json` (the tracker configuration that boxmot reports, versions, argv), `run.log`, `done` (`exit=<rc>`). |

What `run.sh` does: (1) checks that the env exists and has boxmot 26.0.0 (if the env is missing it is built with `data/make_common_env.sh`; this branch was not exercised); (2) `python -I methods/_shared/mot_baselines/run.py --tracker ocsort --video ... --dets ... --out <out_dir> --max-frames N`. `run.py` decodes the video sequentially with OpenCV, calls `tracker.update(dets_k, frame_k)` once per frame (an empty array for frames without boxes), writes the unified CSV and runs the self-check.

## 3. Configuration

Nothing was tuned. All tracker parameters are the boxmot 26.0.0 defaults (`boxmot/configs/trackers/ocsort.yaml`, `boxmot/trackers/ocsort/config.py` in the env; the values reported by the running tracker are in `params.json` of the archived run). The tracker is created with `create_tracker("ocsort")`, i.e. without any argument.

Differences from "boxmot called with its documented defaults" (also in `config.json`):

| Parameter | Value used | Default | Why |
|---|---|---|---|
| input score filter | none; all 120,156 boxes of the window are passed in | not a boxmot parameter | fairness / scene: the same boxes go to every tracker, the tracker's own thresholds decide (here `det_thresh` 0.6 removes 6161 boxes) |
| class column | 0 for every box | boxmot input is `[x1,y1,x2,y2,score,class]` | needed to run (single class); `per_class=False` |
| `frame_rate` | not set | boxmot 26.0.0 OcSort has no such parameter | lifetimes are counted in frames (`max_age=30`), the 30 fps of this video |

Effective tracker parameters (all defaults):

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| `det_thresh` (boxes below it are discarded) | 0.6 | `use_byte` (low-score second pass) | **False** |
| `min_conf` (only used when `use_byte` is True) | 0.1 | `delta_t` (observation look-back, frames) | 3 |
| `inertia` | 0.1 | `max_age` / `min_hits` / `max_obs` | 30 / 3 / 50 |
| `asso_func` / `iou_threshold` | iou / 0.3 | `fuse_detection_score` | False |
| Kalman filter | `xysr`, all noise scales 1.0, `variable_dt=False` | `use_cmc` (camera-motion compensation) | False |
| `motion_fusion` | off | `per_class` | False |

Effect of the thresholds on this input: the detector's lowest score is 0.3504; 94.87 % of the 120,156 boxes have score >= 0.6; the 6161 boxes (5.13 %) below `det_thresh` never reach the tracker's association step (verified in `boxmot/trackers/ocsort/tracker.py`: the low-score batch is only used when `use_byte` is True).

## 4. Environment

- No method-specific env: the shared tool env **`/workspace/envs/common3`** (CPython 3.11.15, uv 0.11.7 venv), used read-only. Exact package list: [`env.txt`](env.txt) (`uv pip freeze`, identical to `envs/common3.freeze.txt` written when the env was built).
- Relevant versions: boxmot 26.0.0 (PyPI release; no git commit, installed from the Tsinghua PyPI mirror), numpy 2.2.6, pandas 2.3.3, scipy 1.17.1, scikit-learn 1.9.1, lapcpp 1.2.1, filterpy 1.4.5, opencv-python-headless 5.1.0.95 (cv2 5.1.0), torch 2.6.0+cu124 (imported by `run.py` only to record versions; not used for tracking in G03).
- Install commands: `data/make_common_env.sh` (it is the script that built the env; the same on the cluster as `/workspace/code/make_common_env_v3.sh`): `uv venv /workspace/envs/common3 --python 3.11`, then `uv pip install ... "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" -f https://mirrors.aliyun.com/pytorch-wheels/cu124/ -i https://pypi.tuna.tsinghua.edu.cn/simple`, then `uv pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --override no-gui-opencv.overrides.txt ... "numpy<2.3" pandas scipy opencv-python-headless ultralytics boxmot lap`. That script does **not** pin versions, so a rebuild later can give other versions; `run.sh` stops if boxmot is not 26.0.0, and `env.txt` is the reference list.
- Reproduced with the same list: not tried (the env existed).

## 5. Weights / models

None. OC-SORT in boxmot has no learned component (Kalman filter + IoU association with observation-centric momentum). Nothing is downloaded.

## 6. Compute and time

From the archived log/selfcheck of the run that produced `results/G03.csv` (2026-11-26, 17:35:58-17:36:29 UTC; it ran at the same time as G01's rerun and G02 on the same host):

| | |
|---|---|
| Node / device | gpu-server, CPU only (AMD EPYC 7F52, 2 sockets x 16 cores, 64 logical CPUs; the run sets 16 threads). No GPU, no lock. GPU memory: none. CPU RAM: not recorded. |
| Load detections | 1.3 s |
| Video decode (7200 frames) | 6.5 s |
| Tracking (`update` x 7200) | 16.9 s |
| Loop total | 23.5 s (306 frames/s) |
| `run.sh` start to end (incl. imports and CSV writing) | 31 s |

The reproduction run with this directory's `run.sh` took 25.4 s for the loop (see section 9).

## 7. Changes and patches to the original method, and failures

- **No change to boxmot or to OC-SORT.** The tracker is used through its public `create_tracker` / `update` API.
- Environment patch: boxmot pins `opencv-python==4.11.0.86` (a GUI build that needs libGL, missing in the container). The shared env replaces it by `opencv-python-headless 5.1.0.95` through an override file (`data/make_common_env.sh`). OpenCV only decodes the video and passes the frame to the tracker.
- The video frame is passed to `update()` as boxmot's API requires; boxmot reads the frame size from it. With `use_cmc=False` and no ReID, pixels are not otherwise used (`params.json`: `"cmc": null`).
- Telemetry / network: boxmot 26.0.0 contains no analytics or telemetry code (searched the installed package for telemetry, analytics, sentry, posthog and similar). `ultralytics`, `huggingface_hub`, `gdown` and `requests` are not imported by this pipeline (checked with `sys.modules` after building a tracker and calling `update`). `run.sh` still sets `YOLO_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1` defensively; the archived runs did not set them, which cannot change the result because nothing reads them.
- No failure. The run used the fixed code `/workspace/methods/mot_baselines_b/` (`run.py` sha256 `db7401ad...`, the same file as `methods/_shared/mot_baselines/run.py`). The first-version `run.sh` bug mentioned in G01's README (no `done` file) does not apply.
- Notes in older docs that no longer hold: the card `exp/configs/G03.json` points to `methods/<method>/` (the code is shared with G01 and G02 in `methods/_shared/mot_baselines/`).

## 8. Outputs

- No native file format: boxmot returns, per frame, an array `x1,y1,x2,y2,id,conf,cls,ind`, which `run.py` converts directly.
- `result.csv`: `frame_id,track_id,cx,cy,w,h`, 111,929 rows, 7200 frames (4052512-4059711), 3 decimals. `frame_id = 4052512 + k`; coordinates are in the original 1024x1024 pixel frame (the video is not rescaled); `track_id` is boxmot's anonymous integer id, at most once per frame (asserted); a frame without a track for an animal simply has no row; no NaN; no `mouse_id` column.
- **Box rule:** the method gives boxes, so the box returned by the tracker is used. OC-SORT returns the observation box (the matched detection box itself, not the Kalman state), so every output box equals a detector box of the same frame. A track gets a row only in frames in which it was matched to a detection (`time_since_update < 1`) and has `hit_streak >= min_hits` (3), or during the first 3 frames of the run (`boxmot/trackers/ocsort/tracker.py`, output loop); an unmatched track is not extrapolated into a row.
- Coordinate self-check (not a score; nearest detection with score >= 0.35 in the same frame): pair distance 0.00 px (median, p90 and p99; 100 % below 10 px; it is exactly zero because the output is the detection box); boxes per frame median 16 (5th-95th percentile 13-18, min 10, max 18; detections >= 0.35: median 17); no empty frame; 129 distinct `track_id` values; box size median 45.5 x 37.5 px. Passed.

## 9. Provenance

- **Archived run that produced `results/G03.csv`:** `<workdir>/runs/G03_ocsort/` (container `/workspace/runs/G03_ocsort/`), code `/workspace/methods/mot_baselines_b/run.py` + `run.sh`, run on 2026-11-26. A 900-frame smoke test exists in `runs/G03_ocsort_smoke/`.
- **sha256 of its `result.csv`:** `6b352c553a774e082a4b9258095bd4b69926c728ce2ba68feb591d87c4ffd9eb` (md5 `77fd71ef8175d0f6fa212b87b1091f0e`). The copy on the local machine, `results/G03.csv (results package)`, has the same sha256.
- **Reproduction with this directory (2026-11-27):** `bash methods/G03/run.sh /workspace/runs/G03_paperprep` on gpu-server, CPU, full 7200 frames: `/workspace/runs/G03_paperprep/result.csv` has sha256 `6b352c553a774e082a4b9258095bd4b69926c728ce2ba68feb591d87c4ffd9eb`, **byte-identical** to the archived file; `selfcheck.json` equal except the timings; `params.json` equal except the code and output paths. The run is deterministic.
- **Archived notes:** `experiments/G03_ocsort_v4det/` (`notes.md`, `G03_ocsort_params.json`, `G03_ocsort_selfcheck.json`, `G03_ocsort_run.log`); experiment card `exp/configs/G03.json`.
