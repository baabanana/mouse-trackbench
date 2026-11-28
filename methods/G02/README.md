# G02 - BoT-SORT with ReID (boxmot) on the v4 detector boxes

## 1. What

- **Method:** BoT-SORT, Aharon et al., arXiv 2206.14651, 2022 (`botsort2022` in `docs/references.bib`; **preprint only**, no published version found; candidate table and reference list in section 五 of `docs/0002-candidates-research.md`; original code https://github.com/NirAharon/BoT-SORT, MIT). Run through the **boxmot 26.0.0** implementation (`boxmot` in `docs/references.bib`, https://github.com/mikel-brostrom/boxmot, AGPL-3.0).
- **Experiment ID:** G02 (generic multi-object-tracking baseline, series G; siblings: G01 ByteTrack, G03 OC-SORT).
- **This run:** tracking-by-detection with appearance. The boxes of our v4 detector (X1, YOLO-pose; only the boxes and scores are used, not the key points) for the 4-minute window are fed frame by frame, together with the video frame, to boxmot's `BotSort` with **every tracker parameter at its boxmot default**: ReID appearance embeddings **on** (boxmot's default model OSNet x0.25 trained on MSMT17, a person re-identification set; not trained or fine-tuned here), camera-motion compensation (GMC, sparse optical flow) **on** although the camera is static. No training, no tuning, no RFID. The tracker returns anonymous track ids.

Shared code used by this ID: `methods/_shared/mot_baselines/run.py` (shared with G01 and G03) and `methods/_shared/mot_baselines/setup.sh` (fetches and checks the ReID weights; used only here).

## 2. Entry point

```bash
# inside the container `trackbench` on gpu-server; ReID on GPU1 under the lock gpu1b.lock; about 3 min for all 7200 frames
bash methods/G02/run.sh <out_dir> [N_FRAMES=7200]
```

`<out_dir>` must be new (the script refuses to overwrite `run.log`, `done` or `result.csv`). Optional environment variables: `PY` (python of the tool env), `VIDEO`, `DETS`, `REID_WEIGHTS` (default `/workspace/methods/mot_baselines/weights/osnet_x0_25_msmt17.pt`), `GPU_ID` (default 1), `GPU_LOCK` (default `/workspace/locks/gpu1b.lock`). Run it in the background with `docker exec -d trackbench bash -c '...'` when needed. `run.sh` waits for the lock without time limit, so check `nvidia-smi` and the lock holders first.

| | |
|---|---|
| Where | gpu-server, container `trackbench` (uid 1048, no root). `/workspace` = `<workdir>` on the host. GPU1 = RTX 3090 (24 GB). |
| Video | `/workspace/data/rec1_0000-0400.mp4`: 0:00-4:00 of the recording, H.264 (libx264, crf 14, GOP 30, yuv420p), constant 30 fps, 1024x1024, 7200 frames, sha256 `ba6e4f754c86ccb9417e33f8827e5dd4b202fc59205ee7b5d742539728bae5be`. Video frame k = `frame_id` 4052512 + k. Made by `data/prepare_inputs_v2.sh`. Here the pixels matter: ReID crops and GMC use them. |
| Detections | `/workspace/data/v4_detections_window.csv` (sha256 `7bb9be6050dcc73cdf9c9015f147e12cbb236a682c6d655973eb4e1ee9d8a321`; columns `frame_id, detection_id, score, cx, cy, w, h` + 8 key points). It holds the first 10 minutes (frame_id 4052512-4070511, 293,783 rows) of the detector output; this run uses **frame_id 4052512-4059711: 120,156 boxes, all 7200 frames have at least one box**, scores 0.3504-0.7918 (median 0.7186). |
| Tool env | `/workspace/envs/common3` (shared, used read-only), see section 4. |
| ReID weights | `osnet_x0_25_msmt17.pt`, see section 5 and `weights.sha256`. |
| Output | `<out_dir>/result.csv` (`frame_id,track_id,cx,cy,w,h`), `selfcheck.json` (coordinate self-check), `params.json` (the tracker configuration that boxmot reports, versions, argv, GPU), `run.log`, `done` (`exit=<rc>`). |

What `run.sh` does: (1) checks that the env exists and has boxmot 26.0.0 (if the env is missing it is built with `data/make_common_env.sh`; this branch was not exercised); (2) `methods/_shared/mot_baselines/setup.sh` checks the weights file against the sha256 in `weights.sha256` and downloads it first if it is missing (the download path was exercised, see section 5); (3) `flock $GPU_LOCK` and, with `CUDA_VISIBLE_DEVICES=$GPU_ID`, `python -I methods/_shared/mot_baselines/run.py --tracker botsort --video ... --dets ... --out <out_dir> --max-frames N --reid-weights <weights> --reid-device cuda:0`. `run.py` decodes the video sequentially with OpenCV, calls `tracker.update(dets_k, frame_k)` once per frame, writes the unified CSV and runs the self-check.

## 3. Configuration

Nothing was tuned. All tracker parameters are the boxmot 26.0.0 defaults (`boxmot/configs/trackers/botsort.yaml`, `boxmot/trackers/botsort/config.py` in the env; the values reported by the running tracker are in `params.json` of the archived run). The tracker is created with `create_tracker("botsort", reid=ReIDConfig(model=<weights path>, device="cuda:0"))`.

Differences from "boxmot called with its documented defaults" (also in `config.json`):

| Parameter | Value used | Default | Why |
|---|---|---|---|
| input score filter | none; all 120,156 boxes of the window are passed in | not a boxmot parameter | fairness / scene: the same boxes go to every tracker, the tracker's own thresholds decide |
| class column | 0 for every box | boxmot input is `[x1,y1,x2,y2,score,class]` | needed to run (single class); `per_class=False` |
| `reid.model` | explicit path to `osnet_x0_25_msmt17.pt` (sha256 `6f57607f...f59f99`) | profile name `osnet-x0-25-msmt17`, weights auto-downloaded into `<site-packages>/models/` | needed to run: same weights, but boxmot's own download would write into the shared env; the file name matches the profile, so boxmot applies the profile's settings (fp32, resize to 256x128, embedding size 512, batch up to 64) |
| `reid.device` | `cuda:0` (`CUDA_VISIBLE_DEVICES=1`, i.e. GPU1) | none given (profile `device: auto`) | budget: embeddings for up to 20 crops per frame on the GPU slot `gpu1b.lock` |
| `frame_rate` | not set | boxmot 26.0.0 BotSort has no such parameter | lifetimes are counted in frames (`max_lost_frames=40`), the 30 fps of this video |

Effective tracker parameters (all defaults):

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| `track_high_thresh` (first-pass matching) | 0.6296854875 | `track_low_thresh` (low-score second pass) | 0.1014392537 |
| `new_track_thresh` (minimum score to start a track) | 0.6246494192 | `match_thresh` | 0.7722224025 |
| `proximity_thresh` | 0.6084297895 | `appearance_thresh` | 0.6188818854 |
| `second_match_thresh` | 0.2879508151 | `unconfirmed_match_thresh` | 0.4114801064 |
| `unconfirmed_emb_scale` | 2.5445206392 | `alpha_fixed_emb` (embedding smoothing) | 0.9 |
| `max_lost_frames` | 40 | `removed_stracks_buffer` | 329 |
| `use_embeddings` (ReID) | True | `fuse_iou` | False |
| `use_cmc` / `cmc_method` (GMC) | True / sof (sparse optical flow) | `duplicate_distance_thresh` | 0.15 |
| `fuse_first_associate` / `fuse_unconfirmed_associate` | True / True | `motion_fusion` | off |
| `max_age` / `min_hits` / `max_obs` | 30 / 3 / 50 (BoT-SORT's own lifetime is `max_lost_frames`) | `det_thresh` | 0.3 (below the minimum score 0.3504, so it removes nothing here) |
| `asso_func` / `iou_threshold` | iou / 0.3 | Kalman filter | `xywh`, all noise scales 1.0, `variable_dt=False` |

The default values such as 0.6296854875 look like the result of a hyper-parameter search (the yaml also carries search ranges); they are not the 0.6 / 0.7 of the BoT-SORT paper. Whether and on what data boxmot's authors searched them was not checked.

Effect of the thresholds on this input (the detector's lowest score is 0.3504): 8979 boxes (7.47 %) have score below `track_high_thresh` and can only extend existing tracks in the second pass; 8500 boxes (7.07 %) are below `new_track_thresh` and can never start a track. (The older notes quote 7.6 %; that is the fraction below the rounded threshold 0.63.)

## 4. Environment

- No method-specific env: the shared tool env **`/workspace/envs/common3`** (CPython 3.11.15, uv 0.11.7 venv), used read-only. Exact package list: [`env.txt`](env.txt) (`uv pip freeze`, identical to `envs/common3.freeze.txt` written when the env was built).
- Relevant versions: boxmot 26.0.0 (PyPI release; no git commit, installed from the Tsinghua PyPI mirror), torch 2.6.0+cu124, torchvision 0.21.0+cu124 (CUDA 12.4 wheels from the Aliyun PyTorch mirror; driver 550), numpy 2.2.6, pandas 2.3.3, scipy 1.17.1, scikit-learn 1.9.1, lapcpp 1.2.1, filterpy 1.4.5, timm 1.0.31, opencv-python-headless 5.1.0.95 (cv2 5.1.0).
- Install commands: `data/make_common_env.sh` (it is the script that built the env; the same on the cluster as `/workspace/code/make_common_env_v3.sh`): `uv venv /workspace/envs/common3 --python 3.11`, then `uv pip install ... "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" -f https://mirrors.aliyun.com/pytorch-wheels/cu124/ -i https://pypi.tuna.tsinghua.edu.cn/simple`, then `uv pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --override no-gui-opencv.overrides.txt ... "numpy<2.3" pandas scipy opencv-python-headless ultralytics boxmot lap`. That script does **not** pin versions, so a rebuild later can give other versions; `run.sh` stops if boxmot is not 26.0.0, and `env.txt` is the reference list.
- Reproduced with the same list: not tried (the env existed).

## 5. Weights / models

| | |
|---|---|
| Model | OSNet x0.25 (architecture of Zhou et al., "Omni-Scale Feature Learning for Person Re-Identification", ICCV 2019; not in `docs/references.bib`), trained by others on MSMT17 (person re-identification images), as the file and profile names say; the training recipe of this particular file was not checked. boxmot's default ReID model for BoT-SORT. 512-dimensional embedding, input 256x128. **Not trained or fine-tuned here**; it has never seen mice. |
| File | `osnet_x0_25_msmt17.pt`, 3,057,863 bytes |
| sha256 | `6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99` (also in [`weights.sha256`](weights.sha256)) |
| Source | https://drive.google.com/uc?id=1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF, the URL hard-coded in boxmot (`boxmot.reid.core.catalog.TRAINED_URLS`, `boxmot/configs/reid/osnet-x0-25-msmt17.yaml`); downloaded with boxmot's own helper by `methods/_shared/mot_baselines/setup.sh` |
| Location used | `/workspace/methods/mot_baselines/weights/osnet_x0_25_msmt17.pt` (archived run and reproduction) |
| Re-download check | 2026-11-27: `setup.sh` with a new destination (`/workspace/runs/G02_paperprep_weightscheck/`) downloaded the file again from the Google Drive URL: same size, same sha256. |
| Licence | not stated in boxmot for this file; not determined |

Checked in the env: with this weights file boxmot loads all 565 required tensors, the embedding size is 512, and no download is attempted when the file exists ("Found existing ReID weights ... skipping download").

## 6. Compute and time

From the archived log/selfcheck of the run that produced `results/G02.csv` (2026-11-26, 17:35:58-17:39:11 UTC; it ran at the same time as G01's rerun and G03 on the same host, which finished within 30 s):

| | |
|---|---|
| Node / device | gpu-server, GPU1 = NVIDIA GeForce RTX 3090 (`CUDA_VISIBLE_DEVICES=1`), lock `/workspace/locks/gpu1b.lock` (acquired at once, no waiting). Tracking and GMC run on the CPU (AMD EPYC 7F52, 2 sockets x 16 cores, 64 logical CPUs; 16 threads set). |
| Load detections | 1.3 s |
| Video decode (7200 frames) | 10.1 s |
| Tracking incl. GMC, ReID and association (`update` x 7200) | 175.2 s |
| Loop total | 185.6 s (38.8 frames/s) |
| `run.sh` start to end (incl. imports and CSV writing) | 193 s |
| GPU memory | not recorded in the archived run. In the 900-frame reproduction, `nvidia-smi` (sampled every second) showed 276-398 MiB for the process (the card also held about 7.6 GB used by processes that this project did not start). Well below the 9 GB budget per slot. |

The 900-frame smoke test of the archived runs took 23.0 s (decode 1.4 s, tracking 21.6 s, 39.1 frames/s); the reproduction of this smoke with this directory's `run.sh` took 24.2 s (37.1 frames/s). CPU RAM: not recorded.

## 7. Changes and patches to the original method, and failures

- **No change to boxmot or to BoT-SORT.** The tracker is used through its public `create_tracker` / `update` API. ReID and GMC are left on (the earlier plan allowed switching ReID off if the weights could not be downloaded; they could, so this fallback, `--no-reid` in `run.py`, was not used).
- Camera-motion compensation stays at its default (on) although the camera is static; it did not raise any error.
- The ReID weights are fetched to an explicit path instead of boxmot's automatic location, so that nothing is written into the shared env (section 3).
- Environment patch: boxmot pins `opencv-python==4.11.0.86` (a GUI build that needs libGL, missing in the container). The shared env replaces it by `opencv-python-headless 5.1.0.95` through an override file (`data/make_common_env.sh`). OpenCV decodes the video and also runs the GMC optical flow, so a different OpenCV build could in principle change G02's tracks; the reproduction below used the same build.
- Telemetry / network: boxmot 26.0.0 contains no analytics or telemetry code (searched the installed package for telemetry, analytics, sentry, posthog and similar). `ultralytics`, `huggingface_hub`, `gdown` and `requests` are not imported when a tracker with ReID is built and `update` is called (checked with `sys.modules`). The only network access in this pipeline is the weights download by `setup.sh` (Google Drive, via boxmot's helper), and only if the file is missing. `run.sh` sets `YOLO_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1` defensively; the archived runs did not set them, which cannot change the result because nothing reads them.
- GPU slot: the first plan and the 900-frame smoke used `gpu1.lock`; the coordinator then moved the job to `gpu1b.lock`, which the full run used. Not a change of the method.
- Code versions: the full run used `/workspace/methods/mot_baselines_b/` (`run.py` sha256 `db7401ad...`, the same file as `methods/_shared/mot_baselines/run.py`; `run.sh` sha256 `9c30b9a8...`). The archived 900-frame smoke ran the first-version `run.py` fed through stdin. Differences between the versions (docstring, `ocsort` choice, an output-shape assertion) do not affect ByteTrack or BoT-SORT results; the 900-frame comparison in section 9 confirms it. `methods/_shared/mot_baselines/setup.sh` differs from the archived `setup.sh` only in that the destination is an argument and the sha256 is verified (the archived one printed it).
- No failure. Notes in older docs that no longer hold: `experiments/G02_botsort_v4det/notes.md` says "about 7.6 %" of the boxes are low-score for BoT-SORT; with the exact threshold 0.6297 it is 7.47 %.

## 8. Outputs

- No native file format: boxmot returns, per frame, an array `x1,y1,x2,y2,id,conf,cls,ind`, which `run.py` converts directly.
- `result.csv`: `frame_id,track_id,cx,cy,w,h`, 115,978 rows, 7200 frames (4052512-4059711), 3 decimals. `frame_id = 4052512 + k`; coordinates are in the original 1024x1024 pixel frame (the video is not rescaled); `track_id` is boxmot's anonymous integer id, at most once per frame (asserted); a frame without a track for an animal simply has no row; no NaN; no `mouse_id` column.
- **Box rule:** the method gives boxes, so the box returned by the tracker is used (not the raw detection). BoT-SORT returns the Kalman-filter state box (state `xywh`): its center is within a median of 0.26 px of the detection it was matched to. Rows are written only for activated tracks in the current frame (`boxmot/trackers/botsort/tracker.py`, `visible` list); a lost track is not extrapolated into a row.
- Coordinate self-check (not a score; nearest detection with score >= 0.35 in the same frame; all rows had a detection in their frame): pair distance median 0.26 px, p90 1.01, p99 3.37, 99.99 % below 10 px; boxes per frame median 16 (5th-95th percentile 14-18, min 12, max 18; detections >= 0.35: median 17); no empty frame; 157 distinct `track_id` values; box size median 45.3 x 37.2 px. Passed.

## 9. Provenance

- **Archived run that produced `results/G02.csv`:** `<workdir>/runs/G02_botsort/` (container `/workspace/runs/G02_botsort/`), code `/workspace/methods/mot_baselines_b/run.py` + `run.sh`, ReID weights `/workspace/methods/mot_baselines/weights/osnet_x0_25_msmt17.pt`, run on 2026-11-26.
- **sha256 of its `result.csv`:** `26f051236c5765e23378228d5e1bef56ddb4985ccb8f80d1bd012a55255f2f6a` (md5 `c86496709a23f82dcd46fc1ea747720c`). The copy on the local machine, `results/G02.csv (results package)`, has the same sha256.
- **Reproduction with this directory (2026-11-27), 900 frames only** (the full run was not repeated; it needs the GPU for about 3 minutes): `bash methods/G02/run.sh /workspace/runs/G02_paperprep_smoke 900` on gpu-server under `flock /workspace/locks/gpu1b.lock` after the card showed no job of ours (the lock was held by another job of this project for about two minutes; waited, then ran). Its `result.csv` has sha256 `12121f9614698201bc82abd838aa227244e2f7f366dfd9ca50c9ae905128d4bd` and is **byte-identical** to the archived 900-frame smoke `runs/G02_botsort_smoke/result.csv` and to the first 900 frames (header plus rows with `frame_id` < 4053412) of the archived full `result.csv`. The GPU ReID path is therefore reproducible for these 900 frames; frames 901-7200 were not re-run.
- **Archived notes:** `experiments/G02_botsort_v4det/` (`notes.md`, `G02_botsort_params.json`, `G02_botsort_selfcheck.json`, `G02_botsort_run.log`); experiment card `exp/configs/G02.json`.
