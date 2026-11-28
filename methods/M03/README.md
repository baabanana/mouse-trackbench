# M03 — SLEAP (sleap-nn 0.3.5) trained on our 8-point pose data, own detection + SLEAP tracker

## 1 What

- **Method:** SLEAP, multi-animal pose estimation and tracking. Paper: SLEAP, Nature Methods 2022 (Pereira et al.),
  doi:10.1038/s41592-022-01426-1 (reference as listed in `docs/0002-candidates-research.md`). We used SLEAP's current
  PyTorch backend **sleap-nn 0.3.5**, which has no paper of its own.
- **Experiment ID:** M03 (`exp/configs/M03.json`, "sleap_trained"; control B03; companion X03 = the same tracker on the
  v4 detections).
- **This run:** SLEAP's own top-down models (centroid + centered_instance) trained here on our 8-point pose dataset
  with a 60-minute training cap, then inference on the 4-minute video and SLEAP's classic tracker with the settings
  from the sleap-nn docs' "Crowded Scenes" example (`--max_tracks 19`).

## 2 Entry point

```bash
# inside the container `trackbench` on gpu-server (layout: data/README.md); normally detached with docker exec -d
bash methods/M03/run.sh <work_dir> [n_frames=7200]
# reuse trained models, only inference + tracking (what the paper-prep check below ran):
STAGES=track MODELS_DIR=/workspace/runs/M03_sleap/models_v2 bash methods/M03/run.sh <work_dir> 900
```

`run.sh` runs these stages (variable `STAGES`, default `data config train track`; a missing environment is
created first by `../_shared/sleap/setup.sh`):

| stage | what | where | output |
|---|---|---|---|
| data | YOLO-pose train/val → `.slp` (`_shared/sleap/convert_dataset.py`) | CPU | `<work>/data/{train,val}.slp`, `images_1024/`, `convert_dataset.json` |
| config | `sleap-nn config <work>/data/train.slp --auto -o <work>/configs_auto/config.yaml` | CPU | `config_centroid.yaml`, `config_centered_instance.yaml` |
| train | centroid, then centered_instance, 60 min in total (`_shared/sleap/train.sh` + `train_capped.py`) | GPU0, `flock /workspace/locks/gpu0.lock` | `<work>/<MODELS>/{centroid,centered_instance}/best.ckpt`, logs |
| track | `sleap-nn predict` + classic tracker (`_shared/sleap/tracking_flags.sh`), then `_shared/sleap/convert.py` | GPU0 under the same lock; conversion on CPU after releasing it | `<work>/full/` (7200 frames) or `<work>/smoke<N>/`: `tracked.slp`, `result.csv`, `convert.json`, `run.log`, `done` |

- **Inputs:** the pose dataset `<pose8-v4-full>/yolo_pose8_v4/` (read only;
  `DATASET`), the video `/workspace/data/rec1_0000-0400.mp4` (`VIDEO`; frame k = frame_id 4052512 + k), and
  `/workspace/data/v4_detections_window.csv` (`DETS`, used **only** for the coordinate self-check in `convert.py`).
- **Shared files used by M03:** `methods/_shared/sleap/setup.sh`, `convert_dataset.py`, `train.sh`, `train_capped.py`,
  `tracking_flags.sh`, `convert.py` (not `make_x03_input.py`, which is X03 only).
- Every stage refuses to overwrite existing output. Other variables: `MODELS` (models dir name, default `models`),
  `MODELS_DIR`, `GPU_ID` (0), `GPU_LOCK`, `THREADS` (track stage, default 16), `SLEAP_ENV`, `SLEAP_GL`.
- **How the archived result was made** (the same commands, issued then as separate steps): `convert_dataset.py --out
  /workspace/runs/M03_sleap/data`; `sleap-nn config … --auto` into `configs_auto/`; `MODELS=models_v2 train.sh
  /workspace/runs/M03_sleap` (log `train_v2.log`; `models/` held the failed first attempt, section 7);
  `run_m03.sh smoke900 models_v2 900` and then `run_m03.sh full models_v2 7200`. `run_m03.sh` is now the `track` stage
  of `run.sh`, with the same commands and parameters.
- **Paper-prep reproduction check (2026-11-27, gpu-server, new directory `/workspace/runs/M03_paperprep_smoke/`, code copied
  there):** `STAGES="data config"` re-made `data/` and `configs_auto/` from the dataset: `convert_dataset.json` equals
  the archived one except for the output paths, and both auto configs equal the archived ones except for
  `train_labels_path`. Then `STAGES=track MODELS_DIR=/workspace/runs/M03_sleap/models_v2 THREADS=12` on 900 frames
  under `gpu0.lock` (GPU0 idle of our jobs before the start): `smoke900/result.csv` sha256
  `6c6006096562307d1ff705fa8ab384e837699241119cac0c14508ae2127c46f1`, **byte-identical** to the archived
  `/workspace/runs/M03_sleap/smoke900/result.csv` (10,613 instances, 16 tracks); inference + tracking 174 s
  (inference 18.0 s, tracking 147.9 s) vs 208 s archived. The training stage was not re-run (46.5 min, beyond the
  10-minute check budget).

## 3 Configuration

"Default" means: for training, the output of sleap-nn's own config generator `sleap-nn config train.slp --auto`
(non-interactive mode of the generator documented on the sleap-nn "Config Generator" page); for inference and tracking, the defaults of
`sleap-nn predict`. Everything not listed is the default. Machine-readable copy: `config.json`.

| parameter | value used | method default | why changed |
|---|---|---|---|
| train / val split | dataset's train (1237 images) / val (142 images); test unused | random 10 % of train as val (`validation_fraction 0.1`) | data: the split the dataset ships with (it is also the v4 detector's training data) |
| image size | 391 train images that are not 1024×1024 (197 × 2048², 54 × 2000², 140 × 640²) resized to 1024×1024, keypoints scaled by the same factor (new PNGs under `data/images_1024/`; val is all 1024²) | images at their own size; sleap-nn pads to the largest | data: the v4 detector was trained the same way (ultralytics `imgsz=1024`); avoids padding every frame to 2048²; the video is 1024² |
| instances without keypoints | dropped: train 204, val 63 (box-only labels) | sleap-io's Ultralytics reader keeps them with all points missing | needed to run: a SLEAP pose instance needs at least one point |
| skeleton | node names from `data.yaml` (nose, left_ear, right_ear, neck, back, tail_base, head, lumbar); edges nose–head, head–left_ear, head–right_ear, head–neck, neck–back, back–lumbar, lumbar–tail_base; symmetry left_ear/right_ear (from `flip_idx`); the reader's per-line tracks (`track_0`, `track_1`, … by line order) removed | `point_0…point_7`, no symmetry, line-order tracks | data: the line-order tracks are not identities and would make the generator assume identity labels |
| `data_config.val_labels_path` | `<work>/data/val.slp` | null | data (see split) |
| `data_config.preprocessing.ensure_grayscale` | true | false | needed to run: the generator chose `in_channels=1`, but some JPEG/PNG files decode as 3 channels; the first attempt crashed (section 7) |
| `data_config.data_pipeline_fw` | `torch_dataset_cache_img_memory` | `torch_dataset` | budget (speed only) |
| `train_data_loader.num_workers`, `val_data_loader.num_workers` | 6 | 0 | budget (speed only; sleap-nn allows workers only with caching) |
| `trainer_config.visualize_preds_during_training` | false | true | budget (no effect on the model) |
| Lightning `Trainer(max_time=…)` | centroid 30 min; centered_instance 42.6 min (= 60 min − centroid wall 804 s − 4 min margin) | none (max_epochs 200 + early stopping) | budget: 60 min of training in total (card `train_limit_min 60`); injected by `train_capped.py`; **neither stage reached it** |
| `predict --tracking` | on | off | the task is tracking |
| `--candidates_method` | `local_queues` | `fixed_window` | docs "Crowded Scenes" example |
| `--tracking_window_size` | 10 | 5 | docs "Crowded Scenes" example |
| `--max_tracks` | 19 | none (the docs example uses 10) | scene parameter: 19 mice |
| `--device` | `cuda` | `auto` | explicit (one visible GPU) |
| box rule in `convert.py` | visible-keypoint extent, each side ≥ 20 px | — | common output rule for pose-only methods (`docs/agent-brief.md` §4) |

**Why top-down (centroid + centered_instance).** `sleap-nn config --auto` analyses the labels and picks the pipeline.
On our `train.slp` its analysis is: 1024×1024 grayscale, at most 22 instances per frame (mean 4.0), mean box 46.2 px,
largest 157.7 px, animals ~4.5 % of the frame, overlap in 4.0 % of frames; recommendation `centroid` (+ second model
`centered_instance`), alternative `bottomup`, stated reason verbatim: *"Animals are small relative to frame (~4% area) -
top-down approach recommended"* (re-run of the generator's `recommend()` in the paper-prep check; the archived
`configs_auto/*.yaml` were written by the `--auto` command, 2026-11-26 17:49:53 UTC). We kept its choice.

**Auto-config values kept unchanged** (from the configs as trained, `models_v2/*/training_config.yaml`):
centroid: UNet (in_channels 1, kernel 3, filters 32, filters_rate 1.5, max_stride 32, output_stride 2), input scale 0.5
of max 1024×1024, confidence-map sigma 5.0; centered_instance: UNet (same, max_stride 16), crop 224 px (min 100),
scale 1.0, sigma 2.5, all 8 nodes. Both: batch 4, Adam lr 1e-4, ReduceLROnPlateau (patience 5, factor 0.5, cooldown 3,
threshold 1e-6 abs, min_lr 1e-8), early stopping on `val/loss` (patience 5, min_delta 1e-6), max_epochs 200,
min_train_steps_per_epoch 200, augmentation rotation ±15° and scale 0.9–1.1 (p = 1), random initialisation (no
pretrained weights), seed 42, `use_wandb false`. Inference: `sleap-nn predict` defaults as logged — batch_size 4,
peak_threshold 0.2, max_instances none, integral refinement. Tracker: everything else default (classic tracker,
features keypoints, scoring OKS with oks_stddev 0.025, reduction mean, Hungarian matching, no optical flow, no Kalman
filter, no `--link_tracklets`, no culling).

No hyperparameter or tracker tuning was done.

## 4 Environment

Two environments in the container (`../_shared/sleap/setup.sh` creates both; each stage is skipped if it exists):

- `/workspace/envs/sleap` — uv venv, Python 3.11.15 (uv 0.11.7): **sleap-nn 0.3.5** (PyPI release, installed from the
  Tsinghua mirror; git commit not recorded), sleap-io 0.9.6 (newest allowed by sleap-nn's pin `>=0.9.3,<0.10`),
  torch 2.6.0+cu124 / torchvision 0.21.0+cu124 (aliyun mirror; driver 550 supports CUDA ≤ 12.4), lightning 2.6.6,
  skia-python 138.0, opencv-python-headless 5.1.0.95, numpy 2.4.6. sleap-nn depends on the GUI build `opencv-python`
  (needs libGL); it is excluded with uv's `--override /workspace/envs/no-gui-opencv.overrides.txt` (two lines:
  `opencv-python ; sys_platform == "never"`, `opencv-contrib-python ; sys_platform == "never"`) and
  `opencv-python-headless` is installed instead. Full list: `env.txt` (`uv pip freeze`, read from the cluster; equal
  to `/workspace/envs/sleap.freeze.txt` written at setup).
- `/workspace/envs/sleap-gl` — a **separate conda-forge prefix** (micromamba 2.10.0, own package cache
  `/workspace/envs/sleap-gl-mamba-root`) with `libegl`/`libgl`/`libglvnd`/`libglx` 1.7.0, `libexpat` 2.11.0 and their
  X11 dependencies. skia-python (used by sleap-nn for cropping/augmentation) links libEGL.so.1, libGL.so.1 and
  libexpat.so.1, which the container lacks (no root, no apt). Only those libraries are exposed through symlinks in
  `/workspace/envs/sleap-gl/egl-only/`, which every stage uses as `LD_LIBRARY_PATH`. Full list: `env-sleap-gl.txt`
  (`micromamba env export --explicit`).

Install commands (from `setup.sh`):

```bash
uv venv /workspace/envs/sleap --python 3.11
uv pip install --python /workspace/envs/sleap/bin/python -i https://pypi.tuna.tsinghua.edu.cn/simple \
  -f https://mirrors.aliyun.com/pytorch-wheels/cu124/ "torch==2.6.0+cu124" "torchvision==0.21.0+cu124"
uv pip install --python /workspace/envs/sleap/bin/python -i https://pypi.tuna.tsinghua.edu.cn/simple \
  -f https://mirrors.aliyun.com/pytorch-wheels/cu124/ --override /workspace/envs/no-gui-opencv.overrides.txt \
  "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" "sleap-nn==0.3.5" "sleap-io[pyav]==0.9.6" opencv-python-headless
MAMBA_ROOT_PREFIX=/workspace/envs/sleap-gl-mamba-root /workspace/envs/bin/micromamba create -y \
  -p /workspace/envs/sleap-gl -c conda-forge --override-channels libegl libgl libexpat
# + symlinks libEGL.so.1 libGL.so.1 libGLdispatch.so.0 libGLX.so.0 libexpat.so.1 libX11.so.6 libxcb.so.1
#   libXau.so.6 libXdmcp.so.6 into /workspace/envs/sleap-gl/egl-only/
```

License: sleap-nn's package metadata says BSD-3-Clause, but the `LICENSE` file shipped in the 0.3.5 wheel (and the
GitHub repository) is GPL-3.0; sleap-io 0.9.6 is BSD-3-Clause. No sleap-nn code is copied into this repository.

Telemetry: none found in sleap-nn 0.3.5 / sleap-io 0.9.6 (no analytics code; network use only through Weights & Biases
when `trainer_config.use_wandb` is true — false here — and ZMQ progress sockets when ports are configured — null
here). `HF_HUB_DISABLE_TELEMETRY=1 YOLO_OFFLINE=1` are set by `run.sh` as at the archived launch; neither library is
used by sleap-nn.

## 5 Weights / models

**Trained here**; no pretrained weights (random initialisation). Data: our 8-point dataset (single class mouse), train
split → 1190 labelled frames with at least one instance (47 of 1237 images have no mouse), 4965 instances; val split
→ 119 frames (23 of 142 empty), 406 instances. Training on gpu-server GPU0, 2026-11-26 17:57:52–18:44:24 UTC
(`/workspace/runs/M03_sleap/train_v2.log`, `models_v2/`):

| stage | epochs (steps/epoch) | stage wall | training loop | stop | best epoch (val loss) | validation metrics (sleap-nn post-training evaluation on the val split, `best.ckpt`) |
|---|---|---|---|---|---|---|
| centroid | 20 (298) | 804 s | 739.9 s | early stopping after epoch 19 (5 epochs without val-loss improvement); cap 30 min not reached (Lightning Timer: 707.7 s train) | 14 (4.07e-4) | precision 0.9021, recall 0.8399, F1 0.8699 (TP 341, FP 37, FN 65); centroid distance mean 6.18 px, p50 5.24, p90 11.29, p95 13.95, p99 24.32 px |
| centered_instance | 37 (1242) | 1988 s | 1930.1 s | early stopping after epoch 36; cap 42.6 min not reached (Timer: 1903.6 s train) | 31 (2.37e-4) | 405 of 406 GT instances matched; keypoint distance mean 2.45 px, p50 1.34, p95 7.67, p99 23.35 px; PCK@5px 0.8806, PCK@10px 0.9315, mPCK 0.8123; mOKS 0.5454, OKS mAP (VOC) 0.1419, mAR 0.2919; visibility precision 0.9914, recall 0.9877 |

Total training 2792 s = 46.5 min (≤ 60). Epoch counts and the stop reason are from the Lightning state in
`last.ckpt` (EarlyStopping `stopped_epoch` 19 / 36, `wait_count` 5; global_step 5960 = 20 × 298 and 45954 = 37 × 1242)
and agree with `training_log.csv`. The learning rate stayed at 1e-4 throughout.

Models used for inference (`sleap-nn predict -m <dir>` loads `best.ckpt` and `training_config.yaml` from each dir):

| file | size (bytes) | sha256 |
|---|---|---|
| `models_v2/centroid/best.ckpt` | 36,160,924 | `6e43331928b94dea2ed1336058026985941fbc15ec53cec22b41e1f1b3bc593d` |
| `models_v2/centered_instance/best.ckpt` | 15,595,548 | `b74a3b7f4e96cbe6a732d3666e4195d7d4435fe5398e0f9b1dbd74e67ec8fe8b` |
| `models_v2/centroid/training_config.yaml` | | `750791bf6db1a3fc3ff1a9dac1e7c5d5efbaffe8107e0ebcca9b022ac0baf499` |
| `models_v2/centered_instance/training_config.yaml` | | `391dfa31af8587a9b441abcc512288c47c287cf2f1b1c4ac2ba6600b742883b7` |

Training data as converted: `data/train.slp` sha256 `269acd05…84d2cd`, `data/val.slp` `3c85eee1…1ea7`
(frames referenced, not embedded: they point to the dataset and to `data/images_1024/train/`, 391 PNGs, 209 MB).

## 6 Compute and time

gpu-server, container `trackbench`, GPU0 = RTX 3090 (24576 MiB), lock `/workspace/locks/gpu0.lock`. GPU0 was shared with
other jobs: at the start of training `nvidia-smi` showed 6446 MiB used and 91 % utilisation on GPU0 by others; same
6446 MiB at the start of inference.

| stage | wall time | from |
|---|---|---|
| dataset conversion | not recorded (archived); 79 s in the paper-prep re-run | `convert_dataset.json` 17:44 UTC; `M03_paperprep_smoke/wrapper_dataconfig.log` |
| config generation | not recorded (archived); about 12 s in the paper-prep re-run | `configs_auto/` 17:49:53 UTC |
| training centroid / centered_instance | 804 s / 1988 s (total 2792 s) | `train_v2.log`, `models_v2/train_times.txt` |
| smoke, 900 frames: inference + tracking | 208 s (inference 44.0 s, tracking 152.9 s), conversion 2 s | `smoke900/run.log` |
| **full, 7200 frames: inference + tracking** | **1714 s** (inference 355.8 s = 20.2 fps; then tracking 1341.6 s on the CPU in the same process — GPU utilisation 0 % during tracking in the paper-prep check), conversion 11 s, total 1725 s; 2026-11-26 18:50:42–19:19:27 UTC | `full/run.log` |

GPU memory: not recorded in the archived logs (`experiments/M03_sleap_trained/outcome.json` gives about 2 GB for the
training). In the paper-prep inference check GPU0's total use rose from 3643 MiB to 7280 MiB while our process ran
and fell back to 3643 MiB after it, i.e. about 3.6 GB (3637 MiB) for inference + tracking
(`M03_paperprep_smoke/gpu0.log`). CPU threads: training `OMP_NUM_THREADS=2` + 6 data-loader workers; track stage 16
(script default; the archived launch set no `THREADS`, not echoed in that run.log).

## 7 Changes and patches to the original method, and failures

- **No change to sleap-nn's code.** `train_capped.py` (ours) replaces `lightning.Trainer.__init__` at run time so that
  the trainer sleap-nn builds gets Lightning's own `max_time`. Reason: sleap-nn 0.3.5 has no time-limit option, and
  stopping it with Ctrl-C/SIGINT is unsafe because its trainer then deletes the whole run folder
  (`sleap_nn/training/model_trainer.py`, "Training canceled - cleaning up run folder"). With `max_time`, Lightning
  stops gracefully, `best.ckpt` stays and sleap-nn runs its normal evaluation. Effect in this run: none — both stages
  ended by early stopping before their caps (section 5).
- **Dataset conversion choices** (resize to 1024, dropped box-only instances, node names / symmetry, no tracks) —
  section 3.
- **First training attempt failed** (2026-11-26 17:55:32–17:56:46 UTC, kept as `/workspace/runs/M03_sleap/models/`,
  `train.log`, `train.done` = `exit=1`). Both stages crashed in the first steps of epoch 0 in the DataLoader collate:
  `stack expects each tensor to be equal size, but got [1, 1, 512, 512] at entry 0 and [1, 3, 512, 512] at entry 3`
  (centroid; `[1, 1, 224, 224]` vs `[1, 3, 224, 224]` for centered_instance). The only setting that differs from the
  second attempt is `ensure_grayscale` false → true (diff of the two `training_config.yaml` files; otherwise only
  `ckpt_dir` and the order of the symmetric ear pair). That first `train.sh` also started the second stage although
  the first had failed; the guard that stops after a failed centroid stage was added before the second attempt (file
  time 17:57 UTC). The second attempt used `MODELS=models_v2` because `train.sh` refuses an existing models dir.
- **Hand-over:** the method subagent handed back early (partial, `experiments/LOG.md` 2026-11-26 18:35Z) while
  centered_instance was training; the coordinator ran the inference (section 9).
- **Repository changes for the paper (2026-11-27):** code moved from `methods/sleap/` to `methods/_shared/sleap/`.
  `convert_dataset.py`, `train_capped.py`, `convert.py`, `tracking_flags.sh` are byte-identical to the code as run
  (`/workspace/methods/sleap/`; provenance strings inside still name `methods/sleap/`). `train.sh`: only the paths
  changed (script dir instead of `/workspace/methods/sleap`, env paths overridable, header comment). `setup.sh`:
  header comment only. `run_m03.sh` became the `track` stage of `methods/M03/run.sh` (same commands and parameters;
  `--dets` now passed explicitly with the same default; the thread count is logged). The old Chinese README and
  `run_m03.sh` / `run_x03.sh` were removed from the working tree (git history keeps them).

## 8 Outputs

- **Native:** `full/tracked.slp` (sleap-io HDF5): `PredictedInstance`s with 8 keypoints, point scores, instance score
  and track `track_<n>`; 7200 frames, 92,855 instances, 17 tracks (`track_0`–`track_16`; the cap of 19 was not
  reached).
- **Conversion** (`_shared/sleap/convert.py`) to `result.csv` `frame_id,track_id,cx,cy,w,h`: `frame_id` = 4052512 +
  frame index k (SLEAP returns coordinates in original 1024×1024 video pixels; no rescaling); `track_id` = n of
  `track_<n>`. Rows dropped and counted: instances without a track, with no visible keypoint, or a second instance of
  the same track in one frame (higher instance score kept) — none occurred in this run.
- **Box rule:** the method gives pose points only, so the box is the extent of the instance's **visible keypoints**
  (non-NaN), centred on that extent, each side at least 20 px (`docs/agent-brief.md` §4, second rule). 59.2 % of rows
  have w or h raised to 20 px.
- `result.csv`: 92,855 rows, frames 4052512–4059711, 8–17 rows per frame (median 13), 17 track IDs. Coordinate
  self-check against v4 detections with score ≥ 0.35 (nearest centre in the same frame): median 2.65 px, pass
  (`full/convert.json`).

## 9 Provenance

- **Archived run that produced `results/M03.csv`:** `/workspace/runs/M03_sleap/full/` on gpu-server (host path
  `<workdir>/runs/M03_sleap/full/`): `result.csv` sha256
  `3a9a1ce7102f27b0ef8a7fc63096fd647ffcbe5c8cac0ddcdde5467a0b49ac03` (equal to `results/M03.csv` on the local machine),
  `run.log`, `convert.json`, `tracked.slp`, `done` (`exit=0`).
- Same directory: `data/` (converted dataset), `configs_auto/` (generator output), `models_v2/` (models, training
  logs, `train_times.txt`), `train_v2.log`, `models/` + `train.log` (failed first attempt), `smoke900/` (900-frame
  smoke, `result.csv` sha256 `6c6006096562307d1ff705fa8ab384e837699241119cac0c14508ae2127c46f1`), `rec.py` (helper
  that printed the generator's statistics). Code as run: `/workspace/methods/sleap/`.
- Data conversion, config generation and training were run by the method subagent. **Inference + tracking were
  launched by the coordinator with `run_m03.sh` after the subagent's early hand-back** (smoke900, then full; the
  same command line is in `bin/collect_sleap.sh`; `HF_HUB_DISABLE_TELEMETRY=1 YOLO_OFFLINE=1` set).
- Notes: `experiments/M03_sleap_trained/notes.md`, `outcome.json`; `experiments/LOG.md` (2026-11-26 18:35Z, 19:20Z,
  19:25Z). Correction to `notes.md`: it says centered_instance was stopped by the 42.6-minute cap; the checkpoint
  state and the timings show it stopped by early stopping after 31.7 minutes (section 5).
- Paper-prep check: `/workspace/runs/M03_paperprep_smoke/` (section 2).
