# M04 — DeepLabCut 3.0.2 multi-animal (maDLC), trained on our 8-point dataset

## 1 What

- **Method**: DeepLabCut multi-animal pose estimation and tracking (maDLC), release 3.0.2, PyTorch engine.
  Paper: *maDLC, Nature Methods 2022*, doi:10.1038/s41592-022-01443-0 (key as in `docs/0002-candidates-research.md`).
  Code: https://github.com/DeepLabCut/DeepLabCut, license LGPL-3.0-or-later (`deeplabcut-3.0.2.dist-info/METADATA`).
- **Experiment ID**: M04 (card `exp/configs/M04.json`, `planned_at` 2026-11-26T17:55Z; the cluster logs, written with `date -u` in
  the container, put project creation at 17:43 and the first training start at 17:45:53 UTC, i.e. before that time stamp).
- **This run**: a DLC multi-animal project built from our 8-keypoint YOLO-pose dataset (the training data of the v4 detector),
  the default network of such a project trained for 80 epochs under a 60-minute cap, then `deeplabcut.analyze_videos` with
  the default `auto_track=True` (ellipse tracklets + `stitch_tracklets`) and `n_tracks=19` on the 4-minute video. Identities are
  DLC's anonymous track numbers. M04b (`methods/M04b/`) reuses this model and these tracklets and adds DLC's transformer re-ID.

## 2 Entry point

```bash
# inside container trackbench on gpu-server
bash methods/M04/run.sh <out_dir (must not exist)> [--video MP4] [--data DIR] [--project-config CONFIG_YAML]
```

| stage | command issued by `run.sh` | archived equivalent (`/workspace/runs/M04_dlc/`) |
|---|---|---|
| 1 env (only if `$DLC_ENV` is missing) | `_shared/dlc/setup.sh $DLC_ENV methods/M04/env.txt` | `dlc_v3/setup.sh` → `/workspace/envs/dlc-v2` |
| 2 project | `make_project.py --data $DATA --workdir <out>/project --video $VIDEO` | `dlc/make_project.py` + manual `TrainingFraction` edit (see 7) |
| (timing probe) | not run | `dlc/train.sh CFG 1 2 12` on shuffle 1 (separate shuffle, no effect on shuffle 2) |
| 3 train | `train.sh CFG 2 80 56` | same, `dlc/train.sh`, env `dlc` |
| 4 evaluate | `evaluate.sh CFG 2` | same, `dlc_v2/evaluate.sh`, env `dlc` |
| 5 analyze | `analyze.sh CFG $VIDEO <out>/analyze 2` | `dlc_v3/run.sh /workspace/data/rec1_0000-0400.mp4 full_b` |
| 6 convert | `convert.py --h5 <out>/analyze/*_el.h5 --config CFG --out <out>/result.csv` | same, on `full_b/*_el.h5` |

- **Where**: container `trackbench` on gpu-server (`/workspace` = host `<workdir>`), GPU 1 through
  `flock /workspace/locks/gpu1.lock` (variables `GPU`, `GPU_LOCK`; `DLC_ENV` default `/workspace/envs/dlc-v2`; `DLC_CACHE`, the parent of
  `hf_home/` and `torch_home/`, defaults to `<out_dir>`; the archived run used `/workspace/runs/M04_dlc`).
- **Inputs**: video `/workspace/data/rec1_0000-0400.mp4` (7200 frames, 1024×1024, 30 fps; frame k → `frame_id` 4052512 + k);
  dataset `<pose8-v4-full>/yolo_pose8_v4` (read only); network access for the env
  (Tsinghua PyPI, aliyun torch mirror) and for the ImageNet weights at training (`HF_ENDPOINT=https://hf-mirror.com`).
- **Outputs**: `<out>/project/M04pose8-tb-<date>/` (DLC project and model), `<out>/analyze/` (DLC native files),
  `<out>/result.csv` + `result_selfcheck.json`, and one log per stage (`make_project.log`, `train_main.log`, `evaluate.log`,
  `analyze.log`, `convert.log`).
- **Inference only**: `--project-config` skips stages 2–4 and analyses with an existing, already evaluated project, read only
  (the script refuses a project whose PAF graph has not been pruned by `evaluate_network`, see 3). Example (the reproduction check in 9):
  `bash methods/M04/run.sh /workspace/runs/M04_paperprep_smoke/smoke900 --video /workspace/runs/M04_dlc/smoke/rec1_0000-0030.mp4 --project-config /workspace/runs/M04_dlc/project/M04pose8-tb-2026-11-26/config.yaml`.
- **Shared files used** (`methods/_shared/dlc/`): `setup.sh`, `make_project.py`, `train.sh`, `evaluate.sh`, `analyze.sh`, `convert.py`
  (`run_reid.sh` is M04b only).

## 3 Configuration

Everything not listed is the DLC 3.0.2 default. Machine-readable copy: `config.json`.

| parameter | value used | DLC default | why changed |
|---|---|---|---|
| `individuals` | `individual1` … `individual22` | user-defined | needed to run: at least the largest number of mice in one labelled image (22); the dataset has no identities, mice are assigned to individuals in label-file order |
| `multianimalbodyparts` | nose, left_ear, right_ear, neck, back, tail_base, head, lumbar (no `uniquebodyparts`) | user-defined | scene: our 8 keypoints |
| train / test split | dataset split: train 1237 images (5169 mice), val 142 images (469 mice) as DLC "test"; dataset test split (138) unused | random, `TrainingFraction` 0.95 | fairness: same images as the v4 detector |
| `TrainingFraction` (config.yaml) | `[0.9]` | `[0.95]` | needed to run: with custom `trainIndices`/`testIndices` DLC names the shuffle by round(1237/1379, 2) = 0.9 but leaves config.yaml at `[0.95]`, so `train_network(trainingsetindex=0)` fails ("Couldn't find any shuffles with trainingsetindex=0") |
| `skeleton` | nose–head, left_ear–head, right_ear–head, head–neck, neck–back, back–lumbar, lumbar–tail_base | empty | plotting only; the PAF graph is the default fully connected graph |
| `epochs` | 80 | 200 | budget: 60-minute training cap (2-epoch probe: 116 s) |
| LR milestones | [36, 48] | [90, 120] | budget: scaled with the epochs (same fractions 0.45 and 0.6); `lr_list` [[1e-4], [1e-5]] unchanged |
| `save_epochs` | 5 | 25 | budget: a stop by the cap loses ≤ 5 epochs |
| `max_snapshots_to_keep` | 1000 | 5 | bookkeeping, no effect on the model (applied to the run; the saved `pytorch_config.yaml` still shows `max_snapshots: 5`, all 15 periodic snapshots were kept) |
| `dataloader_workers` / `dataloader_pin_memory` | 8 / true | 0 / false | speed only |
| wall-clock cap | `timeout 56m` around `train_network` | none | budget: 60 min minus the probe and the failed first start; not reached |
| `n_tracks` (`analyze_videos`) | 19 | number of individuals in config (22) | scene parameter: 19 mice |

Passed explicitly but equal to the default: `batch_size=8`, `net_type=None` (→ project `default_net_type`), `auto_track=True`,
`save_as_csv=False`, snapshot = config `snapshotindex: -1` (best snapshot by test mAP).

Defaults in effect (from the archived `pytorch_config.yaml`, `inference_cfg.yaml` and DLC source):

- **Network**: `create_new_project(multianimal=True)` with the PyTorch engine writes `default_net_type: resnet_50`; for a multi-animal
  project this is a **bottom-up** model: timm `resnet50_gn` backbone (ResNet-50 with GroupNorm, output stride 16), **ImageNet
  initialisation** (`timm/resnet50_gn.a1h_in1k`), DLCRNet head with keypoint heatmaps, location refinement and **part affinity fields
  (PAFs)**; animals are assembled from keypoints with the PAFs. PAF graph at training: fully connected, 28 edges. Training: AdamW lr 5e-4,
  `LRListScheduler`, batch 8, seed 42, augmentation `aug_default` (affine p 0.5 with rotation ±30° and scale 0.5–1.25, 448×448
  keypoint-aware hybrid crop, motion blur, Gaussian noise), evaluation on the val images every 10 epochs, best snapshot by test mAP.
  SuperAnimal-TopViewMouse was not used: it is a top-down 27-keypoint model; using it would mean a different pipeline (detector +
  keypoint mapping), not the default for a project trained on our labels.
- **PAF graph pruning at evaluation**: for DLCRNet heads `evaluate_network` first runs DLC's `benchmark_paf_graphs` and writes the best
  graph into the shuffle's `train/pytorch_config.yaml` (`edges_to_keep`) and `test/pose_cfg.yaml` (`paf_best`). In the archived run this
  happened at 18:53:36 UTC (file mtimes) and kept 25 of 28 edges (dropped: nose–tail_base, nose–head, left_ear–head). All inference
  that produced M04 / M04b ran after it and used the 25-edge graph, which is why `run.sh` evaluates before analysing.
- **Assembly and tracking** (`test/inference_cfg.yaml`, generated, not edited): `pafthreshold` 0.1, `minimalnumberofconnections` 4,
  `pcutoff` 0.1, `topktoretain` 22, `boundingboxslack` 0, `iou_threshold` 0.6, `max_age` 1, `min_hits` 1, `method` m1, `withid` false;
  tracker = project `default_track_method: ellipse`. Stitching (`stitch_tracklets` defaults): `min_length` 10, `split_tracklets` True,
  `prestitch_residuals` True, `max_gap` None (automatic), `weight_func` None.

## 4 Environment

`env.txt` = `uv pip freeze --python /workspace/envs/dlc-v2/bin/python`, read from the cluster on 2026-11-27 (identical to the
`/workspace/envs/dlc-v2.freeze.txt` written at creation). **`/workspace/envs/dlc-v2` is the env that produced the inference results**
(`smoke_out_b`, `full_b` = M04, `full_b_reid` = M04b); `full_b.log` and `full_b_reid.log` show `/workspace/envs/dlc-v2/...` paths.

- Python 3.11.15 (uv venv; uv 0.11.7 in the container now), `deeplabcut==3.0.2` from PyPI (Tsinghua mirror), installed without the
  `[gui]` extras; `torch==2.6.0+cu124`, `torchvision==0.21.0+cu124` (aliyun mirror; driver 550 supports CUDA ≤ 12.4);
  `filterpy==1.4.5`; others resolved: numpy 2.4.6, pandas 2.3.3, tables 3.11.1, scipy 1.17.1, timm 1.0.31, albumentations 1.4.3,
  dlclibrary 0.0.12, huggingface-hub 2.4.0, hf-xet 1.8.0, opencv-python-headless 5.1.0.95 (97 packages).
- `opencv-python` / `opencv-contrib-python` are excluded with the uv override `/workspace/envs/no-gui-opencv.overrides.txt`
  (created by `data/make_common_env.sh`): the container has no libGL. `MPLBACKEND=Agg`, `QT_QPA_PLATFORM=offscreen`.
- Install: `bash methods/_shared/dlc/setup.sh /workspace/envs/dlc-v2 methods/M04/env.txt` (`run.sh` does this if the env is missing).
  It uses `env.txt` minus the filterpy line as constraints, pins `filterpy==1.4.5`, and asserts the Kalman-filter matrix (see 7).
- **Why `/workspace/envs/dlc` was abandoned**: the first env (built by `dlc/setup.sh` without constraints) resolved `filterpy==2.0.0`
  (DLC only requires `filterpy>=1.4.4`), which breaks DLC's ellipse tracker (7.2). `dlc-v2` was built with the first env's freeze as
  constraints; the two freezes differ only in `filterpy` (2.0.0 vs 1.4.5). The first env is kept on the cluster. Project creation,
  training and `evaluate_network` ran in `dlc` (they do not use filterpy); `run.sh` uses `dlc-v2` for every stage.

### 4.1 Network access and telemetry

DeepLabCut 3.0.2 has no usage statistics of its own (source scan: network calls only in the GUI, the TensorFlow model-zoo download and
`hf_hub_download` for backbone weights; the optional wandb logger is not configured or installed). The libraries it uses do send data:

Before the coordinator's telemetry rule (all in the training stage, env `dlc`, `HF_HUB_DISABLE_TELEMETRY` not set; from
`train_probe2.log`, `train_main.log` and `hf_home/xet/logs/xet_20261126T174748748+0000_12446.log`):

| time (UTC, 2026-11-26) | request | content |
|---|---|---|
| 17:47:48 | GET `https://hf-mirror.com/api/agent-harnesses` | huggingface_hub 2.4.0 AI-agent detection registry (fetched because telemetry was on; cached 24 h). User-Agent only; no `agent/` field in the UA |
| 17:47:48 | HEAD `https://hf-mirror.com/timm/resnet50_gn.a1h_in1k/resolve/main/model.safetensors`, GET `.../xet-read-token/b5b1dcfc…` | ImageNet weight download; UA `timm/1.0.31; hf_hub/2.4.0; python/3.11.15; torch/2.6.0+cu124` |
| 17:47:49–57 | `https://cas-server.xethub.hf.co` (Hugging Face Xet storage, direct, not through the mirror) | weight chunks; **17:47:57.82 hf_xet 1.8.0 sent one telemetry event `xet_download_summary`, accepted with 200 OK** (log line archived in `experiments/M04_dlc_multianimal/logs/xet_telemetry_event.txt`); field names in the binary include client_version, cpu_count, endpoint_host, duration_ms, session_id (session `01a218f8-…`) |
| 17:51:29 | HEAD `.../model.safetensors` | main training start; weights already cached, nothing downloaded, no xet event |

Package installation also sent uv's User-Agent (OS and Python version) to the Tsinghua PyPI and aliyun mirrors (env `dlc`, finished
17:38:49 UTC; env `dlc-v2`, 18:52:01–18:52:47 UTC).

Switches now set (in the shared scripts):

| stage | switches | effect |
|---|---|---|
| `train.sh` | `HF_HUB_DISABLE_TELEMETRY=1`, `YOLO_OFFLINE=1`, `HF_ENDPOINT=https://hf-mirror.com` | no agent-registry request and no torch version in the UA (huggingface_hub 2.4.0 calls `detect_agent()` only when telemetry is on); the hf_xet binary also contains the names `HF_HUB_DISABLE_TELEMETRY` / `DO_NOT_TRACK` (whether that suppresses `xet_download_summary` was not tested). The ImageNet weights still have to be downloaded unless cached; with a filled `$DLC_CACHE/hf_home`, `export HF_HUB_OFFLINE=1` makes training fully offline |
| `make_project.py` (via `run.sh`), `evaluate.sh`, `analyze.sh`, `run_reid.sh` | `HF_HUB_DISABLE_TELEMETRY=1`, `HF_HUB_OFFLINE=1`, `YOLO_OFFLINE=1` | no hub requests at all (the trained model's config has `pretrained: false`, so inference loads no backbone weights) |

`evaluate`, `smoke_out_b`, `full_b`, `full_b_reid` and the 2026-11-27 reproduction check ran with these offline switches (`dlc_v2` /
`dlc_v3` scripts); none of the logs after the training (including the void `smoke_out` and `full`) contains an `HTTP Request` line.

## 5 Weights / models

- **ImageNet initialisation (downloaded)**: `timm/resnet50_gn.a1h_in1k`, file `model.safetensors`, revision
  `b5b1dcfc1a526af275ec440b8d697c66c90a98b1`, 102,242,522 bytes, sha256 `62e492d274e18fe5e15ee446973067022d15f7b36638d9b39bf8b9961bfb25ee`
  (`weights.sha256`); source https://huggingface.co/timm/resnet50_gn.a1h_in1k, fetched through `HF_ENDPOINT=https://hf-mirror.com`
  by DLC's backbone loader; cached at `/workspace/runs/M04_dlc/hf_home`. Weight license: not checked (model card not downloaded).
- **Pose model: trained here.** Data: the dataset split above (train 1237 images, val 142). Shuffle 2, 80 epochs, `train_network`
  3120 s (wall 3128 s, 17:51:22–18:43:30 UTC), finished all epochs (rc 0, cap not reached). Snapshot used: `snapshot-best-080.pt`
  (epoch 80, best by val mAP), 112,112,418 bytes, sha256 `583fbd956c912879b532f457f3971d80e6cf5dd4d687d17abf75e2c96c6f0c40`, at
  `/workspace/runs/M04_dlc/project/M04pose8-tb-2026-11-26/dlc-models-pytorch/iteration-0/M04pose8Nov26-trainset90shuffle2/train/`
  (with its `pytorch_config.yaml` after PAF pruning). Not redistributed in the repo.
- Validation (DLC "test" = our 142 val images, pcutoff 0.6) during training (`learning_stats.csv`):

| epoch | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 |
|---|---|---|---|---|---|---|---|---|
| val RMSE (px) | 4.89 | 4.72 | 3.79 | 2.95 | 2.75 | 2.70 | 2.63 | 2.61 |
| val mAP | 48.27 | 55.71 | 55.09 | 64.83 | 67.66 | 67.58 | 67.68 | 68.07 |

- `evaluate_network` on `snapshot-best-080.pt` (186 s; `evaluation-results-pytorch/iteration-0/CombinedEvaluation-results.csv`):

| split | RMSE (px) | RMSE, p ≥ 0.6 | mAP | mAR |
|---|---|---|---|---|
| train (1237 images) | 2.90 | 2.75 | 71.33 | 77.50 |
| val (142 images) | 2.60 | 2.50 | 68.22 | 72.74 |

## 6 Compute and time

gpu-server, NVIDIA GeForce RTX 3090 24 GB (driver 550.54.14), GPU 1 through `gpu1.lock`, shared with jobs on the other slot of the same card.
Times from the archived logs (UTC, 2026-11-26) unless marked as file mtimes.

| stage | env | time | wall | GPU memory |
|---|---|---|---|---|
| env `dlc` | — | `setup.done` 17:38:49 (mtime) | not recorded (install step 24.5 s) | — |
| make project | `dlc` | 17:43:18–17:43:20 (project mtimes) | not recorded | — |
| probe, first start (failed, 7.1) | `dlc` | 17:45:53–17:46:11 | 18 s | — |
| `TrainingFraction` edit | `dlc` | 17:47:41 (config.yaml mtime) | — | — |
| timing probe, shuffle 1, 2 epochs | `dlc` | 17:47:42–17:49:45 | 123 s (`train_network` 116 s) | 3988 MiB (DLC report) |
| **training, shuffle 2, 80 epochs** | `dlc` | 17:51:22–18:43:30 | **3128 s** (`train_network` 3120 s) | 3988 MiB (DLC report); 9671 MiB already in use on GPU 1 at start (nvidia-smi) |
| training total (failed start + probe + main) | | | 3269 s = 54.5 min (≤ 60) | |
| `evaluate_network` (+ PAF pruning) | `dlc` | 18:51:37–18:54:49 | 192 s (`evaluate_network` 186 s) | not recorded |
| env `dlc-v2` | — | 18:52:01–18:52:47 (file mtimes) | 46 s | — |
| smoke, 900 frames (`smoke_out_b`) | `dlc-v2` | lock 18:54:49–18:55:32 | `analyze_videos` 37 s (84 s incl. 41 s lock wait) | not recorded |
| **inference, 7200 frames (`full_b`)** | `dlc-v2` | 18:55:32–19:00:04 | **`analyze_videos` incl. tracking and stitching 266 s**, wall 272 s | not recorded |
| convert | `dlc-v2` | `result.csv` 19:00:39 (mtime) | not recorded | CPU |

Per-epoch training time varied between about 29 and 47 s (10-epoch averages from the `train.txt` timestamps, evaluation included);
the archived notes attribute this to idtracker.ai running on the other slot of GPU 1.

## 7 Changes and patches to the original method, and failures

No DLC source file is modified. Our code calls the public API: `make_project.py` (dataset conversion and project creation),
`train.sh`, `evaluate.sh`, `analyze.sh` (thin wrappers with the parameters of 3), `convert.py` (common CSV).

1. **`TrainingFraction`**: the first training start failed after 18 s ("Couldn't find any shuffles with trainingsetindex=0", see 3).
   The archived project was built by the first `make_project.py` (`/workspace/methods/dlc/`), and the config was then set to `[0.9]` with
   `auxiliaryfunctions.edit_config` (17:47:41 UTC; the command itself is not archived). The repo `make_project.py` (= `dlc_v2`/`dlc_v3`)
   does the same edit as its last step; the resulting config (`experiments/M04_dlc_multianimal/logs/project_config.yaml`) is what training used.
2. **filterpy 2.0.0 breaks DLC tracking** (main failure): `filterpy.common.kinematic_kf(2, 1, dim_z=2, order_by_dim=False)` returns the
   measurement matrix `H = [[1,1,0,0],[1,1,0,0]]` in 2.0.0 instead of `[[1,0,0,0],[0,1,0,0]]` (1.4.5). DLC's ellipse tracker builds its
   Kalman filter with it, predictions diverge and almost nothing is matched across frames: on the 30-s clip the env-`dlc` run
   (`smoke_out`) produced 6328 tracklets, median length 1, longest 4 frames, none ≥ 10 frames (`min_length`), and `stitch_tracklets`
   failed with `OSError: Tracklets are empty`; the 4-min env-`dlc` run (`full`, 18:45:19–18:51:37) finished but its tracks are unusable.
   With `filterpy==1.4.5` (`full_b`): 652 tracklets, median length 26, longest 3394 frames. Fix: env `dlc-v2` with `filterpy==1.4.5` (everything else identical);
   `setup.sh` asserts the H matrix. `smoke_out/` and `full/` are void and were not used. Training and evaluation do not use filterpy.
3. **Stitching reconstructed only 14 of 19 tracks**: on the 4-min video `stitch_tracklets(n_tracks=19)` warned "No optimal solution found.
   Employing black magic… The fallback flow problem is also infeasible. Could not reconstruct 5 remaining tracks from 270 remaining
   tracklets. Only 14 tracks could be reconstructed." `individual15`–`individual19` are empty, so `result.csv` has at most 14 boxes per
   frame. This is the result with default stitching parameters; **nothing was tuned**.
4. CPU debug runs during training (`runs/M04_dlc/cpu_debug_probe_model/`, `cpu_debug_smoke_midtrain/`) and a converter test on synthetic
   data (`convert_unit_test/`) are left on the cluster; they did not feed any result. DLC itself renames the previous `snapshot-best-0XX.pt`
   to `snapshot-0XX.pt` when a new best appears (DLC behaviour).
5. Code versions on the cluster (nothing could be overwritten, so each fix got a new directory):

| cluster directory | used for | differs from the repo copy |
|---|---|---|
| `/workspace/methods/dlc/` | env `dlc`, project (`make_project.py` sha256 `2425633e…`), probe, **training** (`train.sh` sha256 `c85cfd41…`) | `make_project.py` lacks the `TrainingFraction` step; `train.sh` lacks the telemetry line; scripts point to env `dlc` |
| `/workspace/methods/dlc_v2/` | **`evaluate`** (`evaluate.sh` sha256 `95e4c86b…`; env `dlc-v2` did not exist yet at 18:51:37); `smoke_out`, `full` (void; per the archived tool README) | env `dlc` instead of `dlc-v2` |
| `/workspace/methods/dlc_v3/` | env `dlc-v2`, `smoke_out_b`, **`full_b` (= M04)**, `full_b_reid` (= M04b) | none in commands and parameters (below) |

**The repo copy matches what produced `results/M04.csv` and `results/M04b.csv`**: `methods/_shared/dlc/` is `/workspace/methods/dlc_v3/`
with paths turned into arguments and variables. `convert.py` (sha256 `966a523a…`) and `make_project.py` (`41010c9e…`) are byte-identical to
`dlc_v3`; in `train.sh`, `evaluate.sh`, `analyze.sh` (= `dlc_v3/run.sh`, renamed) and `run_reid.sh` the embedded Python blocks are
byte-identical and the only code changes are: the project `config.yaml` is an argument instead of the hard-coded
`/workspace/runs/M04_dlc/project/M04pose8-tb-2026-11-26/config.yaml`; env (`DLC_ENV`), GPU (`GPU`), lock (`GPU_LOCK`), HF/torch cache parent
(`DLC_CACHE`) and `HF_ENDPOINT` are variables whose defaults are the archived values (except `DLC_CACHE`, which `run.sh` sets to the output
directory); `setup.sh` takes the env dir and the constraints file as arguments. Superseded code (the `dlc`/`dlc_v2` variants, the Chinese
tool README) is not in the working tree; git history has it.

## 8 Outputs

- Native (DLC, in `<out>/analyze/`, archived `full_b/`): `*_full.pickle` (per-frame detections), `*_meta.pickle`, `*_assemblies.pickle`
  (animals assembled with the PAF graph), `*_el.pickle` (ellipse tracklets), `*_el.h5` (stitched tracks: 19 individuals × 8 keypoints ×
  x, y, likelihood per frame). Scorer `DLC_Resnet50_M04pose8Nov26shuffle2_snapshot_best-80` (contains the project date).
- Conversion (`convert.py`, rule "pose keypoints only" of the common format): for each individual and frame, take the keypoints with
  **likelihood ≥ the project `pcutoff` (0.6, DLC default)**; if fewer than 2 remain, no row; otherwise the box is the bounding box of those
  keypoints, **width and height each at least 20 px** (centred on the keypoint extent). `track_id` = N of `individualN`; `frame_id` = 4052512 +
  frame index; coordinates are original 1024×1024 pixels (DLC analyses at full size, no rescaling). Columns `frame_id,track_id,cx,cy,w,h`,
  2 decimals.
- Self-check (not scoring) against v4 detections with score ≥ 0.35, archived `result_selfcheck.json`: 93,648 rows, `frame_id`
  4052512–4059711, 14 track ids, 9–14 boxes per frame (median 13; v4 median 17), median box 33.2 × 28.4 px, nearest-centre distance median
  2.05 px (p90 7.70 px, 93.8 % < 10 px).

## 9 Provenance

- Archived run: `/workspace/runs/M04_dlc/` (host `<workdir>/runs/M04_dlc/`); project
  `project/M04pose8-tb-2026-11-26/`; inference `full_b/`; logs `train_main.log`, `evaluate.log`, `full_b.log`, `setup_v2.log`.
- `result.csv` = `/workspace/runs/M04_dlc/result.csv`, sha256 `0d8eb591b0fd3102131ee4945f552090752592568a91e1d6a0802ca5e5425c4c`
  (identical to `results/M04.csv` on the local machine, `results/M04.csv (results package)`), converted from
  `full_b/rec1_0000-0400DLC_Resnet50_M04pose8Nov26shuffle2_snapshot_best-80_el.h5` (sha256 `b9fe5e874dc8f5cf…`).
- Archived notes: `experiments/M04_dlc_multianimal/notes.md`, `outcome.json`, `logs/` (log tails, configs, learning stats, self-check,
  xet telemetry line).
- **Reproduction check (2026-11-27, `/workspace/runs/M04_paperprep_smoke/`)**, code copied to `code/methods/` from this repo:
  1. `run.sh smoke900 --video /workspace/runs/M04_dlc/smoke/rec1_0000-0030.mp4 --project-config <archived config>` (inference only, the
     archived 900-frame clip, sha256 `120529139d14…`, created 17:43:06 UTC with `ffmpeg -frames:v 900 -c copy` per the archived tool README
     (command not archived); trained snapshot, GPU 1, `gpu1.lock`, GPU idle of our jobs beforehand):
     `analyze_videos` 38 s, wall 50 s, exit 0. Its `result.csv` (sha256 `e2faf62e…`) is **identical** to the conversion of the archived
     `smoke_out_b/*_el.h5`; the h5 itself has the same shape and missing-value pattern, max abs difference 1.3e-6 (GPU float noise), so
     the files are not byte-identical.
  2. `convert.py` re-run on the archived `full_b/*_el.h5` reproduced `result.csv` byte for byte (sha256 `0d8eb591…`).
  3. The archived project was unchanged afterwards (file listing, sizes, mtimes, and sha256 of all yaml/h5/csv/pickle files compared).
  Training and evaluation were not re-run (55 + 3 min, and evaluation writes into the project).
