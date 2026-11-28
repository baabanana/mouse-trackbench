# M04b — DeepLabCut 3.0.2 multi-animal + transformer re-ID

## 1 What

- **Method**: DeepLabCut 3.0.2 (PyTorch engine) unsupervised transformer re-identification, `deeplabcut.transformer_reID`, part of the
  maDLC tracking pipeline. Paper: *maDLC, Nature Methods 2022*, doi:10.1038/s41592-022-01443-0 (key as in
  `docs/0002-candidates-research.md`). Code: https://github.com/DeepLabCut/DeepLabCut, LGPL-3.0-or-later.
- **Experiment ID**: M04b (card `exp/configs/M04b.json`). **The card was registered after the run** by the coordinator (post hoc, not
  registered before running); before the run it existed only as the M04 card's `next.better` entry ("run transformer reID (M04b) if time allows").
- **This run**: M04 (`methods/M04/`) unchanged up to the ellipse tracklets — same trained model, same detections, assemblies and
  tracklets (copied from M04's analyze folder) — then DLC's transformer re-ID with all default parameters and `n_tracks=19`:
  backbone features at the keypoints, triplets mined from the tracklets, a small transformer trained with a triplet loss on them, and
  the tracklets stitched again with the transformer's appearance similarity added to the stitching cost.

## 2 Entry point

```bash
# inside container trackbench on gpu-server, after methods/M04/run.sh
bash methods/M04b/run.sh <out_dir (must not exist)> --m04-run <out_dir of methods/M04/run.sh>
# or with the archived M04 run:
bash methods/M04b/run.sh <out_dir> --project-config /workspace/runs/M04_dlc/project/M04pose8-tb-2026-11-26/config.yaml \
                                   --m04-analyze /workspace/runs/M04_dlc/full_b
```

| stage | command issued by `run.sh` | archived equivalent |
|---|---|---|
| 1 env (only if `$DLC_ENV` is missing) | `_shared/dlc/setup.sh $DLC_ENV methods/M04b/env.txt` | `/workspace/envs/dlc-v2` (built for M04) |
| 2 re-ID + stitching | `run_reid.sh CFG <M04 analyze dir> <out>/reid 2` | `dlc_v3/run_reid.sh /workspace/runs/M04_dlc/full_b /workspace/runs/M04_dlc/full_b_reid` |
| 3 convert | `convert.py --h5 <out>/reid/*_el_tr.h5 --config CFG --out <out>/result.csv` | same, on `full_b_reid/*_el_tr.h5` → `result_M04b.csv` |

- **Where**: container `trackbench` on gpu-server, GPU 1 through `flock /workspace/locks/gpu1.lock` (variables `GPU`, `GPU_LOCK`, `DLC_ENV`
  default `/workspace/envs/dlc-v2`, `DLC_CACHE` default `<out_dir>`); fully offline (`HF_HUB_OFFLINE=1`).
- **Inputs**: M04's project `config.yaml` with the trained and evaluated shuffle 2, and M04's analyze folder (`*_full.pickle`,
  `*_meta.pickle`, `*_assemblies.pickle`, `*_el.pickle` and the video symlink); both are only read (the pickles are copied with `cp -n`).
- **Outputs**: `<out>/reid/` (DLC native files, transformer checkpoints), `<out>/result.csv` + `result_selfcheck.json`, logs `reid.log`,
  `convert.log`. **Disk: about 15 GB** — the feature file `*_bpt_features.pickle.db` was 14,686,986,240 bytes (14.7 GB) for the
  7200-frame video.
- **Shared files used** (`methods/_shared/dlc/`): `setup.sh`, `run_reid.sh`, `convert.py`; indirectly (through M04) `make_project.py`,
  `train.sh`, `evaluate.sh`, `analyze.sh`.

## 3 Configuration

Everything upstream of the re-ID is M04's configuration (`methods/M04/README.md` §3, `methods/M04/config.json`). Machine-readable: `config.json`.

| parameter | value used | DLC default | why changed |
|---|---|---|---|
| `n_tracks` | 19 | None (= number of individuals in config.yaml, 22) | scene parameter: 19 mice |
| transformer checkpoint folder (`ckpt_folder`) and `destfolder` | `<out>/reid` | the shuffle's train folder / the video's folder | bookkeeping: nothing is written into the shared model folder; no effect on behaviour |

Defaults in effect: `track_method="ellipse"`, `n_triplets=1000`, `train_epochs=100`, `train_frac=0.8`, `shuffle=2`, `trainingsetindex=0`,
`modelprefix=""`; stitching defaults as in M04 (`min_length` 10, `max_gap` automatic, …) plus `transformer_checkpoint`.
`run_reid.sh` does not call `deeplabcut.transformer_reID` itself: it calls the same three functions in the same order with the same
arguments as DLC 3.0.2's `pose_tracking_pytorch/apis.py::transformer_reID` (`compat.create_tracking_dataset`,
`pose_tracking_pytorch.train_tracking_transformer`, `stitch_tracklets(..., transformer_checkpoint=...)`), the only difference being the
checkpoint folder above.

## 4 Environment

Same env as M04: `/workspace/envs/dlc-v2`; `env.txt` = `uv pip freeze --python /workspace/envs/dlc-v2/bin/python`, read from the cluster
on 2026-11-27 (identical to `methods/M04/env.txt`). `full_b_reid.log` shows `/workspace/envs/dlc-v2/...` paths. deeplabcut 3.0.2,
torch 2.6.0+cu124, filterpy 1.4.5 (the env `/workspace/envs/dlc` with filterpy 2.0.0 was abandoned because it breaks the ellipse tracker
these tracklets come from; see `methods/M04/README.md` §4 and §7.2). Install: `bash methods/_shared/dlc/setup.sh /workspace/envs/dlc-v2 methods/M04b/env.txt`.

Network and telemetry: M04b makes no network requests — `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `YOLO_OFFLINE=1` are set in
`run.sh` and `run_reid.sh`, and `full_b_reid.log` contains no `HTTP Request` line. The requests made before the coordinator's telemetry
rule (huggingface_hub agent registry and the hf_xet `xet_download_summary` event to `cas-server.xethub.hf.co`, 17:47–17:51 UTC) belong to
M04's training stage; see `methods/M04/README.md` §4.1.

## 5 Weights / models

- No weights downloaded by M04b. The pose model is M04's `snapshot-best-080.pt` (sha256
  `583fbd956c912879b532f457f3971d80e6cf5dd4d687d17abf75e2c96c6f0c40`, trained here; ImageNet initialisation in `methods/M04/weights.sha256`).
- **Re-ID transformer: trained here**, unsupervised, on 1000 triplets mined from M04's ellipse tracklets of the 4-minute video itself
  (train/test 0.8/0.2 of the triplets), 100 epochs in 47 s. Triplet accuracy (log, every 10 epochs): train 0.90 → 0.99, test 0.76–0.81,
  0.81 at epoch 100. Checkpoint used: `dlc_transreid_100.pth`, 2,667,761 bytes, sha256
  `2b06e51c05990ab239db8abb3a699efc826dc73af045f6880e3b58d36e821e45`, `/workspace/runs/M04_dlc/full_b_reid/`.

## 6 Compute and time

gpu-server, NVIDIA GeForce RTX 3090 24 GB, GPU 1 through `gpu1.lock`; from `full_b_reid.log` (UTC, 2026-11-26):

| step | time |
|---|---|
| lock acquired | 19:00:38 (no wait) |
| `create_tracking_dataset` (re-runs the pose network to extract backbone features at the keypoints, mines triplets) | 366 s |
| `train_tracking_transformer` (100 epochs) | 47 s |
| `stitch_tracklets` with the transformer | 48 s |
| pipeline total / wall | **461 s / 467 s** (19:00:38–19:08:25) |
| convert | `result_M04b.csv` 19:09:13 (mtime), duration not recorded |
| GPU memory | not recorded |

## 7 Changes and patches to the original method, and failures

- No DLC source file is modified; the call sequence of `transformer_reID` is reproduced in `run_reid.sh` (see 3) only to keep the
  checkpoint out of the model folder.
- **Stitching again reconstructed only 14 of 19 tracks**: "No optimal solution found. Employing black magic… The fallback flow problem is
  also infeasible. Could not reconstruct 5 remaining tracks from 268 remaining tracklets. Only 14 tracks could be reconstructed."
  `individual15`–`individual19` are empty; at most 14 boxes per frame. Default parameters, **nothing was tuned**.
- DLC printed `RuntimeWarning: invalid value encountered in cast` (stitch.py, triplet mining) and `Mean of empty slice`
  (tracking_utils/preprocessing.py) during `create_tracking_dataset` / stitching; they are warnings, the run completed (exit 0). Their
  effect was not investigated.
- **14.7 GB feature file left on the cluster**: `/workspace/runs/M04_dlc/full_b_reid/rec1_0000-0400DLC_Resnet50_M04pose8Nov26shuffle2_snapshot_best-80_bpt_features.pickle.db`
  (14,686,986,240 bytes) plus `*_triplet_vector.npy` (393,216,128 bytes); not deleted (cluster rule: no deletions).
- Code version: `methods/_shared/dlc/run_reid.sh` is `/workspace/methods/dlc_v3/run_reid.sh` (the version that produced `full_b_reid`)
  with the config path as first argument instead of hard-coded, and env/GPU/lock/cache as variables; its Python block is byte-identical.
  `convert.py` is byte-identical (sha256 `966a523a…`). Details in `methods/M04/README.md` §7.5.

## 8 Outputs

- Native (DLC, in `<out>/reid/`, archived `full_b_reid/`): `*_el_tr.h5` (tracks after transformer stitching, same layout as M04's `*_el.h5`),
  `*_bpt_features.pickle.db`, `*_triplet_vector.npy`, `dlc_transreid_{10..100}.pth`, `dlc_transreid_results.pickle`, plus the copied
  M04 pickles.
- Conversion: same `convert.py` and box rule as M04 — keypoints with likelihood ≥ the project `pcutoff` (0.6), at least 2 such keypoints,
  their bounding box with **width and height each ≥ 20 px**; `track_id` = N of `individualN`; `frame_id` = 4052512 + frame index; original
  1024×1024 pixels.
- Self-check (not scoring), archived `result_M04b_selfcheck.json`: 93,079 rows, `frame_id` 4052512–4059711, 14 track ids, 9–14 boxes per
  frame (median 13), median box 33.1 × 28.3 px, nearest-centre distance to v4 (score ≥ 0.35) median 2.05 px (p90 7.83 px, 93.6 % < 10 px).

## 9 Provenance

- Archived run: `/workspace/runs/M04_dlc/full_b_reid/` (host `<workdir>/runs/M04_dlc/full_b_reid/`),
  log `/workspace/runs/M04_dlc/full_b_reid.log`; input = `/workspace/runs/M04_dlc/full_b/` (M04).
- `result.csv` = `/workspace/runs/M04_dlc/result_M04b.csv`, sha256 `3498678c8a121b269cd8ff45a1d50bebe53f3eccd385d76850339636e87500bb`
  (identical to `results/M04b.csv` on the local machine, `results/M04b.csv (results package)`), converted from
  `full_b_reid/rec1_0000-0400DLC_Resnet50_M04pose8Nov26shuffle2_snapshot_best-80_el_tr.h5` (sha256 `0c071b4440a567d7…`).
- Archived notes: `experiments/M04b_dlc_transformer_reid/notes_from_M04.md` (copy of the M04 notes), `outcome.json`; log tail and
  self-check in `experiments/M04_dlc_multianimal/logs/full_b_reid.tail.txt`, `M04b_selfcheck.json`.
- Reproduction check (2026-11-27): `convert.py` re-run on the archived `*_el_tr.h5` (in `/workspace/runs/M04_paperprep_smoke/reconvert/`)
  reproduced `result_M04b.csv` byte for byte. The re-ID stage itself was **not** re-run: there is no archived 900-frame M04b run to compare
  with, and `create_tracking_dataset` writes a feature file of the kind above (14.7 GB for 7200 frames) that could not be deleted afterwards
  under the cluster rules. `run.sh` was only syntax-checked (`bash -n`).
