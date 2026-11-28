# X03 — SLEAP tracker only (sleap-nn 0.3.5, track-only mode) on the v4 boxes + keypoints

## 1 What

- **Method:** the tracker of SLEAP. Paper: SLEAP, Nature Methods 2022 (Pereira et al.),
  doi:10.1038/s41592-022-01426-1 (reference as listed in `docs/0002-candidates-research.md`); PyTorch backend
  **sleap-nn 0.3.5** (no paper of its own).
- **Experiment ID:** X03 (`exp/configs/X03.json`, "sleap_tracker_v4det"; control M03).
- **This run:** SLEAP's classic tracker in track-only mode (no SLEAP model) on our v4 detector's detections — 8
  keypoints per detection with score ≥ 0.35 — with exactly the tracker settings of M03 (docs "Crowded Scenes"
  example, `--max_tracks 19`). Compared with M03 it isolates the detection; compared with B03 the tracker.

## 2 Entry point

```bash
# inside the container `trackbench` on gpu-server (layout: data/README.md); CPU only, normally detached with docker exec -d
bash methods/X03/run.sh <out_dir> [n_frames=7200]
```

- **Steps:** a missing environment is created first by `../_shared/sleap/setup.sh`; then
  `_shared/sleap/make_x03_input.py` (v4 CSV → untracked `x03_input.slp`), `sleap-nn predict -i x03_input.slp
  <tracking flags> --device cpu` (no `-m` = track-only), `_shared/sleap/convert.py` (→ `result.csv`).
- **Inputs:** `/workspace/data/v4_detections_window.csv` (`DETS`) and, only as the video reference stored in the
  `.slp`, `/workspace/data/rec1_0000-0400.mp4` (`VIDEO`; frame k = frame_id 4052512 + k).
- **Outputs** in `<out_dir>`: `x03_input.slp`, `tracked.slp`, `result.csv`, `convert.json`, `run.log`, `done`. Refuses
  to overwrite. Variables: `THREADS` (default 4), `SLEAP_ENV`, `SLEAP_GL`, `DETS`, `VIDEO`.
- **Shared files used by X03:** `methods/_shared/sleap/setup.sh`, `make_x03_input.py` (imports the skeleton from
  `convert_dataset.py`), `tracking_flags.sh` (same file as M03), `convert.py`.
- **How the archived result was made:** `THREADS=4 bash run_x03.sh /workspace/runs/X03_sleap_v4det 7200` (after a
  900-frame smoke into `smoke900/`), launched by the method subagent. `run_x03.sh` is now `methods/X03/run.sh` with the
  same commands and parameters (paths as variables; `make_x03_input.py` / `convert.py` thresholds now passed
  explicitly with the same values as their defaults; env check added; the thread count is logged).
- **Paper-prep reproduction check (2026-11-27, gpu-server, CPU, new directory `/workspace/runs/X03_paperprep_smoke/`, code
  copied there):** `THREADS=4 bash run.sh /workspace/runs/X03_paperprep_smoke/smoke900 900` → `result.csv` sha256
  `8db134b98919261933e934601efc202b7bc3171c819e08a05210f02172e5fe42`, **byte-identical** to the archived
  `/workspace/runs/X03_sleap_v4det/smoke900/result.csv`; 226 s in total (tracker 210.6 s) vs 218 s archived (tracker
  205.4 s).

## 3 Configuration

"Default" = `sleap-nn predict` / classic-tracker default in sleap-nn 0.3.5. Everything not listed is the default.
Machine-readable copy: `config.json`.

| parameter | value used | method default | why changed |
|---|---|---|---|
| detections | `v4_detections_window.csv`, frame_id 4052512–4059711, **score ≥ 0.35** | — | input: the v4 tracker's own threshold |
| keypoints | v4 keypoints with **score < 0.2 set to missing** (NaN) | — | input conversion; no further reason recorded; 0.2 equals sleap-nn's default `peak_threshold` for its own predictions |
| instance | one `PredictedInstance` per detection on M03's 8-node skeleton (nose, left_ear, right_ear, neck, back, tail_base, head, lumbar): points = v4 keypoints, `point_scores` = v4 keypoint scores, `score` = v4 box score; no tracks | — | input; the v4 box (cx, cy, w, h) is **not** passed (a SLEAP instance has no box; the tracker scores keypoints by OKS) |
| `--tracking`, no `--model_paths` | track-only | no tracking | the task; docs: "Omit `--model_paths` for track-only mode" |
| `--candidates_method` | `local_queues` | `fixed_window` | docs "Crowded Scenes" example (as M03) |
| `--tracking_window_size` | 10 | 5 | docs "Crowded Scenes" example (as M03) |
| `--max_tracks` | 19 | none (docs example: 10) | scene parameter: 19 mice |
| `--device` | `cpu` (`CUDA_VISIBLE_DEVICES=""`) | `auto` | no model, no GPU needed |
| box rule in `convert.py` | visible-keypoint extent, each side ≥ 20 px | — | common output rule for pose-only methods (`docs/agent-brief.md` §4) |

Tracker defaults kept: classic tracker, features keypoints, scoring OKS (oks_stddev 0.025), reduction mean, Hungarian
matching, no optical flow (`--use_flow` off), no Kalman filter, no
`--link_tracklets`, no culling. The tracker flags come from the single file `_shared/sleap/tracking_flags.sh`, which
M03 sources too. No tuning.

## 4 Environment

Same environments as M03 (created by `../_shared/sleap/setup.sh`):

- `/workspace/envs/sleap` — uv venv, Python 3.11.15: **sleap-nn 0.3.5** (PyPI release via the Tsinghua mirror; git
  commit not recorded), sleap-io 0.9.6, torch 2.6.0+cu124 / torchvision 0.21.0+cu124 (aliyun mirror), lightning 2.6.6,
  skia-python 138.0, opencv-python-headless 5.1.0.95 (GUI `opencv-python` excluded with uv `--override
  /workspace/envs/no-gui-opencv.overrides.txt`), numpy 2.4.6, pandas 3.1.1. Full list: `env.txt` (`uv pip freeze`).
- `/workspace/envs/sleap-gl` — separate conda-forge prefix (micromamba 2.10.0) with libEGL/libGL/libexpat 1.7.0 /
  2.11.0 and X11 dependencies for skia-python, exposed only through `/workspace/envs/sleap-gl/egl-only/` as
  `LD_LIBRARY_PATH`. Full list: `env-sleap-gl.txt`.

Install commands: see `methods/M03/README.md` §4 or `_shared/sleap/setup.sh`. License: sleap-nn metadata says
BSD-3-Clause, the shipped `LICENSE` file is GPL-3.0; sleap-io BSD-3-Clause. Telemetry: none found (W&B only when a
training config sets `use_wandb`; track-only does not train).

## 5 Weights / models

None. Track-only mode loads no model; the poses are the v4 detector's (`/workspace/data/X1.pt`, documented with the v4
inputs, not part of this method).

## 6 Compute and time

gpu-server, container `trackbench`, **CPU only** (no GPU, no lock), 4 threads (`THREADS=4` per the archived command list
in the old `methods/sleap/README.md`; not echoed in that run.log). Memory not recorded.

| run | input build | tracking (sleap-nn "Total runtime") | conversion | total | from |
|---|---|---|---|---|---|
| smoke, 900 frames, 2026-11-26 18:03:18–18:06:56 UTC | 2 s | 213 s (205.4 s) | 3 s | 218 s | `smoke900/run.log` |
| **full, 7200 frames, 2026-11-26 18:16:02–18:49:44 UTC** | 8 s | 2003 s (1985.2 s) | 11 s | **2022 s** | `run.log` |

## 7 Changes and patches to the original method, and failures

- No change to sleap-nn. The only code is ours: the input conversion (`make_x03_input.py`) and the output conversion
  (`convert.py`).
- The tracker prints `RuntimeWarning`s ("All-NaN slice encountered", "Mean of empty slice"), consistent with the 7
  detections whose keypoints are all below 0.2 (all points missing); tracking completes normally.
- With `--max_tracks 19` the tracker output 19 instances in the one frame that had 20 detections (k = 6786): the one
  not written is the lowest-scoring detection (score 0.356), which lies about 2 px from another detection (0.475) —
  hence 120,155 instances in `tracked.slp` vs 120,156 in `x03_input.slp` (checked by comparing the two files per
  frame).
- No failures. Repository changes for the paper (2026-11-27): code moved from `methods/sleap/` to
  `methods/_shared/sleap/`; `make_x03_input.py`, `convert_dataset.py`, `convert.py`, `tracking_flags.sh` are
  byte-identical to the code as run (`/workspace/methods/sleap/`); `run_x03.sh` → `methods/X03/run.sh` (see §2).

## 8 Outputs

- **Input as built:** 7200 frames (every frame has detections), 120,156 instances; visible keypoints per instance:
  8 → 119,606, 7 → 199, 6 → 192, 5 → 57, 4 → 69, 3 → 16, 2 → 7, 1 → 3, 0 → 7 (`run.log`).
- **Native:** `tracked.slp` (sleap-io HDF5), 120,155 instances, 19 tracks (`track_0`–`track_18`).
- **Conversion** (`_shared/sleap/convert.py`) to `result.csv` `frame_id,track_id,cx,cy,w,h`: `frame_id` = 4052512 + k;
  `track_id` = n of `track_<n>`. Dropped and counted: 7 instances with no visible keypoint (the 7 all-below-0.2
  detections); no untracked instances; no duplicate track in a frame.
- **Box rule:** the extent of the instance's **visible keypoints** (the v4 keypoints with score ≥ 0.2), centred on
  that extent, each side at least 20 px (`docs/agent-brief.md` §4, pose-points rule) — not the v4 box. 59.5 % of rows
  have w or h raised to 20 px.
- `result.csv`: 120,148 rows, frames 4052512–4059711, 13–19 rows per frame (median 17), 19 track IDs. Coordinate
  self-check against v4 detections with score ≥ 0.35: median 1.31 px, pass (`convert.json`).

## 9 Provenance

- **Archived run that produced `results/X03.csv`:** `/workspace/runs/X03_sleap_v4det/` on gpu-server (host path
  `<workdir>/runs/X03_sleap_v4det/`): `result.csv` sha256
  `4934dae83a11de34e91adc9a4285730bd5c5098f30e81a82e4f9708f26b04a67` (equal to `results/X03.csv` on the local machine),
  `x03_input.slp` (sha256 `ced50c1f…1ca1844`), `tracked.slp`, `run.log`, `convert.json`, `done` (`exit=0`);
  `smoke900/` (900-frame smoke, `result.csv` sha256 `8db134b9…5fe42`). Code as run: `/workspace/methods/sleap/`.
- Launched by the method subagent; collected and scored by the coordinator (`bin/collect_sleap.sh`) after the
  subagent's early hand-back.
- Notes: `experiments/X03_sleap_tracker_v4det/notes.md`, `outcome.json`; `experiments/LOG.md` (2026-11-26 18:35Z,
  19:25Z). Corrections to `notes.md`: the coordinate self-check median is 1.31 px (`convert.json`; the 2.4 px there is
  M03's smoke value), and 120,155 is the instance count of `tracked.slp`, `result.csv` has 120,148 rows.
- Paper-prep check: `/workspace/runs/X03_paperprep_smoke/` (§2).
