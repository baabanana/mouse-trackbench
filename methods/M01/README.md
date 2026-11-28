# M01 — idtracker.ai v6 (6.0.14)

## 1 What

- **Method:** idtracker.ai v6, run through its official headless command line (`idtrackerai --load settings.toml --track`).
  The pipeline is idtracker.ai's own: intensity-threshold segmentation into blobs, a crossing detector (a small CNN that
  idtracker.ai trains on this video), a contrastive (self-supervised) identity network that it also trains on this
  video, clustering into 19 identities, a crossing solver, and output of one centroid per identity per frame.
- **Paper:** `idtrackerai2026` (Torrents, Costa, de Polavieja, *eLife* 14:RP107602, 2026, doi:10.7554/eLife.107602).
  The original idtracker.ai is `idtrackerai2019`. Keys as in `docs/references.md`; method row 1 of
  `docs/0002-candidates-research.md`.
- **Experiment ID:** M01 (card `exp/configs/M01.json`).
- **This run:** idtracker.ai 6.0.14 on all 7200 frames of `rec1_0000-0400.mp4`. We set only the scene parameters
  (number of animals, segmentation thresholds, ROI). Everything else is the idtracker.ai default. We trained no external
  model and tuned nothing against the gold standard.

## 2 Entry point

```
# inside the container `trackbench` on gpu-server (container layout /workspace/{data,envs,runs,locks})
bash methods/M01/run.sh /workspace/runs/<new_dir> full     # all 7200 frames  -> produced results/M01.csv
bash methods/M01/run.sh /workspace/runs/<new_dir> smoke    # frames [0, 900) only
```

- **Where:** gpu-server, container `trackbench`, physical GPU1 (`CUDA_VISIBLE_DEVICES=1`), lock `/workspace/locks/gpu1b.lock`.
- **Steps:**
  1. If `$IDT_ENV/bin/idtrackerai` (default `/workspace/envs/idtrackerai`) is missing, `setup.sh` builds the env.
  2. `settings.toml` is copied into the output directory. In smoke mode a second file `settings_smoke.toml`
     (`tracking_intervals = [[0, 900]]`) is also written there.
  3. `cd OUT && CUDA_VISIBLE_DEVICES=1 idtrackerai --load OUT/settings.toml [OUT/settings_smoke.toml] --output_dir OUT --track`
     runs under `flock`, with `IDTRACKERAI_DISABLE_ANALYTICS=1`.
  4. `python -I convert.py --session OUT/session_M01 --out OUT/result.csv` writes the common CSV. In smoke mode
     `--max-frames 900` is added, as in the archived smoke conversion. It only limits the frame range of the
     statistics, and `result.csv` is byte-identical either way.
- **Inputs:**
  - `/workspace/data/rec1_0000-0400.mp4` (H.264, 30 fps, 1024×1024, 7200 frames; frame k = frame_id 4052512 + k).
  - `/workspace/data/v4_detections_window.csv`, used only for the coordinate self-check in `convert.py`.
  - The variables `IDT_ENV`, `GPU_ID`, `GPU_LOCK`, `VIDEO` and `V4` override the defaults. A different `VIDEO` changes
    only the `video_paths` line of the copied settings file.
- **Outputs (in OUT):**
  - Logs: `run.log`, `idtrackerai.log`, `gpu.log` (nvidia-smi every 20 s), `convert.log`.
  - `session_M01/`: idtracker.ai's native output.
  - `result.csv` and `result_convert_stats.json`.
  - `done`: `exit=<0|1> idtrackerai_raw_status=<n> convert_status=<n>`.
- **Refusals:** the script exits without doing anything if OUT already exists.
  - Nothing outside OUT is written, except the env and its `.freeze.txt` when `setup.sh` has to build them.
  - idtracker.ai itself may also write one small state file into its own env; see section 7.

Files in this directory:

| file | role |
|---|---|
| `run.sh` | the single entry point (above) |
| `settings.toml` | idtracker.ai parameters exactly as run (byte-identical to the archived copy, sha256 `6279553f…`) |
| `convert.py` | session → `result.csv` + coordinate self-check + idtracker.ai's self-reported numbers (unchanged from the archived run) |
| `setup.sh` | builds the uv env. These are the archived install commands, plus `-c env.txt` so that a fresh install gets the recorded versions |
| `no-gui-opencv.overrides.txt` | uv override that keeps GUI OpenCV out. Identical to the cluster's shared `/workspace/envs/no-gui-opencv.overrides.txt` (sha256 `35c8ae52…`) |
| `env.txt` | package list of the env the result came from |
| `config.json` | the parameters below, machine-readable |
| `preview_segmentation.py` | headless stand-in for idtracker.ai's segmentation GUI, used to choose the segmentation parameters (section 3). Not called by `run.sh` |
| `sweep.py` | blob-count comparison of thresholds on 60 frames (section 3). Not called by `run.sh` |

No code is shared with another experiment ID, so there is no `methods/_shared/idtrackerai/`.

## 3 Configuration

`settings.toml` as run. Defaults are those of idtracker.ai 6.0.14 (`idtrackerai/session.py`, `idtrackerai/utils/confparams.py`).

| parameter | value used | idtracker.ai default | why |
|---|---|---|---|
| `video_paths` | `["/workspace/data/rec1_0000-0400.mp4"]` | none (required) | input |
| `number_of_animals` | 19 | 0 (unset; tracking with identities refuses 0) | scene parameter |
| `intensity_ths` | `[0, 85]` | none (required) | scene parameter. With `use_bkg = false`, pixels with gray value in [0, 85] are foreground (black mice on a light floor). Chosen as described below |
| `area_ths` | `[250, 20000]` | none (required) | scene parameter: blob area in px. The lower bound removes floor dirt and wall seams. The upper bound only guards against a huge dark region |
| `use_bkg` | `false` | `false` | same as the default, written explicitly. No background subtraction: the background model (median of 50 frames) would absorb mice that stay still for minutes at the feeders |
| `roi_list` | `["+ Polygon [[125, 35], [930, 35], [1010, 115], [1010, 910], [930, 990], [125, 990], [45, 910], [45, 115]]"]` | none (whole frame) | scene parameter: the arena rectangle x 45–1010, y 35–990 (it keeps the door holes in the four walls), with **the four corners cut** by right triangles with 80 px legs. In the corners a dark wall seam merged with a mouse standing there into one blob (preview frame 4276, top-right) |
| `check_segmentation` | `false` | `false` | same as the default, written explicitly. `true` aborts tracking if any frame has more blobs than animals. The run had 0 such frames, so it would not have changed anything |
| `device` | `"cuda:0"` | `""` (auto: CUDA if available) | needed to run: with `CUDA_VISIBLE_DEVICES=1`, `cuda:0` is physical GPU1 |
| `data_policy` | `"all"` | `"idmatcher.ai"` | output only: the default deletes `session_M01/bounding_box_images/` and `session_M01/crossings_detector/` at the end. We keep everything |
| `trajectories_formats` | `["h5", "npy", "csv"]` | same | default, written explicitly |
| `name` | `"M01"` | `""` (named after the video file) | output only: session folder `session_M01` |
| `tracking_intervals` | not set (full run) / `[[0, 900]]` (smoke only) | not set (whole video) | smoke mode only |

Run-time environment set by `run.sh` (none of it changes tracking):

| variable | value | why |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | 1 | the GPU assigned to this method |
| `IDTRACKERAI_DISABLE_ANALYTICS` | 1 | stops idtracker.ai's usage report (section 7) |
| `QT_QPA_PLATFORM` | offscreen | headless precaution |
| `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS` | 16 | cluster rule (≤ 16 CPU threads) |
| `YOLO_OFFLINE`, `HF_HUB_DISABLE_TELEMETRY` | 1 | added in the paper-prep `run.sh` as a project convention. idtracker.ai uses neither library |

All other parameters are idtracker.ai defaults. These are the values they took at run time, from `run.log` and `session.json`:

- `resolution_reduction`: automatic, chosen as 1. Identification images are 38×38 and the median body length is 53.9 px.
- `number_of_parallel_workers`: 0, which resolved to 4 jobs.
- `frames_per_episode`: 500, giving 15 episodes.
- Contrastive step: `CONTRASTIVE_SILHOUETTE_TARGET` 0.91, `CONTRASTIVE_BATCHSIZE` 400, `CONTRASTIVE_PATIENCE` 30,
  `CONTRASTIVE_MIN_ACCUMULATION` 0.5.
- `TORCH_COMPILE`: false.
- No knowledge transfer and no background model.

### How the segmentation parameters were chosen (no gold standard)

idtracker.ai's official workflow sets `intensity_ths`, `area_ths` and the ROI by looking at its segmentation GUI. There
is no display on the cluster, so `preview_segmentation.py` stands in for that window. It calls idtracker.ai's own
functions (`process_frame`, `build_ROI_mask_from_list`; the rule is gray → `inRange(intensity_ths)` → AND ROI mask →
external contours → keep `area_ths[0] ≤ area ≤ area_ths[1]`). It draws kept blobs (green, with area), rejected blobs
(red) and the ROI on **10 frames**: k = 0, 332, 870, 1049, 2000, 3086, 3554, 4276, 6440, 6657.

- **How the frames were picked:** the set includes frames where many mice crowd along the walls and feeders. The
  original run notes say the v4 detections were used only to find such frames, not to set any value.
- **How the values were judged:** by eye, from the drawn segmentation and the per-frame blob areas. No gold standard,
  no score and no tracking result was used.

Four preview rounds were drawn. They are archived in `/workspace/runs/M01_idtrackerai_segprev/<round>/` (PNG files and
`summary.txt`); copies of the final round are in `experiments/M01_idtrackerai/pics/segprev_final_*` and
`segprev_final_summary.txt`. Blob counts per frame are taken from each round's `summary.txt`:

| round | intensity_ths | area_ths | ROI | blobs per frame over the 10 frames | what the drawings showed (original run notes) |
|---|---|---|---|---|---|
| v1 | [0, 90] | [300, 8000] | rectangle | 11–14 | more touching mice merged into one blob |
| v2 | [0, 60] | [150, 8000] | rectangle | 5–11 | bodies break into small pieces (most kept blobs < 400 px) |
| v2 | [0, 75] | [150, 8000] | rectangle | 11–16 | some mice break apart (e.g. a mouse seen through the translucent house, k = 332) |
| v3 (final) | [0, 85] | [250, 20000] | octagon (corners cut) | 11–16 | kept blobs 307–3592 px; rejected specks 32–97 px (from `summary.txt`); the corner seam at k = 4276 no longer merged with a mouse |

In the ROI the floor's median gray value was 157 in all 10 frames (5th percentile 125–129, 95th 181–182). The mice are
much darker than that.

`sweep.py` was a supplementary check of blob counts only. It ran on 60 frames (every 120th), with the rectangle ROI and
no upper area bound. Its console output was not archived in the original run. It was rerun on 2026-11-27 (CPU only,
stdout only; segmentation is deterministic), and the values below agree with those quoted in the original run notes.
The rows shown are for `area_ths[0] = 250`:

| intensity upper bound | 70 | 75 | 80 | 85 | 90 | 95 | 100 | 110 |
|---|---|---|---|---|---|---|---|---|
| blobs per frame, mean | 11.75 | 12.43 | 12.40 | 12.32 | 12.13 | 12.08 | 12.55 | 15.67 |
| frames with > 19 blobs | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| share of blobs < 400 px | 0.182 | 0.070 | 0.047 | 0.037 | 0.018 | 0.019 | 0.041 | 0.107 |
| merged blobs > 1300 px per frame | 0.98 | 1.72 | 2.13 | 2.43 | 2.70 | 2.98 | 3.42 | 3.88 |

- From 75 to 100 the blob count is stable. Below that range, mice break into pieces.
- At 110, dirt and wall seams start to enter the segmentation.
- Over 80–100, merging of touching mice grows with the threshold.
- 85 was taken from the stable range. The lower area bound 250 sits above the rejected specks and below single bodies.

## 4 Environment

| item | value |
|---|---|
| idtracker.ai | **6.0.14**, PyPI wheel (via the Tsinghua mirror), not a git checkout. Project https://gitlab.com/polavieja_lab/idtrackerai. License **GPL-3.0-or-later** (wheel metadata: "GNU General Public License v3 or later (GPLv3+)"; LICENSE file = GPL v3 text) |
| Python | 3.11.15 (uv-managed CPython), uv 0.11.7, venv `/workspace/envs/idtrackerai` |
| torch / torchvision | 2.6.0+cu124 / 0.21.0+cu124 (aliyun mirror of the PyTorch wheels) |
| key packages | numpy 2.4.6, opencv-python-headless 5.1.0.95 (idtracker.ai's own requirement; no GUI OpenCV), scipy 1.17.1, scikit-learn 1.9.1, h5py 3.16.0, PyQt6 6.12.1 (hard dependency, never loaded by `--track`), requests 2.34.2 |
| system | container `trackbench`: Ubuntu 22.04.4, glibc 2.35, no root. Host kernel 3.10.0-957.el7. NVIDIA driver 550.54.14 |

- **Install:** `setup.sh`. A uv venv with Python 3.11, then torch/torchvision from
  `https://mirrors.aliyun.com/pytorch-wheels/cu124/`, then `idtrackerai==6.0.14 opencv-python-headless` from
  `https://pypi.tuna.tsinghua.edu.cn/simple` with the OpenCV override.
- **Archived install:** these commands built the env on 2026-11-26 17:37 UTC (log
  `/workspace/runs/M01_idtrackerai_setup/setup.log`, `exit=0`, under 1 min).
- **`env.txt`:** the output of `uv pip freeze --python /workspace/envs/idtrackerai/bin/python`, read on 2026-11-27. It
  is identical to the freeze that setup wrote right after the install (`/workspace/envs/idtrackerai.freeze.txt`), so the
  env was not changed in between.

## 5 Weights / models

There are no pretrained weights and nothing was downloaded. **Trained here**, by idtracker.ai itself as part of the
method, on this video only. These are the full-run figures from `run.log`:

| network | training data | stopping / validation | wall time | file in `session_M01/` (size, sha256) |
|---|---|---|---|---|
| crossing detector (IdCNN, 2 classes: individual / crossing) | 2171 blob images (1136 individual + 1035 crossing), labelled automatically by idtracker.ai's area model. Validation: 241 (126 + 115) | stopped when validation accuracy of the individual class reached 100% | ≤ 23 s including data loading (17:58:23–17:58:46 UTC in `run.log`) | `crossings_detector/crossing_detector.model.pt` (3 990 232 B, `4d98f2ed973bc1caab57bb5f9b5456ea8ccb965aaab6a69827138fd5108380ff`) |
| contrastive identity network | 927 individual fragments longer than 3 frames (927 positive and 8458 negative fragment pairs). Silhouette validated on 19 000 images | **best silhouette 0.7737, target 0.91 not reached.** Training stopped after `CONTRASTIVE_PATIENCE` = 30 checks without improvement, at about batch 19 900 (batches of 400, about 11 batches/s) | 31 min 55 s (17:58:58–18:30:53 UTC) | `accumulation/identifier_contrastive.model.pt` (44 778 561 B, `78d613eaf5908cc0f519e45b649127844c1d7dd26e225002fa5734927ba1f314`) |

- **No accumulation.** idtracker.ai found 0 Global Fragments, i.e. no stretch of frames where all 19 mice are visible
  as separate blobs. So the accumulation protocol did not run, and identities come from the contrastive network plus
  k-means clustering.
- **Randomness.** idtracker.ai sets no random seed (there is no `seed` anywhere in the package). Both networks start
  from a fresh random initialisation on every run, so a rerun gives a similar but not identical result. Segmentation
  is deterministic.

## 6 Compute and time

- **Hardware:** gpu-server, GPU1 = NVIDIA RTX 3090 (24 576 MiB), lock `gpu1b.lock`. The lock was acquired in the same second
  as the request in both archived runs.
- **GPU memory:** processes that were not ours already held 11 911 MiB on the card before each start. The peak card
  total during the full run was 14 000 MiB (`gpu.log`, nvidia-smi every 20 s, 104 samples). idtracker.ai's own share
  was not recorded separately.
- **CPU:** segmentation used 4 parallel jobs; thread limit 16.

All times below are UTC on 2026-11-26, from `run.log` and `session.json` timers.

| stage | full run (7200 frames) | smoke run (900 frames) |
|---|---|---|
| env setup (`setup.sh`) | 17:37:03–17:37:42 (env dir and freeze-file timestamps) | — |
| segmentation previews + sweep (CPU) | 17:41–17:46 (preview directory timestamps) | — |
| animal detection (segmentation) | 0:00:12 | 0:00:02 |
| crossing detection | 0:00:54 | 0:00:24 |
| contrastive step | 0:31:55 | 0:04:16 |
| identification | 0:00:08 | 0:00:05 |
| crossings solver | 0:00:50 | 0:01:36 |
| trajectories creation (incl. crossings solver) | 0:01:00 | 0:01:40 |
| idtracker.ai "Tracking session" total | 0:34:22 | 0:06:34 |
| lock acquired → idtracker.ai exited | 17:57:42–18:32:15 (34 min 33 s) | 17:48:39–17:55:24 (6 min 45 s) |
| `convert.py` | finished 18:33:21 (`result.csv` mtime). Start not recorded | not recorded |

## 7 Changes and patches to the original method, and failures

- **idtracker.ai code was not modified.** All 105 files of the installed package match the hashes in the wheel's
  `RECORD` (checked on 2026-11-27). The only file not in `RECORD` is `idtrackerai/utils/usage_analytics_state.json`,
  which idtracker.ai writes itself (see the telemetry item below). Nothing was monkey-patched: `run.sh` calls the stock
  `idtrackerai` console script.
- **Exit code 1 on success.** The console script runs `sys.exit(main())`, and `main()` returns `True` on success. So a
  successful run exits with status **1**, and a failed one with 0.
  - In the archived smoke run, `done` reads `exit=1` although the run succeeded (the log ends in `Success` and the
    trajectories exist).
  - The full-run script (`run_v2.sh`) and this `run.sh` judge success from the `Success` line in `idtrackerai.log`
    plus the presence of `session_M01/trajectories/trajectories.npy`. They record the raw status separately (full run:
    `exit=0 idtrackerai_raw_status=1`).
- **Telemetry.** On every start, idtracker.ai's CLI (`idtrackerai/utils/telemetry.py`, called from the entry-point
  wrapper) does two things in background threads:
  1. It POSTs a usage report to `https://analytics.polaviejalab.org/report_usage.php`. The report holds the local date
     and time with time zone, `platform()`, the idtrackerai version, the Python version and the full `sys.argv`.
  2. It GETs `https://pypi.org/simple/idtrackerai` to look for a newer release.

  What happened in our runs:
  - **The archived smoke run sent one usage report**, because `IDTRACKERAI_DISABLE_ANALYTICS` was not set yet. Its
    content was the command line `/workspace/envs/idtrackerai/bin/idtrackerai --load /workspace/runs/M01_idtrackerai_smoke/settings.toml /workspace/runs/M01_idtrackerai_smoke/settings_smoke.toml --output_dir /workspace/runs/M01_idtrackerai_smoke --track`,
    the platform string `Linux-3.10.0-957.el7.x86_64-x86_64-with-glibc2.35`, version 6.0.14, Python 3.11.15 and the
    date. It contained no video, image, trajectory or result. The log shows no "Error reporting usage analytics" line.
  - The full run and `run.sh` set **`IDTRACKERAI_DISABLE_ANALYTICS=1`**, and their logs show "Usage analytics reporting
    is disabled".
  - The switch also persists `false` into `usage_analytics_state.json` inside the env's site-packages. That file now
    reads `false`, written at 17:57:42 UTC when the full run started.
  - The PyPI version check has no switch and ran in every run. It is a plain GET of the public index, and idtracker.ai
    logs nothing when it finds no newer stable release.
- **idtracker.ai rewrites files inside its own new session folder.** This is normal behaviour, confined to the fresh
  output directory:
  - it re-saves `list_of_blobs.pickle` and `session.json` after each stage;
  - it compresses the identification images in place;
  - it recreates `trajectories/` and `accumulation/`.
- **Results that are not failures but matter for reading M01:**
  - idtracker.ai warned that "there are no frames where the number of blobs is equal to the number of animals".
  - There were 0 Global Fragments, so the accumulation protocol was skipped.
  - The contrastive network did not reach the silhouette target (0.774 < 0.91). The 900-frame smoke run did reach it
    (0.934).
  - The crossing solver forced 813 unidentified fragments to be crossings.
  - We did not change `CONTRASTIVE_PATIENCE` or any other hyperparameter. The defaults were kept by design.
- **Paper-prep changes relative to the archived scripts.** The tracking and conversion commands and every parameter
  are unchanged. What changed:
  - Paths: the code moved from `/workspace/methods/idtrackerai/` to `methods/M01/`, and `run.sh` finds its files
    relative to itself.
  - `run.sh` now also calls `setup.sh` when the env is missing and runs `convert.py`, which used to be a separate
    command. It also sets `YOLO_OFFLINE`/`HF_HUB_DISABLE_TELEMETRY`, and `done` records the convert status.
  - `setup.sh` adds `-c env.txt` and uses the in-directory copy of the identical override file.
  - In smoke mode `run.sh` passes `--max-frames 900` to `convert.py`, as the archived smoke conversion did (its
    statistics cover frames 4052512–4053411).
  - `draw_result.py` was removed from the tree (it is still in git history). It was a visual check only: it drew the
    overlays in `experiments/M01_idtrackerai/pics/k*.jpg` and was not part of producing the result.

## 8 Outputs

**Native** (`OUT/session_M01/`, 357 MB for the full run):

| path | content |
|---|---|
| `trajectories/trajectories.npy`, `trajectories.h5`, `trajectories_csv/` | one centroid per identity per frame |
| `preprocessing/list_of_blobs.pickle` | all blobs with contours and identities |
| `preprocessing/list_of_fragments.json`, `list_of_global_fragments.json` | fragments and global fragments |
| `session.json` | parameters, self-reported statistics, timers |
| `crossings_detector/`, `accumulation/`, `identification_images/`, `bounding_box_images/` | trained models and image stores |
| `idtrackerai.log` | idtracker.ai's own log |

**Conversion to `result.csv` (`frame_id,track_id,cx,cy,w,h`), `convert.py`:**

- **Positions:** taken from `trajectories.npy["trajectories"]`, shape (7200, 19, 2), in original pixels. idtracker.ai
  segments the full-resolution frame, and `resolution_reduction` (1 here) only affects the identification images.
  A NaN means the identity is missing in that frame, and no row is written.
- **`track_id`:** idtracker.ai's identity, 1–19.
- **`frame_id`:** 4052512 + frame index.
- **Box rule.** The blob that produced each trajectory point is looked up in `list_of_blobs.pickle`, in the same
  iteration order as idtracker.ai's own `produce_output_dict`.
  - **Single-identity blob** (`blob.final_identities == [identity]`): the blob contour's bounding box is used, with
    cx, cy = box centre, w = x1 − x0 + 1 and h = y1 − y0 + 1 (pixel-index convention, like idtracker.ai's centroids).
  - **Crossing blob** (several identities share it, and idtracker.ai placed one centroid per identity inside it): a
    **fixed 45×37 box** centred on the trajectory point. 45×37 is the approximate median v4 box, the project's rule for
    centroid-only output (`docs/agent-brief.md` §4).
  - **No matching blob found:** the same fixed box. This never happened.

Row counts (from `result_convert_stats.json`):

| box | full run (results/M01.csv) | smoke run |
|---|---|---|
| blob bounding box (single-identity blob) | **74 496** (81.2%) | 8 199 |
| fixed 45×37 box (crossing blob) | **17 245** (18.8%) | 2 258 |
| fixed box, no blob found | 0 | 0 |
| total rows | 91 741 | 10 457 |

- **Checks in `convert.py`:** every centroid found in the blobs equals the value in `trajectories.npy` (0 mismatches),
  and no identity appears in two blobs of the same frame.
- **Caveat on blob boxes:** a single-identity blob is not always a single mouse. When the crossing detector classifies
  a clump of touching mice as an "individual", idtracker.ai gives the whole clump one identity, and its bounding box
  covers the clump (example: `experiments/M01_idtrackerai/pics/k3554.jpg`, right wall). 5117 of the 74 496 blob boxes
  (6.9%) are larger than 3200 px², about twice the median v4 box. This is the method's own output, converted as is.
- **Coverage:** frames 4052512–4059711 and track_id 1–19, with no duplicate (frame_id, track_id) and no NaN.
  - Boxes per frame: 8–17, mean 12.74 (v4 has about 16.7). The original run notes put the gap down to identities
    that idtracker.ai left unassigned in crossing blobs and therefore reports as missing.
- **Coordinate self-check (not a score):** each box is matched to the nearest v4 detection with score ≥ 0.35 in the
  same frame. The median centre distance is 2.06 px, p90 15.0 px, and 82.3% of boxes are within 10 px.

**idtracker.ai's self-reported numbers.** These are idtracker.ai's own estimates, not our evaluation. They come from
`trajectories.npy`, `session.json` and `run.log`:

| quantity | full run | smoke run (900 frames) |
|---|---|---|
| estimated accuracy (idtracker.ai's own estimate) | **90.26%** | 91.67% |
| identity assignment ratio (`fraction_identified`: share of frame × identity slots with a position) | **67.06%** | 7.64% of all 7200 frames = 61.15% of the 900 tracked frames (the latter computed by `convert.py`) |
| contrastive silhouette score (target 0.91) | **0.774** (not reached) | 0.934 (reached) |
| Global Fragments | **0** | 0 |
| fragment connectivity | 1.014 | 0.907 |
| fragments (individual / crossing) | 3557 (1989 / 1568) | 393 (229 / 164) |
| blobs (crossing blobs) | 89 863 (18 160), 12.5 per frame | 10 512 (2 490), 11.7 per frame |
| frames with more blobs than animals | 0 | 0 |
| unidentified fragments forced to crossings | 813 | 61 |
| median body length | 53.9 px | 52.8 px |

## 9 Provenance

- **Result:** `results/M01.csv` = cluster `/workspace/runs/M01_idtrackerai/result.csv` (host path
  `<workdir>/runs/M01_idtrackerai/result.csv`).
  - sha256 **`86d858cfc8ff404aa52d00d6464d888fd3503b9bcbd65e607b725d302cab2a68`**, 91 741 rows plus the header.
  - The copy on the local machine (`results/M01.csv (results package)`) has the same sha256.
- **Scripts that produced it:**
  - `/workspace/methods/idtrackerai/run_v2.sh` (sha256 `45bcc3f4…`). Its tracking command and settings are those of
    this `run.sh`.
  - `/workspace/methods/idtrackerai/convert.py`, identical to `convert.py` here (sha256 `67fb0e7c…`).
  - `settings.toml` identical to the one here (sha256 `6279553f…`).
- **Native output and logs:** `/workspace/runs/M01_idtrackerai/` (`run.log`, `idtrackerai.log`, `gpu.log`, `done`,
  `result_convert_stats.json`, `session_M01/`). `trajectories.npy` sha256 `034c0d1c…`.
- **Archived smoke run:** `/workspace/runs/M01_idtrackerai_smoke/`. Script `/workspace/methods/idtrackerai/run.sh`
  (sha256 `9d547b62…`), `result.csv` sha256 `03ac3d4d…`.
- **Env build and segmentation previews:** `/workspace/runs/M01_idtrackerai_setup/` and
  `/workspace/runs/M01_idtrackerai_segprev/`.
- **Archived notes:** `experiments/M01_idtrackerai/`: `notes.md`, `outcome.json`, `logs/` (log tails, `session.json`,
  convert stats, `gpu.log`, `done`), `pics/`, `segprev_final_summary.txt`.
- **Paper-prep reproduction check (2026-11-27):** `/workspace/runs/M01_paperprep_smoke/`.
  - It ran `bash /workspace/methods/M01/run.sh /workspace/runs/M01_paperprep_smoke smoke` with `timeout 600`, on
    GPU1 under `gpu1b.lock`.
  - The card was idle of our jobs at the start: 7 596 MiB held by processes that were not ours, 0% utilisation.
  - The cluster copy `/workspace/methods/M01/` matches this directory except `run.sh`, where the repo version adds
    only the smoke `--max-frames 900` (see section 2).
  - For that check `convert.py` was rerun with `--max-frames 900` into `result_maxframes900.csv`. That file is
    byte-identical to the check's `result.csv` (sha256 `bbf60ebb…`).

  Comparison with the archived smoke run:

  | | archived smoke (2026-11-26) | paper-prep smoke (2026-11-27) |
  |---|---|---|
  | `done` | `exit=1` (raw status; the run succeeded) | `exit=0 idtrackerai_raw_status=1 convert_status=0` |
  | usage analytics | sent (switch not set) | "Usage analytics reporting is disabled"; state file untouched |
  | blobs (segmentation, deterministic) | 10 512, 11.7 per frame | 10 512, 11.7 per frame (identical) |
  | median body length | 52.77 px | 52.77 px (identical) |
  | crossing-detector prediction (individual / crossing) | 7989 / 2405 | 7743 / 2651 |
  | fragments (individual / crossing) | 393 (229 / 164) | 386 (213 / 173) |
  | Global Fragments | 0 | 0 |
  | contrastive silhouette (target 0.91) | 0.934 | 0.946 |
  | idtracker.ai estimated accuracy | 91.67% | 98.61% |
  | identity assignment ratio, 900 tracked frames | 61.15% | 64.26% |
  | unidentified fragments forced to crossings | 61 | 38 |
  | rows: blob box / fixed 45×37 / total | 8199 / 2258 / 10 457 | 8733 / 2256 / 10 989 |
  | coordinate self-check, median distance to v4 | 2.06 px | 2.03 px |
  | lock → idtracker.ai exit | 6 min 45 s | 3 min 20 s (02:05:07–02:08:27 UTC), convert 3 s |
  | GPU1 card total, before → peak | 11 911 → 13 990 MiB | 7 596 → 9 687 MiB |
  | `result.csv` sha256 | `03ac3d4d…` | `bbf60ebb…` |

  The deterministic part (segmentation) reproduces exactly. The learned parts differ, as expected without seeds (section
  5): both networks are retrained from a random initialisation on every run. So `run.sh` reproduces the procedure, not
  the exact bytes of `results/M01.csv`. The archived `result.csv` above is the file that was scored.
