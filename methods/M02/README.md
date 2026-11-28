# M02 — TRex 2.0.1, official pipeline (background subtraction + tracking + visual identification)

Status: **partial**. Segmentation and tracking ran to completion; TRex's visual identification (`auto_train`) crashes in
TRex 2.0.1 on this video (section 7.4). The delivered result is therefore **TRex's tracker identities without visual
identification**.

## 1. What

- Method: TRex 2.0.1 [trex2021] (Walter & Couzin, *eLife* 10:e64000, 2021, doi:10.7554/eLife.64000; key from
  `docs/references.bib`, row "TRex 2.x" of `docs/0002-candidates-research.md`; the 2.x series has no separate paper).
- Experiment ID: M02 (card `exp/configs/M02.json`: `track_max_individuals` 19, `detect_type` background_subtraction,
  `auto_train` true).
- This run: TRex's own background-subtraction segmentation of `rec1_0000-0400.mp4` (7200 frames, 1024×1024, 30 fps),
  TRex's tracker for 19 individuals, and an attempt at TRex's visual identification, which fails; the result is the
  tracker output of TRex's `-task convert` step.
- The companion experiment X02 (`methods/X02/`) runs the same TRex tracking on the v4 detector boxes instead of TRex's
  segmentation.

## 2. Entry point

```
# inside the container `trackbench` on gpu-server (uid 1048), repository checked out anywhere in the container
bash methods/M02/run.sh OUT_DIR [N_FRAMES=7200]        # e.g. bash methods/M02/run.sh /workspace/runs/M02_rerun
```

- Steps: (1) if `/workspace/envs/trex-cu124`, `/workspace/envs/trex-nss` or the nss_wrapper passwd/group files are
  missing, `methods/_shared/trex/setup.sh cu124` builds them; (2) `methods/_shared/trex/trex_run.sh m02 OUT N` with
  `SKIP_TRACK=1`, i.e. only TRex's `-task convert` call (video → `.pv` → tracking → export), CPU only, pinned to cores
  32–47; (3) `methods/_shared/trex/convert.py OUT N convert OUT/result.csv`.
- This issues the same TRex command and parameters as the archived run, which was started as
  `SKIP_TRACK=1 CPUS=32-47 bash run_m02.sh /workspace/runs/M02_trex_b` (`run_m02.sh` = `exec trex_run.sh m02 "$@"`)
  followed by `convert.py /workspace/runs/M02_trex_b 7200 convert`. The only differences: paths are variables
  (defaults = the archived values) and `convert.py` gets an explicit output name `result.csv` (the archived file is
  `result_convert.csv`; same content).
- `SKIP_TRACK=0` additionally runs the visual-identification attempt (`-task track -auto_train`, GPU1 under
  `/workspace/locks/gpu1b.lock`, `timeout 15m`); it reproduces the failure of section 7.4 and produces no result.
- Inputs: `/workspace/data/rec1_0000-0400.mp4` (frame k = frame_id 4052512 + k); `/workspace/data/v4_detections_window.csv`
  only for the coordinate self-check in `convert.py`.
- Outputs (in OUT): `result.csv`, `selfcheck_convert.json`, `convert_py.log`, `run.log`, `done`, `convert.log`
  (TRex log), `trex_params.settings`, `convert/` (TRex native files, section 8), `track/` (empty unless `SKIP_TRACK=0`).
  `trex_run.sh` refuses an existing OUT; `convert.py` refuses to overwrite.
- Overrides: `TREX_ENV`, `TREX_DIR` (TRex state dir: downloads, local channel, passwd/group, HOME; default
  `/workspace/methods/trex`), `VIDEO`, `PY` (default `/workspace/envs/common3/bin/python`), `CPUS`, `SKIP_TRACK`;
  `trex_run.sh` also reads `TREX_HOME`, `NSS_ENV`, `NSS_PASSWD`, `NSS_GROUP`, `GPU_ID`, `GPU_LOCK`, `TRACK_TIMEOUT`.
- Shared files used: `methods/_shared/trex/setup.sh`, `trex_run.sh`, `convert.py`. `prep.py scene` produced the scene
  statistics and segmentation previews from which the parameters of section 3 were chosen (output:
  `/workspace/runs/trex_prep/scene/`); it is not part of `run.sh`. `check_precomputed_xy.py` is used by X02 only.

## 3. Configuration

Everything not listed is the TRex 2.0.1 default. Defaults were read from the v2.0.1 source
(`Application/src/tracker/core/default_config.cpp`, `Application/src/grabber/misc/default_config.cpp`) and agree with
https://trex.run/docs/parameters_trex.html. Machine-readable copy: `config.json`. The parameters are written by
`trex_run.sh` into `OUT/trex_params.settings` (archived copy: `experiments/M02_trex_official/trex_params.settings`) and
passed with `-s`; TRex's own record of the non-default settings is `OUT/convert/rec1_0000-0400.settings`.

| parameter | value used | TRex 2.0.1 default | why |
|---|---|---|---|
| `track_max_individuals` | 19 | 1024 | scene parameter: 19 mice (task definition) |
| `detect_type` | `background_subtraction` | none | defines M02 (TRex's official segmentation: mean of `average_samples` = 25 frames, absolute difference; both defaults) |
| `detect_threshold` | 35 | 15 | scene parameter, chosen by eye from previews of TRex's rule at thresholds 15/25/35/50 on frames 0, 2400, 4800, 7000 (`prep.py scene`): 15 and 25 keep bedding noise and "ghosts" of mice that were in the background samples, 35 gives whole mouse bodies with little noise, 50 starts to lose mice next to dark spots (feeders). No ground truth or score was used |
| `cm_per_pixel` | 0.16 | 0 | scene parameter, an estimate: v4 keypoint nose–tail_base length p90 = 56.2 px taken as ≈ 9 cm adult body length (the real arena size is not recorded). It only sets the units of the two cm-based parameters below |
| `meta_real_width` | 163.84 | 0 | = 1024 px × 0.16, so that TRex's own derivation of `cm_per_pixel` agrees |
| `track_size_filter` | [[4,41]] cm² = [156, 1602] px² | [] | scene parameter: at threshold 35 single mice were ≈ 400–1300 px² of foreground, two touching mice ≈ 1700–2800 px²; blobs above the upper bound are treated by TRex as possibly several animals and split. (X02 uses [15,92], see `methods/X02/README.md`) |
| `track_max_speed` | 120 cm/s = 750 px/s = 25 px/frame | 0 | scene parameter: nearest-neighbour displacement of v4 boxes between frames, p99.5 = 17.3 px/frame |
| `track_include` | [[[45,35],[1010,35],[1010,990],[45,990]]] | [] | scene parameter: arena ROI of `docs/agent-brief.md` (all v4 boxes lie in x 45–1010, y 35–990), pixel coordinates |
| `auto_train` | `true` in the settings file, **`-auto_train false` on the command line of the convert call that produced the result** | false | the card asks for visual identification; it crashes (7.4), and with `true` the convert step itself starts training and hangs (7.5) |
| `gpu_torch_device` | `cuda` in the settings file, `-gpu_torch_device cpu` (and `CUDA_VISIBLE_DEVICES=""`) on the convert call | automatic | needed to run: only visual identification uses the GPU, and only under the GPU lock |
| `app_check_for_updates` | `manually` | `none` | no network traffic: `manually` = never check online automatically; `none` = "not decided yet" (the GUI would ask) |
| `output_fields` | X/Y (WCENTROID and CENTROID), frame, missing, num_pixels, blobid, blob_x, blob_y, blob_width, blob_height, tracklet_id, visual_identification_p, time | X/Y (WCENTROID, HEAD), velocities, angles, midline, speeds … (no blob bounds) | needed for the output: the blob bounds give the box of the common format. Export only; no effect on tracking |
| command line | `trex -i VIDEO -d OUT/convert -s OUT/trex_params.settings -task convert -nowindow -auto_quit -auto_train false -gpu_torch_device cpu` (+ `-video_conversion_range [0,N]` only if N < 7200) | GUI | needed to run headless (no DISPLAY); `-auto_quit` saves, exports and exits |
| process environment | `YOLO_OFFLINE=1`, `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=16`, `taskset -c 32-47`, `QT_QPA_PLATFORM=offscreen`, `LD_PRELOAD=libnss_wrapper.so` with `NSS_WRAPPER_PASSWD/GROUP`, `HOME=/workspace/methods/trex/home`, `ulimit -c 0` | – | telemetry off (7.6); cluster rule ≤ 16 threads; nss_wrapper is needed for TRex to start at all (7.1) |

No parameter was tuned against the gold standard or any score; nothing was trained on our data.

## 4. Environment

All results come from `/workspace/envs/trex-cu124`; exact package lists in `env.txt` (conda `@EXPLICIT` list with md5,
`pip freeze --all`, the nss_wrapper env and the shared `common3` env).

- **TRex 2.0.1**, the official package of GitHub release v2.0.1 (https://github.com/mooch443/trex/releases/tag/v2.0.1,
  published 2026-05-29; tag → commit `a270db9f4c4a4c902924369b575d11319a7bc510`). Release asset
  `trex-conda-linux-64.zip`: 47,137,833 bytes, sha256 `1f809e0432f28e59258ad86832753faabf6965970e16a24a43bab3c9c211a828`
  (equal to the digest GitHub publishes for the asset). It contains `trex-2.0.1-v2.0.1_ga270db9f_0.conda`:
  47,151,876 bytes, sha256 `9c0a6b79d8e348811a1372d70d39aabb16cc703d2bfa15bf937969c50acb39af`, md5
  `2e91ce1c79e3ea53718797900815b71b`. Per the setup notes the `trexing` anaconda channel had only 2.0.0 for linux-64,
  so the package was installed from a local channel `$TREX_DIR/channel` (TRex docs' local-channel route,
  `-c local -c conda-forge trex`); its `repodata.json` is written by `setup.sh` from the package's `index.json`.
- micromamba 2.10.0-0 static binary (`/workspace/envs/bin/micromamba`, sha256
  `701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd`), `MAMBA_ROOT_PREFIX=/workspace/envs/mamba-root`,
  dependencies from conda-forge (python 3.11.15, numpy 2.4.6, ffmpeg 7.1.1, icu 78.3, libstdcxx 16.2.0).
- **Why two environments.** `/workspace/envs/trex` was built exactly the official way (`micromamba create … trex`). The
  package's post-link script then pip-installs `torch>=2.0.0,<3.0.0 torchvision>=0.15.1 torchmetrics tqdm
  opencv-python>=4,<5 ultralytics>=8.3.0,<9 dill timm scikit-learn git+https://github.com/ultralytics/CLIP.git
  numpy==2.4.6` from the default index (here the Tsinghua PyPI mirror), which resolved to **torch 2.15.0+cu132** (CUDA
  13.2 build). gpu-server's driver is **550.54.14 (CUDA 12.4)**: torch reports "The NVIDIA driver on your system is too old
  (found version 12040)" and `torch.cuda.is_available()` is False (setup log `/workspace/logs/trex_setup_r2.log`,
  re-checked 2026-11-27). Its opencv-python also fails to import (`libQt5Core-9088e21b.so.5.15.19` missing). This env
  was used only for the 60-frame CPU test of the precomputed-CSV convention (X02 README).
  Therefore **`/workspace/envs/trex-cu124`** was built: conda-forge `python=3.11.15 pip numpy psutil requests git`, then
  `torch==2.6.0+cu124 torchvision==0.21.0+cu124` from `https://mirrors.aliyun.com/pytorch-wheels/cu124/`, then the same
  official trex package, so the post-link requirement `torch>=2,<3` is already met and torch 2.6.0+cu124 is kept
  (`torch.cuda.is_available()` True, RTX 3090). The post-link pip step in this env failed (`git clone` of
  ultralytics/CLIP got HTTP 503 from the cluster proxy), so the same package list was installed afterwards with CLIP
  from the codeload tarball of the commit the official env had resolved (`7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40`):
  ultralytics 8.4.219, timm 1.0.31, torchmetrics 1.9.0, scikit-learn 1.9.1, opencv-python 4.14.0.94.
- `/workspace/envs/trex-nss`: conda-forge `nss_wrapper` 1.1.16 (build h4bc722e_0) — see 7.1.
- `/workspace/envs/common3` (shared, read-only): runs `convert.py` and `prep.py` (numpy 2.2.6, pandas 2.3.3, scipy
  1.17.1); the trex-cu124 env has no pandas.
- `/workspace/envs/trex-dbg` (conda-forge gdb) was used only to read the startup core dump.
- Install command: `bash methods/_shared/trex/setup.sh cu124` inside the container (`official` builds the official env,
  `all` both). The cluster environments were built in several passes (`/workspace/logs/trex_setup*.log`, script
  versions r2–r7); `setup.sh` is the final consolidated script (cluster copy `/workspace/methods/trex/r10/setup.sh`),
  every step of which skips an existing target, so it has not been run end-to-end on a clean machine. Its unpinned
  conda-forge and post-link pip packages resolve to the newest versions at build time; to rebuild the exact environment
  use the lists in `env.txt`. Changes since r10: `TREX_DIR` variable, nss_wrapper pinned to the build the archived env
  got, uid/gid of the passwd file taken from `id` (same file content in this container).

## 5. Weights / models

None downloaded. Background subtraction has no model; YOLO/ultralytics is not used (`detect_type` is not `yolo`). TRex's
visual identification trains a network per video from scratch (`visual_identification_version` v118_3, the default,
1,514,443 trainable parameters per the log); it crashed in its first epoch (7.4) and saved no weights (the `track/`
folders of the attempts are empty). No `weights.sha256`.

## 6. Compute and time

From the archived logs (container clock, UTC, 2026-11-26). Node gpu-server, CPU cores 32–47 (16) for TRex.

| stage | run dir | wall time | hardware |
|---|---|---|---|
| final: `-task convert` (background, segmentation, tracking, export), 7200 frames | `M02_trex_b` | 70 s (18:48:43–18:49:53) | CPU, 16 cores, no GPU |
| final: `convert.py` | `M02_trex_b` | not recorded (output written 18:50) | CPU |
| smoke: `-task convert`, 900 frames | `M02_trex_smoke` | 18 s (18:35:07–18:35:25) | CPU |
| visual identification attempt, 900 frames (`-task track -auto_train`) | `M02_trex_smoke` | lock taken 18:40:21, training started 18:40:28, crash 18:40:37, no progress until killed 18:43:20 (rc 143) | GPU1 (RTX 3090) under `gpu1b.lock`; TRex's own GPU memory not recorded (GPU1 had 11,911 of 24,576 MiB in use by other jobs when the lock was taken) |
| visual identification inside the convert step, 7200 frames (auto_train=true in settings) | `M02_trex` | convert start 18:43:51, training on CPU from 18:45:09, crash 18:45:30, killed (time not recorded) | CPU |

Environment building and debugging: about 70 minutes (`experiments/M02_trex_official/notes.md`). Reproduction rerun:
M02 was not rerun (see section 9; the X02 rerun of the same script reproduced its result byte for byte).

## 7. Changes and patches to the original method, and failures

No TRex file was modified; TRex 2.0.1 runs as shipped. Everything below is environment or invocation.

1. **Startup segfault: missing passwd entry → nss_wrapper.** Every `trex` call, even `trex -h`, crashed with SIGSEGV in
   `__static_initialization_and_destruction_0` before `main` (gdb on the core dump: `/workspace/logs/trex_gdb_core2.log`).
   The container user uid 1048 has no `/etc/passwd` entry (`getent passwd 1048` fails); the subagent's diagnosis is
   that TRex's static initialisation dereferences `getpwuid(getuid())->pw_dir` (the register-level detail is not in
   an archived log). Fix without touching the system: conda-forge `nss_wrapper` in `/workspace/envs/trex-nss`,
   `LD_PRELOAD=…/libnss_wrapper.so` with `NSS_WRAPPER_PASSWD=$TREX_DIR/passwd`
   (`trex:x:1048:1052:trex:/workspace/methods/trex/home:/bin/bash`) and `NSS_WRAPPER_GROUP=$TREX_DIR/group`
   (`trex:x:1052:`). With it TRex starts. Effect on behaviour: none (only the home-directory lookup).
2. **Headless.** Without `-nowindow` TRex aborts ("Glfw Error 65550: X11: The DISPLAY environment variable is missing",
   "Cannot initialize GLFW"); all calls use `-nowindow -auto_quit`.
3. **No GPU in the official env** → second env with torch 2.6.0+cu124 (section 4). The delivered result does not use
   the GPU at all.
4. **Visual identification fails (TRex 2.0.1 bug, not fixed).** `auto_train` starts (log: PyTorch 2.6.0+cu124, CUDA
   device NVIDIA GeForce RTX 3090; network v118_3; 900 frames: 2188 training / 719 validation images; 7200 frames:
   6804 / 2258), runs epoch 0, and the evaluation at the end of epoch 0 raises
   `ValueError: operands could not be broadcast together with shapes (7,19) (7,17)` in
   `usr/share/trex/visual_recognition_torch.py:431` (`plot_comparison_raw`: `np.abs(y - should).sum(axis=1)`; called
   from `evaluate` l.512 ← `on_epoch_end` l.657 ← `train` l.1243 ← `start_learning` l.1481). Afterwards the process
   neither progresses nor exits (killed by hand). Same error and shapes in the **900-frame smoke** on GPU
   (`/workspace/runs/M02_trex_smoke/track.log`, excerpt `experiments/M02_trex_official/autotrain_crash_smoke_excerpt.txt`)
   and in the **7200-frame** run on CPU (`/workspace/runs/M02_trex/convert.log`, excerpt `autotrain_crash_7200f_excerpt.txt`).
   Cause, from the shipped source (sha256 of the file `8661b66c0ffb7f693430f6ca6a1cd1d871fec47ffb8d2345a44ddb6431c27d8a`):
   the validation labels are one-hot encoded by an encoder fitted on the validation labels themselves (l.1351; TRex's own
   `OneHotEncoder`, l.133–152: categories = `np.unique(y)`), so the target has one column per identity *present in the validation set*,
   while the network outputs all 19 classes. TRex's logged per-class validation counts ("weights per class") show two
   identities with 0 validation images (900 frames: identities 7 and 9; 7200 frames: 2 and 17), i.e. 17 columns
   against 19 outputs. Fixing it needs a change to TRex's Python file, which was not done (budget; and it would no
   longer be the official method). **Consequence: the M02 result contains TRex's tracker identities (0–18) without
   visual identification.** TRex's epoch-0 validation numbers in the logs are a single epoch and say nothing about the
   identity quality.
5. **`auto_train = true` in the settings file also triggers training inside `-task convert`** (on the CPU, ending in the
   same hang: run `M02_trex`). The final run therefore passes `-auto_train false` to the convert call; the separate
   `-task track -auto_train` step is skipped (`SKIP_TRACK=1`).
6. **Telemetry.** TRex's only online function is the update check (`CheckUpdates.cpp`, GET
   `https://api.github.com/repos/mooch443/trex/releases`), which runs only with `app_check_for_updates = automatically`
   (weekly). The 7200-frame runs (script r8 onwards, incl. the final runs) set `manually`; the earlier coordinate test
   and smoke runs (r3, r7) had the default `none`, under which TRex does not check either (it would only ask in the
   GUI). ultralytics is installed in the env (TRex's YOLO backend) and sends analytics unless disabled;
   `YOLO_OFFLINE=1` is exported from script r8 on (not in r3/r7). No Ultralytics settings directory exists in TRex's
   HOME, i.e. ultralytics was never imported in any TRex run (background subtraction and precomputed detection do not
   use YOLO; the post-link YOLO self-tests failed on import before any prediction). Network use was downloads only
   (GitHub release, conda-forge, Tsinghua PyPI, Aliyun torch wheels, codeload).
7. `trex -v` (version print at the start of `run.log`) aborts in TRex 2.0.1 and is logged as "Aborted"; harmless, kept
   because it is part of the archived command sequence.
8. **Left on the cluster (not deleted, cluster rule):** 7 core dumps in the container's `/tmp` (container layer, not the
   work directory), all from the startup segfault of 7.1 on 2026-11-26 17:56–17:57 UTC before `ulimit -c 0` was added:
   `core.27328`, `core.28178`, `core.28646`, `core.28655`, `core.28664`, `core.29020` (trex, 30,912,512 bytes each) and
   `core.29017` (TRex's `pvinfo`, 3,448,832 bytes); 188,923,904 bytes in total. (An earlier version of this README said
   3; `experiments/LOG.md` has the correct count.) Superseded run dirs and script versions are listed in section 9.

## 8. Outputs

- Native TRex output (in `OUT/convert/`): `rec1_0000-0400.pv` (segmented video), `.results`, `.settings`,
  `average_rec1_0000-0400.png` (background), and per individual `data/rec1_0000-0400_id<N>.npz`, N = 0–18 (19 files; the
  log announces `*_recognition_*.npz`, but none were written). TRex exported 7198 frames (`convert.log`: "Exporting
  all frames (7198)"), frames 0–7197; the last two video frames have no rows.
- Conversion (`methods/_shared/trex/convert.py`, source `convert`) to `result.csv` with columns
  `frame_id,track_id,cx,cy,w,h`:
  - `frame_id` = 4052512 + TRex `frame` (0-based video frame index);
  - `track_id` = N of the file name = TRex's tracker identity (no visual identification, 7.4);
  - **box rule:** the bounding box of the blob TRex assigned to the individual in that frame (`blob_x, blob_y,
    blob_width, blob_height`, pixels) — for M02 the thresholded foreground pixels of the mouse; `cx = blob_x +
    blob_width/2`, `cy = blob_y + blob_height/2`. A fixed 45×37 box around the weighted centroid would be used where a
    position has no blob bounds: 0 rows. TRex's `X/Y` are in cm (= px × `cm_per_pixel` − `output_origin`, origin 0) and
    are only used for that fallback and a consistency check;
  - rows with `missing == 1` or non-finite values are not written.
- Coordinate self-check (`selfcheck_convert.json`, not a score): 93,338 rows, frames 4052512–4059709, 19 track ids;
  boxes per frame median 13 (v4 detector: 17); nearest v4 box centre (score ≥ 0.35) at median 2.5 px; weighted centroid
  vs box centre median 1.6 px; median box 36×35 px.

## 9. Provenance

- Archived run that produced `results/M02.csv`: `/workspace/runs/M02_trex_b` (container path), file
  `result_convert.csv`, sha256 `a315e7048afb4a205a9ed79ea1d08280e2900e2c9da4ee3856dc76dc10a88e60` (identical to
  `results/M02.csv`). Code as run: `/workspace/methods/trex/r10/` (`trex_run.sh`, `run_m02.sh`, `convert.py`; before the
  path changes of section 2 the repository copies were byte-identical to r10).
- Archived notes: `experiments/M02_trex_official/` (`notes.md`, `outcome.json`, `trex_params.settings`, `run.log`,
  `convert_log_tail.txt`, `selfcheck_convert.json`, the two crash excerpts).
- Other TRex directories on the cluster (kept, not used for the result): `M02_trex_smoke` (900-frame smoke incl. the GPU
  visual-identification attempt), `M02_trex` (7200 frames, training started inside convert and hung; no result),
  `trex_prep/` (scene statistics, previews); script versions `/workspace/methods/trex/r2 … r9` and the first
  `setup.sh`; logs `/workspace/logs/trex_*`.
- Reproduction check: not run for M02. For X02 the same `trex_run.sh` was rerun from this repository on 2026-11-27 and
  gave a byte-identical `result.csv` (`methods/X02/README.md`, section 9).
