# X02 — TRex 2.0.1 tracking + visual identification on the v4 detector boxes (`detect_type precomputed`)

Status: **partial**. Reading the v4 boxes and tracking ran to completion; TRex's visual identification (`auto_train`)
crashes in TRex 2.0.1 on this video, as in M02 (section 7.4). The delivered result is therefore **TRex's tracker
identities without visual identification**.

## 1. What

- Method: TRex 2.0.1 [trex2021] (Walter & Couzin, *eLife* 10:e64000, 2021, doi:10.7554/eLife.64000; key from
  `docs/references.bib`, row "TRex 2.x" of `docs/0002-candidates-research.md`).
- Experiment ID: X02 (card `exp/configs/X02.json`: TRex's tracking + visual identification with detection replaced by
  the v4 boxes, `detect_type` precomputed; control M02).
- This run: the v4 detector's boxes (score ≥ 0.35) fed to TRex as precomputed detections, TRex's tracker for 19
  individuals, and the same failed attempt at visual identification as M02; the result is the tracker output of TRex's
  `-task convert` step. Comparing X02 with M02 separates the effect of TRex's segmentation from that of its tracker.
- Same TRex version, environment and parameters as M02 except `detect_type`, `detect_precomputed_file` and
  `track_size_filter` (section 3).

## 2. Entry point

```
# inside the container `trackbench` on gpu-server (uid 1048), repository checked out anywhere in the container
bash methods/X02/run.sh OUT_DIR [N_FRAMES=7200]        # e.g. bash methods/X02/run.sh /workspace/runs/X02_rerun
```

- Steps: (1) if `/workspace/envs/trex-cu124`, `/workspace/envs/trex-nss` or the nss_wrapper passwd/group files are
  missing, `methods/_shared/trex/setup.sh cu124` builds them; (2) if `V4CSV` (default
  `/workspace/runs/trex_prep/v4_precomputed_k0-7199_s035.csv`) does not exist, `methods/_shared/trex/prep.py
  precomputed V4CSV` makes it from `/workspace/data/v4_detections_window.csv`; (3) `methods/_shared/trex/trex_run.sh
  x02 OUT N` with `SKIP_TRACK=1`, i.e. only TRex's `-task convert` call (boxes → `.pv` → tracking → export), CPU only,
  cores 48–63; `trex_run.sh` copies the CSV to `OUT/v4_precomputed.csv` (TRex writes its `.pdcache` next to it);
  (4) `methods/_shared/trex/convert.py OUT N convert OUT/result.csv`.
- This issues the same TRex command and parameters as the archived run, which was started as
  `SKIP_TRACK=1 CPUS=48-63 bash run_x02.sh /workspace/runs/X02_trex_v4det_c` (`run_x02.sh` = `exec trex_run.sh x02
  "$@"`) followed by `convert.py /workspace/runs/X02_trex_v4det_c 7200 convert`. Differences: paths are variables
  (defaults = archived values); `convert.py` writes `result.csv` instead of `result_convert.csv` (same content).
  Verified by a full rerun (section 9).
- `SKIP_TRACK=0` additionally runs the visual-identification attempt (`-task track -auto_train`, GPU1 under
  `/workspace/locks/gpu1b.lock`, `timeout 15m`); it reproduces the failure of section 7.4 and produces no result.
- Inputs: `/workspace/data/rec1_0000-0400.mp4` (frame k = frame_id 4052512 + k; TRex still reads the video for the
  image crops) and `/workspace/data/v4_detections_window.csv` (v4 detector, YOLO-pose; also used by the self-check).
- Outputs (in OUT): `result.csv`, `selfcheck_convert.json`, `convert_py.log`, `run.log`, `done`, `convert.log`
  (TRex log), `trex_params.settings`, `v4_precomputed.csv`, `convert/` (TRex native files, section 8), `track/` (empty
  unless `SKIP_TRACK=0`). `trex_run.sh` refuses an existing OUT; `convert.py` and `prep.py` refuse to overwrite.
- Overrides: `TREX_ENV`, `TREX_DIR` (default `/workspace/methods/trex`), `VIDEO`, `V4CSV`, `PY` (default
  `/workspace/envs/common3/bin/python`), `CPUS`, `SKIP_TRACK`; `trex_run.sh` also reads `TREX_HOME`, `NSS_ENV`,
  `NSS_PASSWD`, `NSS_GROUP`, `GPU_ID`, `GPU_LOCK`, `TRACK_TIMEOUT`.
- Shared files used: `methods/_shared/trex/setup.sh`, `prep.py` (`precomputed`), `trex_run.sh`, `convert.py`, and
  `check_precomputed_xy.py` (the coordinate-convention check of 7.3; not part of `run.sh`). The scene statistics behind
  the shared parameters come from `prep.py scene` (see `methods/M02/README.md`).

## 3. Configuration

Everything not listed is the TRex 2.0.1 default (read from the v2.0.1 source
`Application/src/tracker/core/default_config.cpp` and `Application/src/grabber/misc/default_config.cpp`; they agree
with https://trex.run/docs/parameters_trex.html). Machine-readable copy: `config.json`. Written by `trex_run.sh` into
`OUT/trex_params.settings` (archived copy `experiments/X02_trex_v4det/trex_params.settings`) and passed with `-s`.

| parameter | value used | TRex 2.0.1 default | why |
|---|---|---|---|
| `detect_type` | `precomputed` | none | defines X02: TRex reads the v4 boxes instead of segmenting the video |
| `detect_precomputed_file` | `OUT/v4_precomputed.csv` (copy of `V4CSV`, format below) | "" | the v4 detections |
| `track_size_filter` | **[[15,92]] cm² = [586, 3594] px²** (M02: [[4,41]]) | [] | scene parameter, **different from M02**: TRex turns every precomputed box into a filled rectangle blob, so the filter is in box-area units; [586, 3594] px² brackets the v4 box areas p1–p99 = 847–2944 px². The first X02 attempt used M02's [4,41] (upper bound 1602 px²) and lost about half of the boxes as "noise" (`X02_trex_v4det_smoke`: median 8 boxes per frame) |
| `detect_threshold` | 35 | 15 | inherited from the shared settings (M02's segmentation threshold); practically no effect here: `num_pixels == blob_width × blob_height` for 98.7 % of the exported rows of the archived run (the other 1.3 % were not investigated) |
| `track_max_individuals` | 19 | 1024 | scene parameter: 19 mice (task definition) |
| `cm_per_pixel` | 0.16 | 0 | scene parameter, an estimate: v4 keypoint nose–tail_base length p90 = 56.2 px taken as ≈ 9 cm (real arena size not recorded); only sets the units of `track_size_filter` and `track_max_speed` |
| `meta_real_width` | 163.84 | 0 | = 1024 px × 0.16 |
| `track_max_speed` | 120 cm/s = 750 px/s = 25 px/frame | 0 | scene parameter: v4 box nearest-neighbour displacement p99.5 = 17.3 px/frame |
| `track_include` | [[[45,35],[1010,35],[1010,990],[45,990]]] | [] | scene parameter: arena ROI of `docs/agent-brief.md`, pixel coordinates |
| `auto_train` | `true` in the settings file, **`-auto_train false` on the convert call that produced the result** | false | the card asks for visual identification; it crashes (7.4), and with `true` the convert step itself trains and hangs (7.5) |
| `gpu_torch_device` | `cuda` in the settings file, `-gpu_torch_device cpu` (and `CUDA_VISIBLE_DEVICES=""`) on the convert call | automatic | only visual identification uses the GPU, and only under the GPU lock |
| `app_check_for_updates` | `manually` | `none` | no network traffic (`manually` = never check automatically; `none` = "not decided", the GUI would ask) |
| `output_fields` | X/Y (WCENTROID and CENTROID), frame, missing, num_pixels, blobid, blob_x, blob_y, blob_width, blob_height, tracklet_id, visual_identification_p, time | X/Y (WCENTROID, HEAD), velocities, angles, midline, speeds … | needed for the output (blob bounds); export only |
| command line | `trex -i VIDEO -d OUT/convert -s OUT/trex_params.settings -task convert -nowindow -auto_quit -auto_train false -gpu_torch_device cpu` (+ `-video_conversion_range [0,N]` only if N < 7200) | GUI | headless batch mode |
| process environment | `YOLO_OFFLINE=1`, `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=16`, `taskset -c 48-63`, `QT_QPA_PLATFORM=offscreen`, `LD_PRELOAD=libnss_wrapper.so` with `NSS_WRAPPER_PASSWD/GROUP`, `HOME=/workspace/methods/trex/home`, `ulimit -c 0` | – | telemetry off; ≤ 16 threads; nss_wrapper needed to start TRex (7.1) |

Input selection (not a TRex parameter): v4 detections of frames 4052512–4059711 with `score ≥ 0.35` (the threshold the
v4 pipeline's own tracker uses; `docs/agent-brief.md`). No parameter was tuned against the gold standard or any score;
nothing was trained on our data.

**Precomputed CSV format** (`prep.py precomputed`): header `frame,x,y,w,h`, one row per box, `frame` = frame_id −
4052512 (0–7199), `x = cx − w/2`, `y = cy − h/2` (**top-left corner**), `w`, `h` in pixels, three decimals, sorted by
frame then x; 120,156 rows; sha256 `d50ed7d6dc10672e930273c74f8b1ba4762c7c88f2af353cfa68374b362d3bd4`. TRex 2.0.1
(`Application/src/tracker/python/PrecomuptedDetection.cpp`, `buildCache`; `match_name` in the `.h`) matches column
names by case-insensitive *substring* (`x`, `y`, `w`/`width`, `h`/`height`, `frame`; the first matching column wins), so
the file holds only these five columns (e.g. keypoint columns such as `nose_x` would also match `x`). It treats x,y as
the top-left corner when both w and h columns exist and the x column name does not contain "centroid"; otherwise as
the centre (it subtracts w/2, h/2). The convention was also checked empirically (7.3).

## 4. Environment

Identical to M02 (same environment, same TRex package); full text in `methods/M02/README.md` section 4, exact package
lists in `env.txt` (identical to `methods/M02/env.txt`). In short:

- TRex 2.0.1, official package of GitHub release v2.0.1 (published 2026-05-29, tag → commit
  `a270db9f4c4a4c902924369b575d11319a7bc510`); release asset `trex-conda-linux-64.zip` sha256
  `1f809e0432f28e59258ad86832753faabf6965970e16a24a43bab3c9c211a828`, inner package
  `trex-2.0.1-v2.0.1_ga270db9f_0.conda` sha256 `9c0a6b79d8e348811a1372d70d39aabb16cc703d2bfa15bf937969c50acb39af`,
  installed with micromamba 2.10.0-0 from a local channel plus conda-forge.
- The official env `/workspace/envs/trex` got torch 2.15.0+cu132 from the package's post-link pip step; gpu-server's driver
  550.54.14 supports CUDA ≤ 12.4 ("driver too old (found version 12040)", `torch.cuda.is_available()` False), so the
  results come from the second env **`/workspace/envs/trex-cu124`**: torch 2.6.0+cu124 / torchvision 0.21.0+cu124
  (Aliyun cu124 wheels) installed before trex, the post-link package list (ultralytics 8.4.219, timm 1.0.31,
  torchmetrics 1.9.0, scikit-learn 1.9.1, opencv-python 4.14.0.94, CLIP from codeload at commit 7ffa84b3) installed
  afterwards because the post-link `git clone` got HTTP 503.
- `/workspace/envs/trex-nss` (nss_wrapper 1.1.16), `/workspace/envs/common3` (shared; prep.py and convert.py).
- Install: `bash methods/_shared/trex/setup.sh cu124` (see M02 section 4 for the build history and caveats).

## 5. Weights / models

None downloaded. The detections come from the v4 detector's precomputed CSV (`/workspace/data/X1.pt` is not loaded by
TRex; `detect_type` is not `yolo`). Visual identification would train a per-video network (v118_3) from scratch; it
crashed in its first epoch and saved no weights. No `weights.sha256`.

## 6. Compute and time

From the archived logs (container clock, UTC, 2026-11-26), node gpu-server.

| stage | run dir | wall time | hardware |
|---|---|---|---|
| final: `-task convert` (read boxes, tracking, export), 7200 frames | `X02_trex_v4det_c` | 69 s (18:48:43–18:49:52) | CPU cores 48–63 (16), no GPU. The same cores were shared with the still-running `X02_trex_v4det_b` (CPU training, killed 18:50:45); affects only the time |
| final: `convert.py` | `X02_trex_v4det_c` | not recorded (output written 18:51) | CPU |
| smoke: `-task convert`, 900 frames (superseded size filter [4,41]) | `X02_trex_v4det_smoke` | 17 s (18:35:07–18:35:24) | CPU |
| visual identification attempt, 900 frames | `X02_trex_v4det_smoke` | lock 18:35:24, tracking done 18:35:26, then no further log output until killed 18:40:21 (rc 143) | GPU1 under `gpu1b.lock`; TRex's GPU memory not recorded (11,911 MiB of 24,576 in use by others at lock time) |
| visual identification inside convert, 7200 frames, final parameters | `X02_trex_v4det_b` | convert start 18:46:46, CPU training from 18:48:02, crash 18:49:01, killed 18:50:45 (rc 143) | CPU |
| visual identification `-task track -auto_train`, 7200 frames, final parameters | `X02_trex_v4det_b` | lock 18:50:45, training from 18:51:00, crash 18:51:32, then killed (time not recorded; log last written 18:51) | GPU1 under `gpu1b.lock`; TRex's GPU memory not recorded (10,181 MiB in use by others at lock time) |
| reproduction rerun (2026-11-27), `-task convert`, 7200 frames | `X02_paperprep_full` | 66 s (02:08:59–02:10:05) | CPU cores 48–63 |

Environment building and debugging (shared with M02): about 70 minutes (`experiments/M02_trex_official/notes.md`).

## 7. Changes and patches to the original method, and failures

No TRex file was modified. Items 7.1, 7.2, 7.5–7.8 are the same as in `methods/M02/README.md` section 7 and are only
summarised here.

1. **Startup segfault → nss_wrapper** (M02 7.1): uid 1048 has no passwd entry in the container and TRex crashes in a
   static initialiser; `LD_PRELOAD` of conda-forge nss_wrapper with a one-line passwd file
   (`trex:x:1048:1052:trex:/workspace/methods/trex/home:/bin/bash`) and group file (`trex:x:1052:`). No effect on
   behaviour.
2. **Headless**: `-nowindow -auto_quit` (no DISPLAY); `QT_QPA_PLATFORM=offscreen`.
3. **Precomputed x,y convention, verified.** Besides the source reading (section 3), a 60-frame test
   (`/workspace/runs/X02_trex_v4det_coordtest`, script version r3, official env `/workspace/envs/trex` on CPU,
   `detect_threshold = 0`, otherwise the settings of that time incl. `track_size_filter` [4,41]) exported 447 blobs;
   `check_precomputed_xy.py` on it (re-run 2026-11-27): blob top-left corner vs CSV `(x, y)` median **0.64 px** (p95
   1.06); vs `(x − w/2, y − h/2)` (the centre reading) median 27.09 px (p95 29.90); blob centre vs CSV box centre median
   0.50 px. So **x,y are the top-left corner**, as written by `prep.py`. In the full run the exported blob bounds are the
   v4 boxes at integer-pixel resolution (self-check below).
4. **Visual identification fails (TRex 2.0.1 bug, not fixed)** — same failure as M02 (full analysis in
   `methods/M02/README.md` 7.4). With the final X02 parameters (`X02_trex_v4det_b`, 7200 frames; 13,687 training /
   4,572 validation images) the evaluation at the end of epoch 0 raises, both on the CPU (inside convert) and on GPU1
   (`-task track -auto_train`):
   `ValueError: operands could not be broadcast together with shapes (682,19) (682,18)` at
   `usr/share/trex/visual_recognition_torch.py:431` (`plot_comparison_raw`), after which the process stops progressing
   (killed by hand). The shapes differ from M02's `(7,19) (7,17)` because here one identity (15) has 0 validation
   images (TRex's "weights per class" log line), so the validation one-hot target has 18 columns against 19 network
   outputs. The 900-frame smoke (`X02_trex_v4det_smoke`, superseded size filter [4,41]) did not even reach training:
   after tracking (18:35:26) its track step wrote nothing more for 5 minutes and was killed. **Consequence: the X02
   result contains TRex's tracker identities (0–18) without visual identification**; it is TRex's tracker on the v4
   boxes, not TRex's identity network.
5. `auto_train = true` in the settings file makes the convert step itself train (and hang, `X02_trex_v4det_b`), hence
   `-auto_train false` on the convert call and `SKIP_TRACK=1`.
6. **Size filter differs from M02** (section 3). The first full attempts `X02_trex_v4det` (size filter [4,41]) and
   `X02_trex_v4det_b` (training inside convert) were stopped and rerun in a new directory (`X02_trex_v4det_c`).
7. **Telemetry** (details in M02 7.6): TRex's only online call (GitHub release check, only with
   `app_check_for_updates = automatically`) is off with `manually` (final runs; the earlier coordinate test and smoke
   had the default `none`, which does not check either); `YOLO_OFFLINE=1` for ultralytics from script r8 on, and
   ultralytics was never imported in any TRex run (no Ultralytics settings directory in TRex's HOME; the fresh HOME of
   the 2026-11-27 rerun stayed empty).
8. **Left on the cluster (not deleted):** the 7 TRex core dumps in the container's `/tmp` (188,923,904 bytes, from the
   startup segfault, listed in `methods/M02/README.md` 7.8); the superseded run dirs of section 9.

## 8. Outputs

- Native TRex output (in `OUT/convert/`): `rec1_0000-0400.pv`, `.results`, `.settings`, `average_rec1_0000-0400.png`,
  and per individual `data/rec1_0000-0400_id<N>.npz`, N = 0–18 (19 files; the log announces
  `*_recognition_*.npz`, but none were written). TRex exported 7198
  frames (`convert.log`: "Exporting all frames (7198)"), frames 0–7197; the last two video frames have no rows.
- Conversion (`methods/_shared/trex/convert.py`, source `convert`) to `result.csv` with columns
  `frame_id,track_id,cx,cy,w,h`:
  - `frame_id` = 4052512 + TRex `frame`;
  - `track_id` = N of the file name = TRex's tracker identity (no visual identification, 7.4);
  - **box rule:** the bounding box of the blob TRex assigned to the individual (`blob_x, blob_y, blob_width,
    blob_height`, pixels) — for X02 this is the v4 box itself at integer-pixel resolution (TRex fills the rectangle
    row by row from the CSV box); `cx = blob_x + blob_width/2`, `cy = blob_y + blob_height/2`. The 45×37 fallback for
    positions without blob bounds was used for 0 rows; TRex's `X/Y` (cm = px × `cm_per_pixel`) are used only for that
    fallback and a consistency check;
  - rows with `missing == 1` or non-finite values are not written.
- Coordinate self-check (`selfcheck_convert.json`, not a score): 117,174 rows, frames 4052512–4059709, 19 track ids;
  boxes per frame median 16 (v4 detector: 17); nearest v4 box centre (score ≥ 0.35) at median 0.5 px (p90 0.8 px,
  100 % < 10 px); weighted centroid vs box centre median 0.7 px; median box 45×38 px.

## 9. Provenance

- Archived run that produced `results/X02.csv`: `/workspace/runs/X02_trex_v4det_c` (container path), file
  `result_convert.csv`, sha256 `96298e2060712bb8553dfbb5690695cce8a88b9e6b88f0065c31c7d360c8bd88` (identical to
  `results/X02.csv`). Input CSV `/workspace/runs/trex_prep/v4_precomputed_k0-7199_s035.csv` (sha256 `d50ed7d6…3bd4`,
  identical to the run's copy `v4_precomputed.csv`). Code as run: `/workspace/methods/trex/r10/` (`trex_run.sh`,
  `run_x02.sh`, `convert.py`, `prep.py`); before the path changes the repository copies were byte-identical to r10.
- Archived notes: `experiments/X02_trex_v4det/` (`notes.md`, `outcome.json`, `trex_params.settings`, `run.log`,
  `convert_log_tail.txt`, `selfcheck_convert.json`).
- **Reproduction check (2026-11-27, passed):** the repository's `methods/X02/run.sh` and `methods/_shared/trex/` were
  copied to `/workspace/runs/X02_paperprep_full_aux/code/` and run on gpu-server as
  `TREX_HOME=…_aux/home NSS_PASSWD=…_aux/passwd V4CSV=…_aux/prep/v4_precomputed_k0-7199_s035.csv
  bash …_aux/code/methods/X02/run.sh /workspace/runs/X02_paperprep_full` (fresh HOME and passwd file only so that
  nothing existing on the cluster could be written; `V4CSV` in a new place so that `prep.py` regenerated the input).
  The regenerated precomputed CSV has the archived sha256 `d50ed7d6…3bd4`; TRex's convert took 66 s; the new
  `result.csv` is **byte-identical** to the archived `result_convert.csv` (sha256 `96298e20…8bd88`), and
  `selfcheck_convert.json` differs only in the run path. Visual identification was not rerun.
- Other X02 directories on the cluster (kept, not used for the result): `X02_trex_v4det_coordtest` (x,y convention
  test), `X02_trex_v4det_smoke` (900 frames, size filter [4,41], visual-identification attempt stalled),
  `X02_trex_v4det` (size filter [4,41], stopped during convert), `X02_trex_v4det_b` (final parameters, training inside
  convert and on GPU1, both crashed; stopped), `X02_paperprep_full` + `X02_paperprep_full_aux` (the 2026-11-27
  reproduction check). Shared with M02: `trex_prep/`, `/workspace/methods/trex/r2 … r9`, `/workspace/logs/trex_*`.
