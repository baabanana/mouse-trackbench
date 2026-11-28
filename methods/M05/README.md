# M05 — SAM 2.1 (hiera_large), v4 boxes as prompts on frame 0 only, then pure propagation

## 1 What

- Method: SAM 2.1 video predictor (`SAM2VideoPredictor`), promptable video object segmentation.
  Paper: Ravi et al., "SAM 2: Segment Anything in Images and Videos", ICLR 2025 (reference key in
  `docs/0002-candidates-research.md`: "SAM 2, ICLR 2025"; arXiv 2408.00714). Code: <https://github.com/facebookresearch/sam2>, Apache-2.0.
- Experiment ID: **M05** (`sam21_v4prompt`, card `exp/configs/M05.json`).
- This run: the official SAM 2.1 hiera_large model gets **one prompt per mouse on video frame 0 only** — the 16 v4
  detections of score ≥ 0.35 on that frame, as boxes — and then propagates forward over all 7200 frames (0:00–4:00)
  with no further input. No training, no tuning on our data.

## 2 Entry point

`run.sh` (this directory) is the single entry point. It runs **inside the container `trackbench`** on gpu-server
(container layout: `data/README.md`; `/workspace` = host `<workdir>`):

```bash
# <code> = a copy of this directory inside the container. Long runs go to the background:
docker exec -d trackbench bash -c 'bash <code>/run.sh /workspace/runs/<new_dir>/full7200 7200 stream'
#   bash run.sh <out_dir> [N_FRAMES=7200] [MODE=stream|official]
# the reference for the equivalence check (Section 7.2) and the check itself:
docker exec -d trackbench bash -c 'bash <code>/run.sh /workspace/runs/<new_dir>/ref300_official 300 official'
docker exec trackbench /workspace/envs/sam2/bin/python -I <code>/check_equiv.py \
    /workspace/runs/<new_dir>/full7200 /workspace/runs/<new_dir>/ref300_official 300 /workspace/runs/<new_dir>/equiv.json
```

What `run.sh` does:

0. If `$SAM2_ENV`, the sam2 source or the checkpoint is missing, it runs `setup.sh` (CPU + network, Section 4).
   It then checks the checkpoint sha256 against `weights.sha256`.
1. Decodes the video once to JPEGs `$FRAMES/00000.jpg … 07199.jpg` with the official recipe
   (`ffmpeg -q:v 2 -start_number 0 '%05d.jpg'`, plus `-fps_mode passthrough -threads 16`), using the static
   ffmpeg n9.0.2 of `imageio-ffmpeg==0.8.1` from the shared env `/workspace/envs/ffmpeg`. Asserts exactly 7200 frames,
   writes `$FRAMES.done`, never rewrites an existing frame dir. (`official` mode hard-links the first N JPEGs into
   `${FRAMES}_first<N>/`, because the official loader reads every JPEG of a folder.)
2. `run.py` on the GPU, under `flock $GPU_LOCK` with `CUDA_VISIBLE_DEVICES=$GPU_ID` (archived run: GPU0,
   `/workspace/locks/gpu0b.lock`); a sampler logs whole-card memory every 15 s to `<out>/gpu_mem.log`.
3. `convert.py` (CPU, `stream` mode only): masks → `<out>/result.csv` + coordinate self-check.

Inputs: `/workspace/data/rec1_0000-0400_copy.mp4` (original HEVC packets concatenated without re-encoding, 7200 frames,
1024×1024; frame k = frame_id 4052512 + k) and `/workspace/data/v4_detections_window.csv` (only the frame-0 rows with
score ≥ 0.35 are used). Overridable variables (defaults = the archived layout): `WS`, `VIDEO`, `DETS`, `SAM2_ENV`
(`/workspace/envs/sam2`), `SAM2_HOME` (`/workspace/methods/sam2`, holds `src/` and `checkpoints/`), `FF_ENV`, `FRAMES`
(`/workspace/runs/M05_sam21/frames`), `GPU_ID` (0), `GPU_LOCK`. Threads: `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=16`.
Every output file is created new; the scripts refuse to overwrite.

Files here: `run.sh` (entry point), `setup.sh` (env + source + checkpoint), `run.py` (SAM 2.1 inference, memory
handling), `convert.py` (masks → CSV, self-check; also imported by `check_equiv.py`), `check_equiv.py` (mask-by-mask
comparison of two runs), `equiv/` (the three archived comparison results + the 2026-11-27 reproduction check), `config.json`, `env.txt`,
`weights.sha256`, `no-gui-opencv.overrides.txt` (used by `setup.sh`). Nothing is shared with other IDs.

## 3 Configuration

Everything not listed is the SAM 2.1 default. Machine-readable: `config.json`.

| parameter | value used | method default | why |
|---|---|---|---|
| prompts | frame 0 only; the 16 v4 boxes with score ≥ 0.35, one `obj_id` each (0..15 by `detection_id`), `add_new_points_or_box(state, frame_idx=0, obj_id=i, box=[x1,y1,x2,y2])`; nothing added later | — (user prompts) | experiment design |
| model | `sam2.1_hiera_large.pt` + `configs/sam2.1/sam2.1_hiera_l.yaml` | — (the official README example uses exactly this pair) | largest SAM 2.1 model |
| frame loading | on demand, one frame held (Section 7.1) | eager, all frames in one float32 tensor | needed to run (90.6 GB) |
| non-conditioning outputs kept | last 17 frames per object (Section 7.1) | all frames | needed to run (≈ 90 GB) |
| hole-filling post-processing | skipped (no `sam2._C`) | applied if `sam2._C` is built | needed to run (no nvcc); Section 7.3 |
| frames | 7200 (0:00–4:00) | whole video | scoring window |
| lost rule / box rule | mask area < 100 px² = lost; box = largest 8-connected component | — | conversion rule (ours), Section 8 |

The 16 prompts (`<out>/prompts.csv`; box = v4 `cx ± w/2, cy ± h/2`, pixel coordinates of the 1024×1024 frame):

| obj_id | detection_id | score | x1 | y1 | x2 | y2 |
|---|---|---|---|---|---|---|
| 0 | 0 | 0.756 | 522.0 | 168.9 | 558.0 | 204.6 |
| 1 | 1 | 0.753 | 345.0 | 203.4 | 386.5 | 255.6 |
| 2 | 2 | 0.753 | 102.6 | 371.1 | 141.4 | 400.9 |
| 3 | 3 | 0.743 | 562.3 | 514.5 | 609.8 | 545.5 |
| 4 | 4 | 0.743 | 926.5 | 533.8 | 960.5 | 580.3 |
| 5 | 5 | 0.742 | 119.5 | 743.8 | 154.7 | 808.3 |
| 6 | 6 | 0.742 | 599.8 | 912.5 | 642.3 | 949.5 |
| 7 | 7 | 0.737 | 482.0 | 379.0 | 520.5 | 419.0 |
| 8 | 8 | 0.736 | 66.2 | 394.0 | 110.3 | 419.0 |
| 9 | 9 | 0.734 | 918.0 | 429.4 | 960.0 | 474.6 |
| 10 | 10 | 0.733 | 928.0 | 484.0 | 963.0 | 534.5 |
| 11 | 11 | 0.733 | 562.0 | 539.0 | 603.0 | 597.0 |
| 12 | 12 | 0.723 | 246.1 | 907.3 | 304.9 | 940.8 |
| 13 | 13 | 0.714 | 632.5 | 920.8 | 684.5 | 949.3 |
| 14 | 14 | 0.711 | 932.3 | 600.0 | 985.8 | 626.0 |
| 15 | 15 | 0.707 | 689.3 | 913.5 | 746.8 | 939.5 |

(Values rounded to 3 / 1 decimals here; the exact floats are in `prompts.csv`.) The cage holds 19 mice; **3 have no
v4 box of score ≥ 0.35 on frame 0** (inside wall holes / the house, or overlapping another mouse) and are therefore
**never tracked** in this setting. The method can never output more than 16 tracks.

Default predictor settings kept: `build_sam2_video_predictor(cfg, ckpt)` with `apply_postprocessing=True`,
`vos_optimized=False` (so: dynamic multimask via stability 0.05/0.98, `binarize_mask_from_pts_for_mem_enc=true`,
`fill_hole_area=8`); `num_maskmem=7`, `max_obj_ptrs_in_encoder=16`, `memory_temporal_stride_for_eval=1`,
`use_obj_ptrs_in_encoder=true`, `only_obj_ptrs_in_the_past_for_eval=true`, `non_overlap_masks=false`,
`max_cond_frames_in_attn=-1`, `clear_non_cond_mem_around_input=false`, image size 1024 (our frames are 1024×1024,
so no resize); `init_state(..., offload_video_to_cpu=False, offload_state_to_cpu=False)` (official defaults);
`torch.inference_mode()` + `torch.autocast("cuda", dtype=torch.bfloat16)` (README example) and TF32 matmul/cuDNN
on Ampere (official video notebook); mask = official video-resolution logits > 0. The values above are also
recorded by the run in `<out>/params.json`.

## 4 Environment

- gpu-server, container `trackbench` (uid 1048, no root, no nvcc), NVIDIA driver 550.54.14 (CUDA ≤ 12.4).
- Env `/workspace/envs/sam2`: uv venv, CPython 3.11.15, `torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`
  (aliyun mirror), `numpy==2.2.6`, `hydra-core==1.3.8`, `opencv-python-headless==5.1.0.95`, `pandas==3.1.1`,
  `pillow==13.0.0`. Full list: **`env.txt`** (`uv pip freeze`, read from the cluster on 2026-11-27; byte-identical to
  the freeze `setup.sh` wrote when it built the env on 2026-11-26).
- sam2: facebookresearch/sam2 commit **`2b90b9f5ceec907a1c18123530e92e794ad901a4`** (2024-12-16, #495; still the
  HEAD of `main` on 2026-11-27), from `https://codeload.github.com/facebookresearch/sam2/tar.gz/2b90b9f5ceec907a1c18123530e92e794ad901a4`,
  55 645 345 bytes, sha256 `1f2fbfad3ffa38110368abac76c6ef9df9c282a66d5c2807bc94abf4d2fb30f8` (same on the local machine
  and on the cluster). Cluster copy: `/workspace/methods/sam2/src/sam2-2b90b9f5…/` (+ the `.tar.gz`).
- Install (`setup.sh`, log `/workspace/methods/sam2/setup_v1.log`, 2026-11-26 17:39:56–17:45:28Z):
  ```bash
  uv venv $E --python 3.11
  uv pip install --python $E/bin/python torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
      -f https://mirrors.aliyun.com/pytorch-wheels/cu124/ -i https://pypi.tuna.tsinghua.edu.cn/simple
  uv pip install --python $E/bin/python -i https://pypi.tuna.tsinghua.edu.cn/simple \
      --override no-gui-opencv.overrides.txt <torch pins as above> setuptools wheel "numpy<2.3" pandas opencv-python-headless
  cd src/sam2-2b90b9f5… && SAM2_BUILD_CUDA=0 uv pip install --python $E/bin/python <indexes, torch pins> --no-build-isolation -e .
  ```
  → `sam-2==1.0` (editable). **`SAM2_BUILD_CUDA=0`: the optional CUDA extension `sam2._C` is not built**
  (`setup.py` documents this switch); `import sam2._C` fails with `ModuleNotFoundError` (recorded in `params.json`).
  `--no-build-isolation` so that the build does not pull a second torch. The override file keeps the GUI opencv
  wheels (need libGL) out.
- The repo copy of `setup.sh` differs from the one that ran (`/workspace/methods/sam2/code_v1/setup.sh`) only in:
  paths as variables (same defaults), the override file read from this directory (same two lines as the shared
  `/workspace/envs/no-gui-opencv.overrides.txt` used then, same sha256), every install constrained to `env.txt`
  (`-c`, so a later rerun gets the same versions; a `uv pip install --dry-run` of the constrained commands against
  the existing env reports "Would make no changes"), `--python 3.11.15` instead of `3.11`, and a hard stop on a
  tarball sha256 mismatch. A fresh env built by it has not been tested.

## 5 Weights / models

| file | source | size | sha256 |
|---|---|---|---|
| `sam2.1_hiera_large.pt` | `https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt` (official, as in `checkpoints/download_ckpts.sh`) | 898 083 611 bytes | `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` |

Downloaded directly (not via Hugging Face); size and sha256 match the LFS record of `facebook/sam2.1-hiera-large`
read from hf-mirror.com. Cluster path `/workspace/methods/sam2/checkpoints/sam2.1_hiera_large.pt` (the `.part` file
next to it is a hard link to the same inode, left in place because nothing is deleted on the cluster). Not trained
or fine-tuned here. `weights.sha256` holds the line; `run.sh` checks it before every run.

## 6 Compute and time

All on gpu-server GPU0 (RTX 3090, 24 GB), lock `gpu0b.lock`, on 2026-11-26 (UTC; from `run.log`, `stats.json`,
`gpu_mem.log` of each run). A resident process of another user held 3643 MiB on GPU0 throughout.

| stage | wall time | resources |
|---|---|---|
| `setup.sh` (env, source, 898 MB checkpoint) | 5 min 32 s (17:39:56–17:45:28) | CPU, network |
| JPEG decode, 7200 frames (once, 874 MB) | 12 s (17:46:28–17:46:40) | CPU, 16 threads |
| smoke, 900 frames (`smoke900`) | init_state 0.8 s, 16 box prompts 0.5 s, propagation 341.1 s = **2.64 fps**; lock 17:46:40–17:52:29; convert 18 s | GPU peak allocated 2.20 GB / reserved 2.60 GB (whole card 3643 → 6446 MiB); peak RSS 2.29 GB |
| **full, 7200 frames (`full7200`)** | init_state 0.2 s, prompts 0.2 s, propagation **3966 s (66 min), 1.82 fps average**; lock 17:52:44–18:58:55; convert 2 min 14 s (18:58:55–19:01:09) | GPU peak allocated **2.20 GB / reserved 2.60 GB**, the same as the smoke (does not grow with video length); peak RSS **2.29 GB**; ≤ 17 stored non-conditioning frames per object |
| official reference, 300 frames (`ref300_official`) | init_state 5.9 s (eager load of 300 frames), propagation 110.9 s = 2.70 fps; lock 18:59:03–19:01:08 | GPU peak allocated 1.98 GB / reserved 2.38 GB; RSS 4.8 GB after `init_state`, peak 8.32 GB (frames and state on CPU) |

Speed: per-100-frame rates of the full run (`experiments/M05_sam21_v4prompt/full7200/prop_progress.txt`) range
1.26–2.70 fps; 2.64 fps is the rate with GPU0 otherwise idle (smoke run, and the first and last parts of the full
run). In the slower stretches the other GPU0 slot ran a SLEAP training and other users' processes (whole-card reading
up to 14 263 MiB; `notes.md`). Per frame: one Hiera-L image encoding, then memory attention + mask decoding + memory
encoding for each of the 16 objects separately (the 2024-12 `SAM2VideoPredictor` runs objects independently), so
the cost grows roughly linearly with the number of objects. The ref300 run waited 71 min for the lock because it was
queued behind the full run (our own queueing).

## 7 Changes and patches to the original method, and failures

**No line of sam2's source was edited.** Both measures below are applied from the outside in `run.py`
(`--mode stream`); `--mode official` runs the completely unmodified official pipeline.

### 7.1 Long-video memory handling

Unmodified, the official pipeline cannot hold 7200 frames:

- `SAM2VideoPredictor.init_state` (`sam2/sam2_video_predictor.py:42`, call at `:51`) calls `load_video_frames`
  (imported into the module at `:16`), which for a JPEG folder runs `load_video_frames_from_jpg_images`
  (`sam2/utils/misc.py:213`): it allocates `torch.zeros(num_frames, 3, image_size, image_size, float32)` (`:267`)
  and loads every frame — 7200 × 3 × 1024 × 1024 × 4 B = 90.6 GB. The frames are only ever read in
  `_get_image_feature` (`sam2_video_predictor.py:713`, `inference_state["images"][frame_idx]`).
- `propagate_in_video` stores every frame's output of every object in
  `output_dict_per_obj[obj]["non_cond_frame_outputs"][frame_idx]` (`sam2_video_predictor.py:614`) and never
  drops it; per object and frame that is a bf16 64×64×64 memory feature + a float32 256×256 low-res mask
  (≈ 0.79 MB; `_run_single_frame_inference`, `:737`), i.e. ≈ 90 GB for 16 objects × 7200 frames.

What `run.py` does instead (code identical to the copy that produced the result, see Section 9):

1. **Frames loaded on demand.** `class LazyJPEGFrames` (`run.py:81`) is a sequence over the 7200 JPEG paths
   (same file filter and numeric sort as the official loader, `frame_paths()`); `__getitem__` computes exactly what
   the eager official loader computes for that frame — sam2's own `_load_img_as_tensor` (imported, PIL → RGB →
   resize to 1024 → /255), `.to(float32)`, move to the GPU, `-= mean`, `/= std` with the official defaults
   (0.485, 0.456, 0.406) / (0.229, 0.224, 0.225) in float32 — and keeps only the most recent frame. It is installed
   by replacing the module attribute `sam2.sam2_video_predictor.load_video_frames` with `_lazy_loader`
   (`run.py:201–206`) right before `predictor.init_state(frames_dir, offload_video_to_cpu=False,
   offload_state_to_cpu=False)` (`run.py:207`). Every frame is read once (`stats.json`: `lazy_frame_loads` 7200).
2. **Outputs outside the memory window dropped.** In the loop over `predictor.propagate_in_video(state)`, after
   frame t has been yielded (and before the generator computes t + 1), every object's `non_cond_frame_outputs`
   entries with frame index < t − 17 + 1 are deleted (`run.py:261–266`). Justification
   (`sam2/modeling/sam2_base.py::_prepare_memory_conditioned_features`, `:497`; forward tracking,
   `memory_temporal_stride_for_eval = 1`): tracking frame t + 1 reads non-conditioning outputs only of frames
   t + 1 − k, k = 1..6 for mask memories (`num_maskmem − 1`, loop `:539–563`) and k = 1..15 for object pointers
   (`max_obj_ptrs_in_encoder − 1`, loop `:612–617`). `run.py:167–170` computes keep = max(6, 15) + 2 (margin) = 17
   from the loaded model and asserts stride 1 and `only_obj_ptrs_in_the_past_for_eval`. The conditioning frame 0
   lives in `cond_frame_outputs` and is never dropped; `frames_tracked_per_obj` (a tiny dict per frame) is left
   alone; `cached_features` holds one frame in the official code already.

Effect: GPU memory 2.6 GB reserved and host RSS 2.3 GB, flat over 7200 frames; no segmentation of the video, no
re-prompting.

### 7.2 Equivalence check (kept: `check_equiv.py`, results in `equiv/`)

`check_equiv.py <run_a> <run_b> <n_frames> <out.json>` compares, for every (frame, obj_id) of the first n frames,
the stored masks of two runs: present in both, bit-identical, IoU. Reference `ref300_official`: the same JPEGs
(first 300 hard-linked), the official eager loader, nothing dropped, and `offload_video_to_cpu =
offload_state_to_cpu = True` so that the clip fits (these two switches only change where tensors are stored).

| comparison | frames | masks in both | bit-identical | only in one run |
|---|---|---|---|---|
| `smoke900` vs `ref300_official` | 0–299 | 4800 | **4800** | 0 / 0 |
| `full7200` vs `ref300_official` | 0–299 | 4800 | **4800** | 0 / 0 |
| `full7200` vs `smoke900` | 0–899 | 14 400 | **14 400** | 0 / 0 |

IoU min = 1.0 in all three. So the memory handling does not change SAM 2.1's output (checked on the first 300
frames against the unmodified pipeline; the full run reproduces the 900-frame run bit for bit).

### 7.3 Other deviations and failures

- `sam2._C` not built → the official post-processing `fill_holes_in_mask_scores` (fill background holes ≤ 8 px in
  the 256×256 low-res logits) raises internally; sam2 catches it, warns once ("Skipping the post-processing step
  … doesn't affect the results in most cases") and returns the mask unchanged. It runs in
  `_run_single_frame_inference` after `track_step`, i.e. after the memory encoder, so it does not enter the
  tracking memory; it only affects the output mask (unfilled holes of ≤ 8 low-res pixels inside a mask change
  neither the outer contour nor the bounding box of the component). The same applies to the reference run, so the
  equivalence check is unaffected.
- No crash, no OOM, no restart. tqdm progress bars are written into `run.log` (view with `tr '\r' '\n'`).
- Code versions on the cluster: `/workspace/methods/sam2/code_v1/` **produced every archived run**;
  `code_v2/` = code_v1 + `export YOLO_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1` in `run.sh` (added after the runs;
  no effect, the env has neither ultralytics nor huggingface_hub) + README. `run.py`, `convert.py`,
  `check_equiv.py` are byte-identical in code_v1, code_v2 and this directory. This `run.sh` = code_v1's commands and
  parameters + path variables, step 0 (setup if missing, checkpoint sha256 check), the telemetry exports.
- Behaviour of the method (descriptive, not a score): **masks never go empty** — all 16 × 7200 = 115 200 masks are
  non-empty and none is below 100 px², so SAM 2.1 never reports a mouse as lost. When a mouse is occluded, enters
  a wall hole or the house, or touches another mouse, its mask **drifts onto a neighbour** and several obj_ids end up
  on the same mouse: per 30-s block the mean number of distinct targets (track boxes linked by IoU > 0.5) is 14.1 in
  0–30 s and 9.3–10.7 in every later block (range 8–12); every one of the 16 ids has merged with another track
  (≥ 30 consecutive frames at IoU > 0.5) by frame 5461 (182 s), the first ones (ids 6 and 13) at frame 174 (5.8 s)
  (`experiments/M05_sam21_v4prompt/collapse_stats.json`).
  A track whose mouse is gone keeps a box on another mouse, it does not disappear. 2997 masks (2.6 %) are split into
  several pieces (1205 with a second piece ≥ 100 px²).
- Telemetry: none. sam2 contains no telemetry or analytics code (grep for `telemetry|analytics|urlopen|requests.post`
  in `sam2/` finds nothing); the running `run.py` had no TCP/UDP socket (`notes.md`). Network use is limited to the
  downloads in `setup.sh` (PyPI mirror, aliyun torch wheels, codeload.github.com, hf-mirror.com metadata,
  dl.fbaipublicfiles.com). `run.sh` sets `YOLO_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1` anyway.

## 8 Outputs

Native output of `run.py` in `<out>/`: `prompts.csv`, `params.json` (versions, model settings, keep = 17),
`masks/chunk_XXXXX.npz` (one per 300 frames: every non-empty mask as the bit-packed crop of its bounding box with
`frame_idx, obj_id, x0, y0, w, h, area`), `stats.json` (timings, fps, peak GPU / host memory), plus `run.log`,
`done`, `gpu_mem.log`.

`convert.py` → `<out>/result.csv` with `frame_id,track_id,cx,cy,w,h`:

- mask = official output at video resolution (1024×1024), logit > 0;
- **mask area (all pixels) < 100 px² → lost, no row** (never happened in this run);
- **box = bounding box of the largest 8-connected component** of the mask (`cv2.connectedComponentsWithStats`);
  pixel i covers [i, i + 1), so cx = x0 + w/2 and w = number of columns; original pixel coordinates, no scaling;
  written with one decimal;
- `track_id` = `obj_id` (= prompt index, `prompts.csv`); `frame_id` = 4052512 + frame index; no `mouse_id`.

Also written: `selfcheck.json` (coordinate self-check: every result box paired with the nearest v4 box of score
≥ 0.35 in the same frame; full run: median pair distance 2.06 px → coordinates and frame numbers are consistent;
exactly 16 boxes in every frame) and `convert_stats.json` (component counts, mask area distribution, per-30-s counts).

## 9 Provenance

- Result: `/workspace/runs/M05_sam21/full7200/result.csv` (gpu-server; `/workspace/runs/M05_sam21/result.csv` is a hard
  link to it), 115 200 rows (16 tracks × 7200 frames), sha256
  **`262ed822c85153f8b498be09a11588ae8f344349b5eea3595ffedf02e5072501`** (the local machine's
  `results/M05.csv (results package)` has the same sha256).
- Produced by `bash /workspace/methods/sam2/code_v1/run.sh /workspace/runs/M05_sam21/full7200 7200 stream`
  (`run.log` header `code=/workspace/methods/sam2/code_v1`, `params.json` argv), 2026-11-26 17:48–19:01Z.
  sha256 of the code that ran (`/workspace/methods/sam2/code_v1/`):

  | file | sha256 | in this directory |
  |---|---|---|
  | `run.py` | `ae3573a4bb23cfa25f275ed81eda29780e6b5849b4a6e14890309e555090c76b` | identical |
  | `convert.py` | `2409096e31344ba6f72236fcd18f37f819584565dc8c3284131a979b51300dfc` | identical |
  | `check_equiv.py` | `e99d4e7a23bd268898064c088daae9055dd88bd592a84358b36972eb9c1e8de6` | identical |
  | `run.sh` | `609d095d484b3d04b170f857ef528d61fbd044fabf3ae349e09df0b50d2c7c63` | changed as listed in Section 7.3 |
  | `setup.sh` | `5d1ec5eba7188d8865faf4caf1e0ecf39139de995a71326cbc2e418b6d20789d` | changed as listed in Section 4 |
- Other archived runs: `/workspace/runs/M05_sam21/{smoke900,ref300_official}/`, frames
  `/workspace/runs/M05_sam21/frames/` (+ `frames.done`), comparisons `/workspace/runs/M05_sam21/equiv_*.json`
  (copied to `equiv/`, same sha256).
- Notes and log excerpts: `experiments/M05_sam21_v4prompt/` (`notes.md`, `outcome.json`, `full7200/`, `smoke900/`,
  `ref300_official/`, `equiv_*.json`, `collapse_stats.{py,json}`).
- Reproduction check of this directory's `run.sh` (2026-11-27, gpu-server GPU0 under `gpu0b.lock`, GPU0 otherwise idle):
  `FRAMES=/workspace/runs/M05_paperprep_smoke/frames bash run.sh /workspace/runs/M05_paperprep_smoke/smoke900 900 stream`
  (code copy in `/workspace/runs/M05_paperprep_smoke/code/`; setup skipped because env, source and checkpoint
  exist; checkpoint sha256 check passed). It re-decoded all 7200 JPEGs into a new frame dir: **all 7200 files
  byte-identical** to `/workspace/runs/M05_sam21/frames/`. SAM 2.1 on 900 frames: propagation 340.1 s = 2.65 fps,
  GPU peak allocated 2.20 GB / reserved 2.60 GB, peak RSS 2.29 GB; whole run 6 min 21 s (02:03:42–02:10:03Z).
  Against the archived `smoke900`: `check_equiv.py` **14 400 / 14 400 masks bit-identical**
  (`equiv/equiv_paperprep_smoke900_vs_smoke900.json`), `result.csv` sha256 identical
  (`889495661f4fe75c1851d2831fcd59850876f7170dc265f2c1d6da98e8b95a42`), `prompts.csv`, `selfcheck.json` and
  `convert_stats.json` byte-identical. The full 7200-frame run was not repeated.
- Third-party code in this directory: none copied. `run.py` imports sam2 and replaces one module attribute at run
  time; `LazyJPEGFrames` re-implements the few lines of per-frame normalisation of
  `load_video_frames_from_jpg_images` (ImageNet mean/std defaults, JPEG-name filter and numeric sort) rather than
  copying the function. sam2 (Apache-2.0) and the SAM 2.1 checkpoint (Apache-2.0 per the sam2 README) are
  downloaded by `setup.sh`, not vendored.
