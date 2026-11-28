# M06: SAM 3.1, text prompt "mouse", official video predictor

**Status: not run. There is no result.** Every attempt on gpu-server stopped inside the 900-frame smoke: two on a bug in
the official code, which was worked around, and three out of GPU memory on an RTX 3090 (24 GB). The last attempt had
the whole card and produced 16 frames before it ran out. `results/M06.csv` does not exist. On 2026-11-27 the user
decided to record SAM 3 as "could not be run" and not to try a larger GPU or shorter segments (section 7).

## 1 What

- **Method:** SAM 3 (Segment Anything with Concepts, Meta), version **SAM 3.1 Object Multiplex**, which is the
  multi-object video tracker with shared memory released 2026-03-27 (`RELEASE_SAM3p1.md` in the code). The model takes a
  text prompt, segments every instance of that concept in every frame and gives each instance an identity.
- **Paper:** "SAM 3, ICLR 2026" in `docs/0002-candidates-research.md`, arXiv 2511.16719.
- **Experiment ID:** M06 (`exp/configs/M06.json`, name `sam3_text`).
- **This run:** the official SAM 3.1 video predictor gets the text prompt `"mouse"` once, on frame 0, and has to
  detect and track all mice by itself on the 0:00–4:00 video. It uses no external detections and no training.

## 2 Entry point

`run.sh` is the only entry point. It runs inside the container `trackbench` on gpu-server and takes the GPU lock itself.
Run it in the background:

```
docker exec -d trackbench bash -c 'bash /workspace/methods/M06/run.sh /workspace/runs/M06_<new> \
    > /workspace/runs/M06_<new>.log 2>&1; echo exit=$? > /workspace/runs/M06_<new>.done'
bash run.sh <new_out_dir> [all|smoke|full]      # default all
```

To use it, copy this directory to the cluster, for example to `/workspace/methods/M06/`. The code that the attempts
actually ran is in `/workspace/methods/sam3/` (section 9).

| step | what | where |
|---|---|---|
| 0 | Runs `setup.sh` if the env, the sam3 source or the checkpoint is missing (section 4). Then checks the checkpoint sha256 against `weights.sha256`. | CPU, network |
| 1 | Decodes the video once to `$FRAMES/00000.jpg … 07199.jpg` with the official notebook recipe: `ffmpeg -nostdin -threads 16 -i rec1_0000-0400.mp4 -vsync 0 -q:v 2 -start_number 0 %05d.jpg`. The container's `/opt/conda/bin/ffmpeg` is version 4.3. The archived frames are reused when they are complete. | CPU |
| 2 | Holds `flock` on every lock in `$LOCKS` (default: both slots of GPU0, `gpu0.lock` and `gpu0b.lock`) with `CUDA_VISIBLE_DEVICES=$GPU_ID` (default 0), then runs `cudatest2.py`, a CUDA sanity check that is informational and never fatal. Then `run.py` runs the 900-frame smoke (one session), `decide_segments.py` picks the segment length from the smoke log, and `run.py` runs the full 7200 frames. `MODE=smoke` stops after the smoke. `MODE=full` skips it and takes `SEG_LEN`/`OVERLAP` from the environment (default 7200/0). | GPU |
| 3 | `convert.py` (env `/workspace/envs/common3`) turns the native `seg*.npz` into `result.csv` (`smoke_result.csv` for `MODE=smoke`) and runs the coordinate self-check. | CPU |

- **Inputs:** `/workspace/data/rec1_0000-0400.mp4` (H.264, 30 fps, 1024×1024, 7200 frames; frame k = frame_id 4052512 + k).
  `/workspace/data/v4_detections_window.csv` is used only for the self-check.
- **Outputs** in `<out>/`: `smoke900/`, `smoke900.log`, `full7200/`, `full7200.log`, `nvsmi.log`, `triton_cache/`,
  `convert.log`, `result.csv`. Nothing is overwritten: `run.py` and `convert.py` refuse an existing target.
- **Path variables (container defaults):** `WS=/workspace`, `VIDEO`, `V4`, `SAM3_ENV=/workspace/envs/sam3`,
  `SAM3_HOME=/workspace/methods/sam3` (holds `src/` and `weights/`), `COMMON_ENV`, `FFMPEG`,
  `FRAMES=/workspace/runs/M06_sam3/frames`, `GPU_ID`, `LOCKS`, `PYTORCH_CUDA_ALLOC_CONF` (default unset).

**Files in this directory.** Each is compared with the copy on the cluster that the attempts used:

| file | role | relation to the code as run (`/workspace/methods/sam3/`) |
|---|---|---|
| `run.py` | official predictor calls, native npz | byte-identical, sha256 `048deff66dc8…`; ran in attempts d, e, f |
| `decide_segments.py` | chooses the segment length from the smoke log | byte-identical, `47475587b9ef…`; **never ran** |
| `convert.py` | npz → `result.csv`, segment stitching, self-check | byte-identical, `7cf1a426ceb5…`; tested only on synthetic data (per `experiments/M06_sam3_text/notes.md`), **never ran on real output** |
| `cudatest2.py` | CUDA sanity check (fp32/bf16 matmul, cuDNN conv, SDPA, triton) | byte-identical, `a5d82cb1e0eb…`; ran at the start of every attempt (b–f) |
| `download_weights.py` | anonymous ModelScope download, checks size and sha256 | byte-identical, `f4d361673b11…`; ran 2026-11-26 |
| `setup.sh` | env, code and weights | derived from `setup_v2.sh` (`62f85e9d…`); the differences are listed in the file header |
| `run.sh` | entry point | derived from `run.sh` (`3235967d…`), the version attempt f ran; `run.py` and `decide_segments.py` get the same commands and parameters (differences in the file header) |
| `no-gui-opencv.overrides.txt` | uv override that blocks GUI OpenCV (the container has no libGL) | same content as `/workspace/envs/no-gui-opencv.overrides.txt` |
| `env.txt`, `weights.sha256`, `config.json` | sections 3–5 | |

`cudatest2.py` stays because `run.sh` called it in every archived attempt. Its output, recorded in
`all*.log`, is the evidence that torch 2.7.1+cu126 works on driver 550 and that triton cannot compile in the
container (section 7). Its exit status is ignored, so it cannot change a result. The first CUDA test,
`cudatest.py`, was superseded by `cudatest2.py` and is not in the repository.

## 3 Configuration

The entry point is `sam3.model_builder.build_sam3_predictor(checkpoint_path=…, version="sam3.1", use_fa3=False,
max_num_objects=32)`, which dispatches to `build_sam3_multiplex_video_predictor`. The calls follow the
official notebook `examples/sam3.1_video_predictor_example.ipynb`:

1. `start_session(resource_path=<JPEG folder>, offload_video_to_cpu=True)`
2. `add_prompt(frame_index=0, text="mouse")`
3. `propagate_in_video(propagation_direction="forward", evict_cached_frame_outputs=True)`
4. `close_session`

Everything not listed below is the builder's default. That includes `score_threshold_detection=0.4`,
`new_det_thresh=0.65`, `det_nms_thresh=0.1`, `assoc_iou_thresh=0.1`, `hotstart_delay=15`, masklet confirmation,
`recondition_every_nth_frame=16`, `output_prob_thresh=0.5`, `multiplex_count=16`, `fill_hole_area=0`,
`use_batched_grounding=True` with `batched_grounding_batch_size=16`, `compile=False`, bf16 autocast and
`async_loading_frames=True`.

| parameter | value used | method default | why changed |
|---|---|---|---|
| `use_fa3` | False | True | needed to run: FlashAttention-3 (optional `flash-attn-3`, for Hopper GPUs) is not installed and does not support the RTX 3090 (sm_86), so attention uses PyTorch SDPA |
| `max_num_objects` | 32 | 16 (builder; the model class default is 128) | scene parameter: there are 19 mice, and 16 would cap the tracked objects; 32 is 2 multiplex buckets of 16 |
| `offload_video_to_cpu` (start_session) | True | False | needed to run: each frame is stored as 3×1008×1008 float16, 6 096 384 B (5.5 GB for 900 frames, 43.9 GB for 7200), so the frames are kept in CPU RAM |
| `propagation_direction` | "forward" | "both" | no effect: the prompt is on frame 0, and the backward pass has the empty order `range(-1, -1, -1)` (`_get_processing_order`) |
| `evict_cached_frame_outputs` | True | False | budget (memory): drops the predictor's per-frame output cache after each frame is yielded; tracking state is untouched |
| text prompt | `"mouse"`, frame 0 only | (none) | experiment design |
| segment length / overlap | 900-frame smoke, then chosen by `decide_segments.py` | one session | budget, **never applied** (section 7) |

The init_state compatibility wrapper is not a parameter. It is described in section 7.

Nothing was trained or tuned on our data.

## 4 Environment

- **Code:** github.com/facebookresearch/sam3, main at commit `31cb7e624e4fe95301b1be1d4e809111593d2e45`
  (2026-11-17). It was downloaded as the codeload tarball, sha256
  `b2485ee0433c667e714dbf623c59e8c7ca396c21fdb7510832f067a89edfcae1` (62 392 968 B), and installed non-editable from
  `/workspace/methods/sam3/src/sam3-31cb7e6…/`. The package reports itself as `sam3==0.1.0`.
- **Env** `/workspace/envs/sam3`: CPython 3.12.13 installed by uv (uv 0.11.7 in the container), torch 2.7.1+cu126,
  torchvision 0.22.1+cu126 (aliyun `pytorch-wheels/cu126` mirror), triton 3.3.1, numpy 1.26.4, timm 1.0.31,
  opencv-python-headless 4.11.0.86, setuptools 80.10.2.
  - The official README asks for Python ≥ 3.12, PyTorch ≥ 2.7 and CUDA ≥ 12.6. Its own example installs torch 2.10.0+cu128.
  - gpu-server's driver is 550.54.14, which supports CUDA ≤ 12.4. The cu126 wheels run on it through CUDA 12.x
    minor-version compatibility, and the wheel contains sm_86 code (arch list `sm_50 … sm_86, sm_90`).
    `cudatest2.py` passed fp32 and bf16 matmul, a cuDNN conv and bf16 SDPA in every attempt.
  - **Extra packages that are not in sam3's pyproject:** `einops` 0.8.2, imported by `sam3/sam/rope.py`, and
    `pycocotools` 2.0.11, imported by `sam3/model/sam3_tracker_base.py` through
    `sam3/train/data/coco_json_loaders.py`. The first setup run failed its import check with
    `ModuleNotFoundError: No module named 'einops'` (`runs/M06_sam3/setup.log`, `setup.done` = `exit=1`). The two
    packages were then added with `uv pip install`. `setup.sh` now installs them in the main command.
  - `psutil` and `pandas` are installed for `run.py`.
- **Exact package list:** `env.txt`. It is byte-identical to `/workspace/envs/sam3.freeze.txt` (sha256
  `f4004213…`), which was written after the two additions and still matches `uv pip freeze` on 2026-11-27.
  `setup.sh` passes it as constraints.
- **Install:** `bash setup.sh`. `run.sh` calls it when something is missing.
- **License:** SAM License (custom, "Last Updated: November 19, 2025", `LICENSE` in the code). The pyproject classifier
  says "MIT License", which contradicts the LICENSE file.
- **Telemetry:** the inference code makes no analytics calls. Its only network access is `hf_hub_download` of the
  checkpoint, and that happens only when `checkpoint_path` is None. We always pass a local checkpoint. `run.sh` sets
  `HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1` for `huggingface_hub`, which is installed as a dependency.
  The BPE vocabulary ships with the package.

## 5 Weights / models

| file | bytes | sha256 | source |
|---|---|---|---|
| `sam3.1_multiplex.pt` (used) | 3 502 755 717 | `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6` | https://modelscope.cn/models/facebook/sam3.1/resolve/master/sam3.1_multiplex.pt (revision `616acbee0b9ed4177f1f389e3c13594a0a1f6398`) |
| `sam3.pt` (SAM 3, downloaded, **not used**) | 3 450 062 241 | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` | https://modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt (revision `f8ee5d16d5c30d0e87b1d22cbd358ce97761df56`) |

- **Why ModelScope:** the Hugging Face repos `facebook/sam3` and `facebook/sam3.1` are gated (`"gated":"manual"`).
  Without a token, hf-mirror returns 403 "Access to model facebook/sam3 is restricted and you are not in the
  authorized list".
- **ModelScope access:** `modelscope.cn/models/facebook/sam3.1` (org `facebook`, FullName "AI at Meta",
  ApprovalMode 0) downloads anonymously. No account, token or access request was used. The gating and ModelScope
  facts are from the method agent's archived notes.
- **Verification:** the byte sizes equal the official HF listing. HF hides the sha256 of gated files, so the hash is
  checked against the sha256 in ModelScope's own file listing (`download_weights.py`; log
  `runs/M06_sam3/download_weights.log`: 580 s and 334 s). The sha256 of the file on gpu-server was computed again on
  2026-11-27 and matches.
- Location: `/workspace/methods/sam3/weights/`. The `.part` hard link is left in place.
- `weights.sha256` lists the used file. Nothing was trained.

## 6 Compute and time

Node gpu-server, container `trackbench`, NVIDIA RTX 3090 with 24576 MiB (PyTorch reports 23.68 GiB total), driver 550.54.14.
All times are UTC on 2026-11-26 and come from the logs in `/workspace/runs/M06_sam3/`.

| stage | time | memory |
|---|---|---|
| setup (env resolve) | resolve 49.29 s; total wall time not recorded | |
| weights download | 580 s (`sam3.1_multiplex.pt`), 334 s (`sam3.pt`) | |
| frame decode (ffmpeg 4.3, 7200 JPEG) | ffmpeg reported 311 fps, speed 10.4x | 816 436 kB of JPEG |
| model build (per attempt) | 14.9–16.8 s | 3.65–3.66 GiB allocated; RSS 3.9 GiB (6.9 GiB in e) |
| start_session + add_prompt, 900 frames (d–f) | 1.1–2.8 s; frame loading continues asynchronously at about 50 frames/s | 5.39–5.43 GiB allocated, peak 6.07–6.11 GiB; RSS 4.6–7.6 GiB |
| propagation | f: 16 frames in 6 s, then OOM; d, e: OOM before the first frame | see section 7 |
| lock held per attempt | b 31 s, c 23 s, d 28 s, e 24 s, f 30 s | |

There is no wall time for the 900-frame smoke or for the full run, because neither finished. `outcome.json` records
about 180 min of total agent time for M06, including setup and waiting for locks.

## 7 Changes and patches to the original method, and failures

### init_state compatibility wrapper (patch to the official code path; behaviour unchanged)

At commit 31cb7e62, `Sam3BasePredictor.start_session()` (`sam3/model/sam3_base_predictor.py`) always builds
`init_kwargs` with `offload_state_to_cpu=offload_state_to_cpu`, using the default False, and calls
`self.model.init_state(**init_kwargs)`. SAM 3.1's model class `Sam3MultiplexTrackingWithInteractivity.init_state()`
(`sam3/model/sam3_multiplex_tracking.py`) has no such parameter. Its parameters are `resource_path`,
`offload_video_to_cpu`, `async_loading_frames`, `use_torchcodec`, `use_cv2` and `input_is_mp4`. As a result,
**every** `start_session` on SAM 3.1 raises
`TypeError: Sam3MultiplexTrackingWithInteractivity.init_state() got an unexpected keyword argument 'offload_state_to_cpu'`.

`run.py` wraps `predictor.model.init_state` once, after the build:

```python
_orig_init_state = predictor.model.init_state
def _init_state_compat(**kw):
    kw.pop("offload_state_to_cpu", None)
    return _orig_init_state(**kw)
predictor.model.init_state = _init_state_compat
```

The only value ever passed for the dropped keyword is the default False. The SAM 3.1 model has no state offloading,
so nothing changes in behaviour. No file of the installed package was edited. The `--offload-state-to-cpu` argument
of `run.py` (default 0, recorded in `args.json`) is unused and left over from attempt b.

### Other issues

- **triton:** triton 3.3.1 cannot JIT in the container. Every attempt logged `Failed to find C compiler. Please
  specify via CC environment variable.` from `cudatest2.py`, because the container has no gcc. Three places in the
  code use triton:
  - `perflib/triton/nms.py` is the CUDA fallback of `perflib.nms.generic_nms` when `torch_generic_nms` is missing.
    The multiplex detector's own NMS (`sam3_multiplex_detector_utils.py`) falls back to CPU instead.
  - `perflib/triton/connected_components.py` is the fallback when `cc_torch` is missing. It is called only from
    `fill_holes_in_mask_scores`, which returns at once with `fill_hole_area=0`.
  - `model/edt.py` handles point sampling for interactive prompts.

  In f, 16 frames went through detection, NMS and tracking without a triton error. Whether a full run would reach a
  triton path was not verified.
- **Optional extensions:** `cc_torch` and `torch_generic_nms` are optional; the README lists them under "faster
  inference". They were not installed, so the fallbacks above apply. Their notices are logged at debug level, so the
  logs do not show them.

### Attempts (all on gpu-server, all in the 900-frame smoke, settings of section 3)

| attempt | time (lock held) | logs / dir | GPU, locks | memory used on the card at start | change from the previous attempt | outcome |
|---|---|---|---|---|---|---|
| (a) | cancelled 18:03Z | `smoke900.log` ("Terminated"), `smoke900.done` = `exit=143` | GPU0, gpu0b | n/a | first version of `run.sh`, which no longer exists: `/workspace/methods/sam3/run.sh` was later rewritten in place into the version f ran | cancelled by the method agent while it waited for the lock; never started; no output directory |
| b (first attempt) | queued from 18:02Z; lock held 19:01:18–19:01:49 | `all.log`, `smoke900b.log`, `smoke900b/` | GPU0, gpu0b | 8548 MiB | `run_v2.sh all`; `run.py` passed `offload_state_to_cpu` to start_session | model built (16.4 s, 3.66 GiB), then **TypeError** in `start_session` (above); `all.done` = `exit=1` |
| c | 19:06:01–19:06:24 | `all_c.log`, `smoke900c.log`, `smoke900c/` | GPU0, gpu0b | 8548 MiB | the keyword removed from run.py's start_session request | **same TypeError**, because `start_session` adds the keyword itself |
| d | 19:08:13–19:08:41 | `all_d.log`, `smoke900d.log`, `smoke900d/` | GPU0, gpu0b, next to SLEAP (M03) | 8548 MiB | init_state wrapper added (current `run.py`) | session started and prompted, then **CUDA OOM** in the first propagation step with 0 frames output. The SAM 3 process held 14.31 GiB (13.04 GiB allocated by PyTorch) and asked for 1.27 GiB with 1.02 GiB free. Other processes held 4.79 GiB (SLEAP per LOG.md), 2.28 GiB and 2 × 646 MiB |
| e | 19:11:21–19:11:45 | `all_e.log`, `smoke900e.log`, `smoke900e/` | GPU1, both gpu1 slot locks | 7596 MiB | GPU1 with no other job of ours; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` per LOG.md and the run.sh comment (the env value is not echoed in the log) | **CUDA OOM** in the first propagation step, 0 frames. The process held 15.08 GiB (14.58 allocated) and asked for 1.27 GiB with 1.19 GiB free. Other processes held 5.12 and 2.28 GiB. The log says "GPU 0" because `CUDA_VISIBLE_DEVICES=1` renumbers the card |
| f | 19:19:16–19:19:46 | `all_f.log`, `smoke900f.log`, `smoke900f/` | GPU0, both gpu0 slot locks, after SLEAP finished | 3643 MiB (others' resident processes) | whole card free of our other jobs; allocator setting not recorded (*) | **16 frames output, then CUDA OOM** while the detector processed the next 16-frame chunk. **18.95 GiB allocated** by PyTorch (19.42 GiB process, 159.66 MiB reserved but unused), **1.27 GiB requested**, 719.88 MiB free. Other processes held 2.28 GiB and 2 × 646 MiB; `all_f.done` = `exit=1` |

(*) After the model build, reserved memory was 3.66 GiB in e and f and 3.76 GiB in b–d. This suggests that f also ran
with `expandable_segments`, but the environment was not logged.

The exact command lines that launched c–f (how the second slot lock was taken, and the variables `SMOKE_NAME`,
`FULL_NAME`, `GPU_ID`, `LOCK`) were not archived. They are known only from the run.sh comments and `experiments/LOG.md`.
`run.sh` was last changed at 19:12Z, between e and f, so f ran the version in the repo, and c–e ran intermediate
versions that were not kept.

**Where the memory goes.** All three OOMs have the same traceback: `propagate_in_video` →
`_det_track_one_frame` → `run_backbone_and_detection` → `forward_video_grounding_batched_multigpu` →
`_process_grounding_chunk_batched` → `forward_grounding` → segmentation head (`maskformer_segmentation.py`) →
`F.interpolate` / `group_norm`. With `use_batched_grounding=True` and `batched_grounding_batch_size=16`, which
`build_sam3_multiplex_video_predictor` hard-codes, the detector runs in chunks of 16 frames:

- In d and e the first chunk, frames 0–15, did not fit.
- In f the first chunk fit and frames 0–15 were output. Frame 16 started the second chunk, frames 16–31, while the
  first chunk's outputs were still cached (the code cleans up previous chunks only after a new chunk is processed),
  and that chunk failed.

At that point SAM 3.1 needed more than 18.95 + 1.27 = 20.22 GiB allocated, or more than 20.69 GiB for the process.
The card has 23.68 GiB, and other users' resident processes held 3.54 GiB, which left 20.14 GiB. This is a lower
bound, because the real peak of the step is unknown. `outcome.json` and the LOG.md entry of 19:20Z say that the
first-frame text detection already needs more than 21 GB. That is true for d and e. In f the failure came at frame 16.

**Untried options.** These were proposed in `outcome.json` and LOG.md 19:20Z. The user decided on
2026-11-27T01:47Z (LOG.md) to record SAM 3 as "could not be run" and not to pursue them.

1. **H800 (80 GB) on gpu-server-2.** Not tried: GPU0 of gpu-server-2 had a job of another user, and this project does not
   use gpu-server-2.
2. **Segments of about 100 frames.** Not tried: this would change the long-term tracking setting compared with the
   other methods.

Whether either would fit was never tested. Two facts from the code are relevant:

- The 16-frame detector chunk does not depend on the segment length.
- Allocated memory rose from 3.65–3.66 GiB (the model) to 5.39–5.43 GiB after `start_session` + `add_prompt` on a
  900-frame segment. How much of that scales with segment length was not measured.

`batched_grounding_batch_size` can be changed on the built model (`predictor.model.batched_grounding_batch_size`).
That was not tried either.

**Segmenting logic never ran.** `decide_segments.py` was meant to fit the growth of `gpu_alloc` and RSS over frames
≥ 300 of the 900-frame smoke. It would then pick the longest L in (7200, 3600, 2400, 1800, 1200, 900) with a
predicted GPU peak ≤ 11 GiB and RSS ≤ 90 GiB, overlap 0 for L = 7200 and 30 otherwise, falling back to 900/30.
No smoke reached a single 100-frame progress line, so the script never ran and no segment length was ever chosen.
`convert.py`'s stitching across segments was never used on real output.

The 11 GiB limit was set for a shared 3090 slot. The logged allocations are already above it, so on a GPU where the
smoke completes, `decide_segments.py` as written would return `900 30`. Raise the limit in `decide_segments.py`
before a run on a larger card if one session or longer segments are wanted.

## 8 Outputs

**Native output** of `run.py` in `<out>/smoke900/` and `<out>/full7200/`:

- `args.json`
- `seg_frames/seg<NNN>/` (symlinks `00000.jpg…` to the global JPEGs; one folder per segment, which is the official
  folder input)
- per segment, `seg<NNN>.npz`:
  - `rows`: one row per (frame, object), with `frame_k` (global 0-based frame), `obj_id` (SAM's id within the
    segment), `prob`, `x0, y0, x1, y1` (pixel extent of the mask, x1/y1 exclusive) and `area` (mask pixels)
  - `bits`, `offs`: each mask cropped to its box as packed bits
  - `seg = [index, a, b]`
- per segment, `timing_seg<NNN>.json`

SAM 3.1 returns `out_binary_masks` at the video resolution, 1024×1024. The model's internal 1008² masks are resized
by the official code. Masks with zero area are dropped by the official code.

**Conversion** by `convert.py` to `frame_id,track_id,cx,cy,w,h`. The box rule is the bounding box of the mask:

- `cx = (x0 + x1) / 2`, `cy = (y0 + y1) / 2`, `w = x1 − x0`, `h = y1 − y0`, in original pixel coordinates.
- Boxes with area under 100 px² are dropped.
- `frame_id = 4052512 + frame_k`.
- `track_id = obj_id` for a single session.

With several segments, each segment is a fresh session re-prompted with `"mouse"` on its first frame, so ids
restart. Consecutive segments overlap by O frames starting at a_s, and they are joined as follows:

- The cut is at c = a_s + O/2. Frames before c come from segment s−1, frames from c on come from segment s.
- Ids are matched over the window [c, a_s + O). By then the new segment is past the 15-frame hotstart.
- The score of a pair is the summed per-frame mask IoU divided by the number of window frames in which either id has
  a mask.
- Matching is one-to-one (Hungarian). A pair scoring ≥ 0.5 keeps the old global id, and every other new id gets a
  fresh one.

**Self-check** (not scoring): for each box, the distance to the nearest v4 detection with score ≥ 0.35 in the same
frame (median, p90, share under 10 px), plus the distribution of boxes per frame and the track lengths.

None of this has produced a file for M06.

## 9 Provenance

- **Result:** none. There is no `results/M06.csv` and no `result.csv` on the cluster, so there is no sha256. The
  coordinator's collector (`bin/collect_m06.sh`; log `<local work>/collect_m06_f.log` on the
  mini) stopped with `FileNotFoundError … full7200f/args.json` and "no M06.csv".
- **Archived attempts:** gpu-server `<workdir>/runs/M06_sam3/`, which is
  `/workspace/runs/M06_sam3/` in the container. It contains:
  - `setup.log/.done`, `download_weights.log/.done`, `frames.log/.done`, `frames/` (7200 JPEG)
  - `smoke900.log/.done` (attempt a)
  - `all.log/.done` with `smoke900b/` and `smoke900b.log` (b)
  - `all_c` … `all_f` `.log/.done` with `smoke900c…f/` and `.log` (c–f)
  - `nvsmi_all*.log`: c–f are empty, because the jobs ended before the first 30 s sample
  - `triton_cache/`
- **Code as run:** `/workspace/methods/sam3/`. It holds `run.py`, `run.sh` (f), `run_v2.sh` (b), `setup_v2.sh`
  (the env build), `convert.py`, `decide_segments.py`, `download_weights.py`, `cudatest2.py`, plus `src/`
  (sam3 @ 31cb7e6) and `weights/`. The superseded first versions `setup.sh` and `cudatest.py` are also still
  there. The first `run.sh` was rewritten in place and no longer exists. The env is `/workspace/envs/sam3`, frozen
  in `/workspace/envs/sam3.freeze.txt`.
- **Left on the cluster by the setup:**
  - `uv python install` added cpython-3.12.13 to the shared `/uv/python` and a symlink
    `/workspace/.home/.local/bin/python3.12`.
  - The `pip install` of the source directory created `build/` and `sam3.egg-info/` in `src/sam3-31cb7e6…/`.
- **Notes in this repo:**
  - `experiments/M06_sam3_text/notes.md` is the method agent's handover at about 18:20Z, written while the job was
    still queued, so its status "partially done" is out of date.
  - `experiments/M06_sam3_text/outcome.json` records status `fail` at 19:20Z.
  - `experiments/LOG.md` has entries at 2026-11-26T18:20Z, 19:15Z, 19:20Z and 19:25Z, and at 2026-11-27T01:47Z
    (the user decision).
