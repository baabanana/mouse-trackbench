#!/usr/bin/env python3
"""M05: SAM 2.1 (hiera_large) video predictor, prompted ONLY on video frame 0 with the v4 boxes.

frame 0 (= frame_id 4052512): every v4 detection with score >= 0.35 becomes one object
(obj_id 0..N-1, ordered by detection_id) via `add_new_points_or_box(box=...)`.  No other prompt
is ever added; `propagate_in_video` then runs forward to the last frame.

Native output (written under --out, never overwritten):
  prompts.csv            obj_id <-> v4 detection (box used as the prompt)
  params.json            versions, model/config, options
  masks/chunk_XXXXX.npz  every non-empty mask (logit > 0 at video resolution 1024x1024), stored as the
                         bit-packed crop of its bounding box: frame_idx, obj_id, x0, y0, w, h, area, bits
  stats.json             timings, frames/s, peak GPU / host memory

Two modes:
  --mode stream    (used for the experiment) the official SAM2VideoPredictor, unchanged, plus two
                   memory measures applied from the outside (no edit of the sam2 source):
                   1. frames are read on demand: `sam2.sam2_video_predictor.load_video_frames` is replaced
                      by a loader that returns a lazy sequence; each frame goes through the same official
                      `_load_img_as_tensor` + float32 + (x - mean) / std as the eager official loader.
                   2. after frame t has been yielded, every object's `non_cond_frame_outputs` entries older
                      than t - KEEP + 1 are dropped.  Tracking frame t+1 only reads non-conditioning outputs
                      of frames t+1-k for k = 1..num_maskmem-1 (mask memories, 6) and k = 1..max_obj_ptrs-1
                      (object pointers, 15) (sam2_base._prepare_memory_conditioned_features, forward
                      direction, memory_temporal_stride_for_eval = 1); the conditioning frame 0 lives in
                      `cond_frame_outputs` and is never dropped.  KEEP = 15 + 2 (margin).
  --mode official  reference: completely unmodified official path (official eager JPEG loader, nothing
                   dropped), offload_video_to_cpu = offload_state_to_cpu = True so that a short clip fits.
                   Used only to check that `stream` gives the same masks.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "16")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

FRAME0 = 4052512
PROMPT_SCORE = 0.35
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"      # official config for sam2.1_hiera_large.pt
IMG_MEAN = (0.485, 0.456, 0.406)                 # defaults of sam2.utils.misc.load_video_frames
IMG_STD = (0.229, 0.224, 0.225)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="JPEG dir (00000.jpg ...), official naming")
    ap.add_argument("--dets", required=True, help="v4_detections_window.csv")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=7200)
    ap.add_argument("--mode", choices=["stream", "official"], default="stream")
    ap.add_argument("--keep-margin", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=300, help="frames per mask file")
    ap.add_argument("--log-every", type=int, default=100)
    return ap.parse_args()


def rss_gb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return float("nan")


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2   # Linux: kB


class LazyJPEGFrames:
    """Sequence of normalized frames, read on demand (replaces the eager official loader).

    Same numbers as sam2.utils.misc.load_video_frames_from_jpg_images(offload_video_to_cpu=False):
    `_load_img_as_tensor` (float64 /255) -> float32 -> to device -> -= mean -> /= std (float32).
    Only the most recently requested frame is kept.
    """

    def __init__(self, img_paths, image_size, device):
        from sam2.utils.misc import _load_img_as_tensor
        self._load = _load_img_as_tensor
        self.paths = list(img_paths)
        self.image_size = image_size
        self.device = device
        self.mean = torch.tensor(IMG_MEAN, dtype=torch.float32)[:, None, None].to(device)
        self.std = torch.tensor(IMG_STD, dtype=torch.float32)[:, None, None].to(device)
        self._cache = {}
        self.n_loads = 0
        _, self.video_height, self.video_width = self._load(self.paths[0], image_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        idx = int(idx)
        if idx < 0:
            idx += len(self.paths)
        img = self._cache.get(idx)
        if img is None:
            img, h, w = self._load(self.paths[idx], self.image_size)
            assert (h, w) == (self.video_height, self.video_width), f"frame size changed at {idx}"
            img = img.to(torch.float32).to(self.device)
            img -= self.mean
            img /= self.std
            self._cache = {idx: img}
            self.n_loads += 1
        return img


def frame_paths(frames_dir, n):
    names = [p for p in os.listdir(frames_dir) if os.path.splitext(p)[-1] in (".jpg", ".jpeg", ".JPG", ".JPEG")]
    names.sort(key=lambda p: int(os.path.splitext(p)[0]))           # same ordering as the official loader
    assert len(names) >= n, f"{frames_dir} has {len(names)} JPEGs < {n}"
    names = names[:n]
    assert [int(os.path.splitext(p)[0]) for p in names] == list(range(n)), "frame names are not 0..n-1"
    return [os.path.join(frames_dir, p) for p in names]


def load_prompts(dets_csv):
    df = pd.read_csv(dets_csv, usecols=["frame_id", "detection_id", "score", "cx", "cy", "w", "h"])
    p = df[(df.frame_id == FRAME0) & (df.score >= PROMPT_SCORE)].sort_values("detection_id", kind="stable")
    p = p.reset_index(drop=True)
    p.insert(0, "obj_id", np.arange(len(p)))
    p["x1"], p["y1"] = p.cx - p.w / 2, p.cy - p.h / 2
    p["x2"], p["y2"] = p.cx + p.w / 2, p.cy + p.h / 2
    return p


def main():
    a = parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("params.json", "prompts.csv", "stats.json", "masks"):
        if (out / f).exists():
            sys.exit(f"refusing to overwrite {out / f}; use a new output directory")
    (out / "masks").mkdir()
    t0 = time.time()

    import sam2
    import sam2.sam2_video_predictor as svp
    from sam2.build_sam import build_sam2_video_predictor

    assert torch.cuda.is_available()
    dev = torch.device("cuda")
    # as in the official notebook (notebooks/video_predictor_example.ipynb) for Ampere GPUs
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    prompts = load_prompts(a.dets)
    prompts.to_csv(out / "prompts.csv", index=False)
    print(f"[prompts] frame_id {FRAME0}: {len(prompts)} boxes with score >= {PROMPT_SCORE}", flush=True)

    predictor = build_sam2_video_predictor(CFG, a.ckpt, device=dev)   # apply_postprocessing=True (default)
    m = predictor
    keep = None
    if a.mode == "stream":
        assert m.memory_temporal_stride_for_eval == 1 and m.only_obj_ptrs_in_the_past_for_eval
        need = max(m.num_maskmem - 1, (m.max_obj_ptrs_in_encoder - 1) if m.use_obj_ptrs_in_encoder else 0)
        keep = need + a.keep_margin
    params = {
        "argv": sys.argv, "mode": a.mode, "config": CFG, "ckpt": a.ckpt, "frames": a.frames,
        "max_frames": a.max_frames, "frame0": FRAME0, "prompt_score": PROMPT_SCORE, "n_objects": len(prompts),
        "model": {"num_maskmem": m.num_maskmem, "max_obj_ptrs_in_encoder": m.max_obj_ptrs_in_encoder,
                  "memory_temporal_stride_for_eval": m.memory_temporal_stride_for_eval,
                  "max_cond_frames_in_attn": m.max_cond_frames_in_attn, "fill_hole_area": m.fill_hole_area,
                  "non_overlap_masks": m.non_overlap_masks, "image_size": m.image_size,
                  "binarize_mask_from_pts_for_mem_enc": m.binarize_mask_from_pts_for_mem_enc},
        "keep_non_cond_frames": keep,
        "autocast": "bfloat16", "tf32": True,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                     "sam2_file": sam2.__file__},
        "gpu": torch.cuda.get_device_name(0), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import sam2._C  # noqa: F401
        params["sam2_C"] = True
    except Exception as e:  # expected: built with SAM2_BUILD_CUDA=0
        params["sam2_C"] = f"missing ({type(e).__name__})"
    (out / "params.json").write_text(json.dumps(params, indent=1, default=str))
    print("[params]", json.dumps(params, default=str), flush=True)

    n = a.max_frames
    paths = frame_paths(a.frames, n)
    stats = {"n_frames": n, "n_objects": len(prompts)}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        t1 = time.time()
        if a.mode == "stream":
            lazy = LazyJPEGFrames(paths, m.image_size, dev)

            def _lazy_loader(video_path, image_size, offload_video_to_cpu, async_loading_frames=False,
                             compute_device=None, **kw):
                assert image_size == lazy.image_size
                return lazy, lazy.video_height, lazy.video_width

            svp.load_video_frames = _lazy_loader
            state = predictor.init_state(a.frames, offload_video_to_cpu=False, offload_state_to_cpu=False)
        else:
            assert len(os.listdir(a.frames)) == n, "official mode needs a JPEG dir with exactly max_frames frames"
            state = predictor.init_state(a.frames, offload_video_to_cpu=True, offload_state_to_cpu=True)
        assert state["num_frames"] == n
        assert (state["video_height"], state["video_width"]) == (1024, 1024)
        stats["init_state_s"] = time.time() - t1

        t1 = time.time()
        for r in prompts.itertuples():
            box = np.array([r.x1, r.y1, r.x2, r.y2], dtype=np.float32)
            predictor.add_new_points_or_box(state, frame_idx=0, obj_id=int(r.obj_id), box=box)
        stats["add_prompts_s"] = time.time() - t1
        print(f"[init] init_state {stats['init_state_s']:.1f}s, {len(prompts)} box prompts "
              f"{stats['add_prompts_s']:.1f}s, rss {rss_gb():.1f} GB", flush=True)

        buf = {k: [] for k in ("frame_idx", "obj_id", "x0", "y0", "w", "h", "area", "nbytes")}
        bits = []
        chunk_start = 0
        n_written = 0
        max_noncond = 0
        nonempty_last = 0
        t_prop = time.time()
        t_log = t_prop

        def flush(upto):
            nonlocal buf, bits, chunk_start, n_written
            arrs = {k: np.asarray(v, dtype=np.int64 if k == "nbytes" else np.int32) for k, v in buf.items()}
            arrs["bits"] = np.concatenate(bits) if bits else np.zeros(0, np.uint8)
            arrs["frame_range"] = np.array([chunk_start, upto], np.int32)
            with open(out / "masks" / f"chunk_{chunk_start:05d}.npz", "xb") as fh:
                np.savez_compressed(fh, **arrs)
            n_written += len(buf["frame_idx"])
            buf = {k: [] for k in buf}
            bits = []
            chunk_start = upto

        obj_ids_ref = list(range(len(prompts)))
        for frame_idx, obj_ids, video_res_masks in predictor.propagate_in_video(state):
            assert list(obj_ids) == obj_ids_ref
            mk = video_res_masks[:, 0] > 0.0                       # (N, H, W) bool, GPU
            area = mk.sum(dim=(1, 2)).cpu().numpy()
            rows = mk.any(dim=2).cpu().numpy()
            cols = mk.any(dim=1).cpu().numpy()
            nonempty_last = int((area > 0).sum())
            for i in np.flatnonzero(area > 0):
                ys, xs = np.flatnonzero(rows[i]), np.flatnonzero(cols[i])
                y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
                crop = mk[i, y0:y1, x0:x1].cpu().numpy()
                pb = np.packbits(crop.ravel())
                for k, v in (("frame_idx", frame_idx), ("obj_id", i), ("x0", x0), ("y0", y0),
                             ("w", x1 - x0), ("h", y1 - y0), ("area", int(area[i])), ("nbytes", pb.size)):
                    buf[k].append(v)
                bits.append(pb)
            if keep is not None:                                    # (b): drop memory nobody will read again
                lim = frame_idx - keep + 1
                for od in state["output_dict_per_obj"].values():
                    nc = od["non_cond_frame_outputs"]
                    for t in [t for t in nc if t < lim]:
                        del nc[t]
            max_noncond = max(max_noncond, max(len(od["non_cond_frame_outputs"])
                                               for od in state["output_dict_per_obj"].values()))
            if frame_idx + 1 - chunk_start >= a.chunk:
                flush(frame_idx + 1)
            if (frame_idx + 1) % a.log_every == 0 or frame_idx == n - 1:
                now = time.time()
                print(f"[prop] frame {frame_idx + 1}/{n}  nonempty {nonempty_last}/{len(prompts)}  "
                      f"{a.log_every / max(now - t_log, 1e-9):.2f} fps (avg {(frame_idx + 1) / (now - t_prop):.2f})  "
                      f"gpu alloc {torch.cuda.memory_allocated() / 1e9:.2f} / peak {torch.cuda.max_memory_allocated() / 1e9:.2f}"
                      f" / reserved {torch.cuda.max_memory_reserved() / 1e9:.2f} GB  rss {rss_gb():.1f} GB "
                      f"(peak {peak_rss_gb():.1f})  non_cond kept <= {max_noncond}", flush=True)
                t_log = now
        if chunk_start < n:
            flush(n)
        t_end = time.time()

    stats.update({
        "propagate_s": t_end - t_prop,
        "propagate_fps": n / (t_end - t_prop),
        "total_s": t_end - t0,
        "mask_records": n_written,
        "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "gpu_peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
        "host_peak_rss_gb": peak_rss_gb(),
        "max_non_cond_entries_per_obj": max_noncond,
        "lazy_frame_loads": (lazy.n_loads if a.mode == "stream" else None),
        "nonempty_masks_last_frame": nonempty_last,
    })
    with open(out / "stats.json", "x") as fh:
        json.dump(stats, fh, indent=1)
    print("[done]", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
