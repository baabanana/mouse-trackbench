#!/usr/bin/env python3
"""M06: SAM 3.1 (Object Multiplex) official video predictor, text prompt "mouse", detect + track all instances.

Native output (per segment) : <out>/seg<NNN>.npz with one row per (frame, object):
    frame_k (global video frame index, 0-based), obj_id (SAM's id inside that segment), prob,
    x0, y0, x1, y1 (pixel extent of the mask, x1/y1 exclusive, original 1024x1024 coords), area (mask pixels),
    plus the mask cropped to [y0:y1, x0:x1] as packed bits (for mask-IoU stitching between segments).
Segments: frames [a, a+L) with a += L - overlap; each segment is a fresh session re-prompted with the text
on its first frame (SAM ids restart).  convert.py joins ids across segments by mask IoU on the overlap.

Usage (inside the container, under the GPU lock):
  run.py --frames-dir DIR_OF_00000.jpg --out NEW_DIR --start 0 --num-frames 900 --seg-len 900 --overlap 0
"""
import argparse, json, os, sys, time

import numpy as np
import psutil
import torch


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mem_str(proc):
    return (f"gpu_alloc={torch.cuda.memory_allocated()/2**30:.2f}G gpu_peak={torch.cuda.max_memory_allocated()/2**30:.2f}G "
            f"gpu_reserved={torch.cuda.memory_reserved()/2**30:.2f}G rss={proc.memory_info().rss/2**30:.1f}G")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--num-frames", type=int, required=True)
    ap.add_argument("--seg-len", type=int, required=True)
    ap.add_argument("--overlap", type=int, default=0)
    ap.add_argument("--ckpt", default="/workspace/methods/sam3/weights/sam3.1_multiplex.pt")
    ap.add_argument("--prompt", default="mouse")
    ap.add_argument("--max-num-objects", type=int, default=32)
    ap.add_argument("--offload-state-to-cpu", type=int, default=0)
    ap.add_argument("--use-fa3", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out)  # raises if it exists (never overwrite)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "x"), indent=1)
    proc = psutil.Process()

    from sam3.model_builder import build_sam3_predictor
    t0 = time.time()
    # Official SAM 3.1 entry point.  Defaults kept except:
    #  use_fa3=False      FlashAttention-3 is Hopper-only (RTX 3090 = sm_86) -> PyTorch SDPA path
    #  max_num_objects=32 builder default 16 < 19 mice in the arena (scene parameter; = 2 multiplex buckets)
    predictor = build_sam3_predictor(
        checkpoint_path=args.ckpt, version="sam3.1",
        use_fa3=bool(args.use_fa3), max_num_objects=args.max_num_objects,
    )
    log(f"model built in {time.time()-t0:.1f}s", mem_str(proc))
    # Workaround for an inconsistency in the official code at the pinned commit (31cb7e62): Sam3BasePredictor.start_session
    # always passes offload_state_to_cpu=... to model.init_state, but SAM 3.1's
    # Sam3MultiplexTrackingWithInteractivity.init_state does not take it -> TypeError on every start_session.
    # Drop that one keyword before the call; its value is the default False, so behaviour is unchanged.
    _orig_init_state = predictor.model.init_state
    def _init_state_compat(**kw):
        kw.pop("offload_state_to_cpu", None)
        return _orig_init_state(**kw)
    predictor.model.init_state = _init_state_compat

    end = args.start + args.num_frames
    step = args.seg_len - args.overlap
    assert step > 0
    seg_starts = list(range(args.start, end - args.overlap if args.overlap else end, step))
    seg_dir_root = os.path.join(args.out, "seg_frames")
    os.makedirs(seg_dir_root)
    timing = []
    for si, a in enumerate(seg_starts):
        b = min(a + args.seg_len, end)
        # segment frame folder = symlinks 00000.jpg.. -> global JPEGs (official "<frame_index>.jpg" folder input)
        sd = os.path.join(seg_dir_root, f"seg{si:03d}")
        os.makedirs(sd)
        for i, k in enumerate(range(a, b)):
            os.symlink(os.path.join(args.frames_dir, f"{k:05d}.jpg"), os.path.join(sd, f"{i:05d}.jpg"))
        torch.cuda.reset_peak_memory_stats()
        ts = time.time()
        sess = predictor.handle_request(dict(
            type="start_session", resource_path=sd,
            offload_video_to_cpu=True,                       # frames (fp16 1008^2) in CPU RAM, not on the GPU
            # (no offload_state_to_cpu: SAM 3.1's Sam3MultiplexTrackingWithInteractivity.init_state has no such option;
            #  passing it crashed the first full attempt 2026-11-26T19:01Z - fixed by the coordinator)
        ))["session_id"]
        predictor.handle_request(dict(type="add_prompt", session_id=sess, frame_index=0, text=args.prompt))
        log(f"seg {si} frames [{a},{b}) session started + prompted in {time.time()-ts:.1f}s", mem_str(proc))

        rows, bits, offs = [], [], [0]
        n_done, tp = 0, time.time()
        for resp in predictor.handle_stream_request(dict(
                type="propagate_in_video", session_id=sess, propagation_direction="forward",
                evict_cached_frame_outputs=True)):
            fi = resp["frame_index"]
            o = resp["outputs"]
            ids = np.asarray(o["out_obj_ids"]); probs = np.asarray(o["out_probs"])
            masks = o["out_binary_masks"]
            masks = masks.cpu().numpy() if torch.is_tensor(masks) else np.asarray(masks)
            for j in range(len(ids)):
                m = masks[j]
                ys = np.flatnonzero(m.any(1)); xs = np.flatnonzero(m.any(0))
                if len(ys) == 0:
                    continue
                y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
                crop = m[y0:y1, x0:x1]
                rows.append((a + fi, int(ids[j]), float(probs[j]), x0, y0, x1, y1, int(crop.sum())))
                pb = np.packbits(crop.reshape(-1)); bits.append(pb); offs.append(offs[-1] + len(pb))
            n_done += 1
            if n_done % 100 == 0:
                el = time.time() - tp
                log(f"  seg {si} {n_done}/{b-a} frames {n_done/el:.2f} fps, objs_this_frame={len(ids)}", mem_str(proc))
        el = time.time() - tp
        predictor.handle_request(dict(type="close_session", session_id=sess))
        r = np.array(rows, dtype=np.float64).reshape(-1, 8)
        np.savez_compressed(os.path.join(args.out, f"seg{si:03d}.npz"),
                            rows=r, cols=np.array(["frame_k", "obj_id", "prob", "x0", "y0", "x1", "y1", "area"]),
                            bits=np.concatenate(bits) if bits else np.zeros(0, np.uint8), offs=np.array(offs, np.int64),
                            seg=np.array([si, a, b]))
        timing.append(dict(seg=si, a=a, b=b, frames=n_done, propagate_s=round(el, 1), fps=round(n_done / el, 3),
                           peak_gpu_alloc_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                           rss_GB=round(proc.memory_info().rss / 2**30, 1), rows=len(rows)))
        log(f"seg {si} done: {timing[-1]}")
        json.dump(timing, open(os.path.join(args.out, f"timing_seg{si:03d}.json"), "x"), indent=1)
    log("ALL DONE", f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
