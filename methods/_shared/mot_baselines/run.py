#!/usr/bin/env python3
"""G01 / G02 / G03: generic MOT baselines (boxmot ByteTrack / BoT-SORT / OC-SORT) on the v4 detector boxes.

Reads the video frame by frame (frame k of the video = frame_id FRAME0 + k) and the v4
detections of the same window (all boxes, score >= 0.2, class forced to 0), feeds them to
the boxmot tracker with its DEFAULT parameters, and writes the unified result CSV

    frame_id,track_id,cx,cy,w,h

using the boxes returned by the tracker (not the raw detections).  Also runs the coordinate
self-check against the v4 detections with score >= 0.35 (not a score, only a sanity check).

Run with the common3 interpreter; do not install anything into it.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# CPU threads <= 16 (cluster rule); must be set before numpy / torch / cv2 are imported
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "16")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FRAME0 = 4052512          # frame_id of video frame 0
N_FRAMES_FULL = 7200      # 4 minutes at 30 fps
IMG = 1024
CHECK_SCORE = 0.35        # self-check uses the v4 tracker's own threshold


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracker", required=True, choices=["bytetrack", "botsort", "ocsort"])
    ap.add_argument("--video", required=True)
    ap.add_argument("--dets", required=True, help="v4_detections_window.csv")
    ap.add_argument("--out", required=True, help="output directory (must not already hold a result)")
    ap.add_argument("--max-frames", type=int, default=N_FRAMES_FULL)
    ap.add_argument("--reid-weights", default=None, help="boxmot ReID weights (.pt); botsort only")
    ap.add_argument("--no-reid", action="store_true", help="botsort without appearance features")
    ap.add_argument("--reid-device", default="cuda:0")
    ap.add_argument("--log-every", type=int, default=300)
    return ap.parse_args()


def load_detections(path, n_frames):
    """frame k -> float32 array (n, 6) = x1,y1,x2,y2,score,cls  (cls = 0)."""
    df = pd.read_csv(path, usecols=["frame_id", "detection_id", "score", "cx", "cy", "w", "h"])
    df = df[(df.frame_id >= FRAME0) & (df.frame_id < FRAME0 + n_frames)]
    df = df.sort_values(["frame_id", "detection_id"], kind="stable")
    assert len(df) > 0, "no detections in the window"
    assert df.score.min() >= 0.2 - 1e-6, f"unexpected score floor {df.score.min()}"
    out = {}
    for fid, g in df.groupby("frame_id", sort=True):
        cx, cy, w, h = (g[c].to_numpy(np.float64) for c in ("cx", "cy", "w", "h"))
        arr = np.column_stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2,
                               g.score.to_numpy(np.float64), np.zeros(len(g))]).astype(np.float32)
        out[int(fid) - FRAME0] = arr
    return out, df


def build_tracker(args):
    import boxmot
    from boxmot import create_tracker
    info = {"boxmot": boxmot.__version__}
    if args.tracker in ("bytetrack", "ocsort"):
        # boxmot 26.0.0 ByteTrack / OcSort have no frame_rate argument: lifetimes are counted
        # directly in frames (ByteTrack max_lost_frames=30 == old frame_rate=30, track_buffer=30;
        # OcSort max_age=30).
        tr = create_tracker(args.tracker)
        info["reid"] = None
    else:
        from boxmot import ReIDConfig
        if args.no_reid:
            tr = create_tracker("botsort", use_embeddings=False)
            info["reid"] = None
        else:
            w = Path(args.reid_weights).resolve()
            assert w.is_file(), f"ReID weights missing: {w}"
            tr = create_tracker("botsort", reid=ReIDConfig(model=w, device=args.reid_device))
            info["reid"] = {"weights": str(w), "device": args.reid_device}
    info["tracker_class"] = type(tr).__name__
    info["config"] = tr.config.to_dict()
    for name in ("kalman_config", "kalman_noise_config"):
        v = getattr(tr, name, None)
        if v is not None:
            info[name] = repr(v)
    info["cmc"] = None if getattr(tr, "cmc", None) is None else type(tr.cmc).__name__
    return tr, info


def selfcheck(res, det_df, n_frames):
    """Pair every tracker box with the nearest v4 detection (score >= 0.35) of the same frame."""
    d = det_df[det_df.score >= CHECK_SCORE]
    det_by_frame = {int(f): g[["cx", "cy"]].to_numpy(np.float64) for f, g in d.groupby("frame_id")}
    dists, unpaired = [], 0
    for fid, g in res.groupby("frame_id"):
        c = g[["cx", "cy"]].to_numpy(np.float64)
        dc = det_by_frame.get(int(fid))
        if dc is None or len(dc) == 0:
            unpaired += len(c)
            continue
        dm = np.sqrt(((c[:, None, :] - dc[None, :, :]) ** 2).sum(-1))
        dists.append(dm.min(1))
    dist = np.concatenate(dists) if dists else np.array([np.nan])

    def dist_stats(a):
        q = np.nanpercentile(a, [50, 90, 99])
        return {"median": float(q[0]), "p90": float(q[1]), "p99": float(q[2]),
                "frac_lt10": float((a < 10).mean())}

    def count_stats(a):
        q = np.percentile(a, [0, 5, 25, 50, 75, 95, 100])
        return {"min": float(q[0]), "p5": float(q[1]), "p25": float(q[2]), "median": float(q[3]),
                "p75": float(q[4]), "p95": float(q[5]), "max": float(q[6]), "mean": float(np.mean(a))}

    frames = np.arange(FRAME0, FRAME0 + n_frames)
    n_res = res.groupby("frame_id").size().reindex(frames, fill_value=0).to_numpy()
    n_det = d.groupby("frame_id").size().reindex(frames, fill_value=0).to_numpy()
    out = {
        "pair_distance_px": dist_stats(dist),
        "result_boxes_without_det035_in_frame": int(unpaired),
        "result_boxes_per_frame": count_stats(n_res),
        "det035_boxes_per_frame": count_stats(n_det),
        "frames_with_zero_result_boxes": int((n_res == 0).sum()),
        "n_result_rows": int(len(res)),
        "n_unique_track_ids": int(res.track_id.nunique()),
        "frame_id_min": int(res.frame_id.min()), "frame_id_max": int(res.frame_id.max()),
        "cx_range": [float(res.cx.min()), float(res.cx.max())],
        "cy_range": [float(res.cy.min()), float(res.cy.max())],
        "w_median": float(res.w.median()), "h_median": float(res.h.median()),
    }
    out["pass_median_lt10"] = bool(out["pair_distance_px"]["median"] < 10)
    return out


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)      # run.sh may have created it for run.log / done
    for f in ("result.csv", "params.json", "selfcheck.json"):
        if (out / f).exists():                  # never overwrite an existing run
            sys.exit(f"refusing to overwrite {out / f}; use a new output directory")
    n_frames = args.max_frames

    import torch
    t_start = time.time()
    dets, det_df = load_detections(args.dets, n_frames)
    print(f"[load] detections {len(det_df)} rows, frames with dets {len(dets)}/{n_frames}, "
          f"{time.time() - t_start:.1f}s", flush=True)

    tracker, info = build_tracker(args)
    info.update({
        "argv": sys.argv, "n_frames": n_frames, "frame0": FRAME0,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "cv2": cv2.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "cuda": torch.cuda.is_available(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    })
    print("[tracker]", json.dumps(info, indent=1, default=str), flush=True)
    (out / "params.json").write_text(json.dumps(info, indent=1, default=str))

    cap = cv2.VideoCapture(args.video)
    assert cap.isOpened(), f"cannot open {args.video}"
    vid_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[video] frames={vid_n} fps={vid_fps} size={cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x"
          f"{cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}", flush=True)
    assert vid_n >= n_frames, f"video has {vid_n} frames < {n_frames}"

    empty = np.zeros((0, 6), np.float32)
    rows = []
    t_dec = t_trk = 0.0
    t0 = time.time()
    for k in range(n_frames):
        a = time.time()
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"video ended at frame {k}")
        assert frame.shape == (IMG, IMG, 3), frame.shape
        b = time.time()
        tr = tracker.update(dets.get(k, empty), frame)     # (M, 8): x1 y1 x2 y2 id conf cls ind
        c = time.time()
        t_dec += b - a
        t_trk += c - b
        tr = np.asarray(tr, np.float64)
        if tr.size:
            assert tr.ndim == 2 and tr.shape[1] == 8, f"unexpected tracker output shape {tr.shape}"
        else:
            tr = tr.reshape(0, 8)
        if len(tr):
            fid = FRAME0 + k
            x1, y1, x2, y2 = tr[:, 0], tr[:, 1], tr[:, 2], tr[:, 3]
            rows.append(np.column_stack([np.full(len(tr), fid), tr[:, 4],
                                         (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]))
        if (k + 1) % args.log_every == 0 or k + 1 == n_frames:
            el = time.time() - t0
            print(f"[run] frame {k + 1}/{n_frames}  {((k + 1) / el):.1f} fps  elapsed {el:.0f}s  "
                  f"(decode {t_dec:.0f}s, track {t_trk:.0f}s)  rows {sum(len(r) for r in rows)}", flush=True)
    extra = cap.read()[0]
    cap.release()
    wall = time.time() - t0

    res = pd.DataFrame(np.vstack(rows), columns=["frame_id", "track_id", "cx", "cy", "w", "h"])
    res["frame_id"] = res.frame_id.astype(np.int64)
    res["track_id"] = res.track_id.astype(np.int64)
    assert not res.duplicated(["frame_id", "track_id"]).any(), "duplicate (frame_id, track_id)"
    assert np.isfinite(res[["cx", "cy", "w", "h"]].to_numpy()).all()
    res.to_csv(out / "result.csv", index=False, float_format="%.3f")
    print(f"[out] {out / 'result.csv'}  rows={len(res)}", flush=True)

    sc = selfcheck(res, det_df, n_frames)
    sc.update({"tracker": args.tracker, "n_frames": n_frames, "wall_s": wall,
               "decode_s": t_dec, "track_s": t_trk, "fps": n_frames / wall,
               "video_has_more_frames_after_window": bool(extra)})
    (out / "selfcheck.json").write_text(json.dumps(sc, indent=1))
    print("[selfcheck]", json.dumps(sc, indent=1), flush=True)
    print("[done]", "OK" if sc["pass_median_lt10"] else "SELFCHECK FAILED (median pair distance >= 10 px)",
          flush=True)
    return 0 if sc["pass_median_lt10"] else 3


if __name__ == "__main__":
    sys.exit(main())
