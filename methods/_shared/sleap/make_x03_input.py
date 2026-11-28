#!/usr/bin/env python3
"""X03: v4 detections (box + 8 keypoints) -> untracked SLEAP predictions .slp for track-only mode.

* window: frame_id 4052512 .. 4052512+N-1 (frame index k = frame_id - 4052512 of
  /workspace/data/rec1_0000-0400.mp4); detections with score >= 0.35 (the v4 tracker's own threshold);
* each detection -> PredictedInstance on the same 8-node skeleton as M03 (nose, left_ear, right_ear, neck,
  back, tail_base, head, lumbar), point_scores = the v4 keypoint scores, score = the v4 box score;
* keypoints with score < 0.2 -> missing (NaN);
* no tracks.  Frames with no detection get no LabeledFrame (none in this window).

Writes <out>.slp (refuses to overwrite) and prints counts.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sleap_io as sio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_dataset import make_skeleton, NODES  # noqa: E402  (same skeleton as M03's training data)

FRAME0 = 4052512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", default="/workspace/data/v4_detections_window.csv")
    ap.add_argument("--video", default="/workspace/data/rec1_0000-0400.mp4")
    ap.add_argument("--out", required=True, help="output .slp")
    ap.add_argument("--n-frames", type=int, default=7200)
    ap.add_argument("--min-score", type=float, default=0.35)
    ap.add_argument("--min-kp-score", type=float, default=0.2)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")

    df = pd.read_csv(a.dets)
    df = df[(df.frame_id >= FRAME0) & (df.frame_id < FRAME0 + a.n_frames) & (df.score >= a.min_score)]
    df = df.sort_values(["frame_id", "detection_id"], kind="stable")
    skel = make_skeleton()
    assert [n.name for n in skel.nodes] == NODES
    video = sio.Video.from_filename(a.video)
    assert video.shape[0] >= a.n_frames and tuple(video.shape[1:3]) == (1024, 1024), video.shape
    xs = df[[f"{n}_x" for n in NODES]].to_numpy(np.float64)
    ys = df[[f"{n}_y" for n in NODES]].to_numpy(np.float64)
    ss = df[[f"{n}_score" for n in NODES]].to_numpy(np.float64)
    st = collections.Counter()
    lfs = []
    fids = df.frame_id.to_numpy()
    scores = df.score.to_numpy(np.float64)
    starts = np.flatnonzero(np.r_[True, fids[1:] != fids[:-1]])
    ends = np.r_[starts[1:], len(fids)]
    for s0, e0 in zip(starts, ends):
        k = int(fids[s0]) - FRAME0
        insts = []
        for i in range(s0, e0):
            pts = np.stack([xs[i], ys[i]], axis=1)
            miss = ss[i] < a.min_kp_score
            pts[miss] = np.nan
            nvis = int((~miss).sum())
            st[f"visible_{nvis}"] += 1
            insts.append(sio.PredictedInstance.from_numpy(points_data=pts, skeleton=skel,
                                                          point_scores=ss[i].copy(), score=float(scores[i])))
        lfs.append(sio.LabeledFrame(video=video, frame_idx=k, instances=insts))
        st["instances"] += len(insts)
    labels = sio.Labels(labeled_frames=lfs, videos=[video], skeletons=[skel], tracks=[],
                        provenance={"source": a.dets, "min_score": a.min_score, "min_kp_score": a.min_kp_score,
                                    "frame0": FRAME0, "made_by": "trackbench methods/sleap/make_x03_input.py"})
    labels.save(str(out))
    info = {"out": str(out), "frames": len(lfs), "frame_idx_range": [lfs[0].frame_idx, lfs[-1].frame_idx],
            "counts": dict(sorted(st.items()))}
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
