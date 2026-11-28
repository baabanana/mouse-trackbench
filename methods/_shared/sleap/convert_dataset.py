#!/usr/bin/env python3
"""M03: our 8-point YOLO-pose dataset -> SLEAP .slp (train and val separately; test is not used).

Reads each split with sleap-io's official Ultralytics reader (sio.load_ultralytics), then:

* skeleton: node names from data.yaml `keypoints` (the reader would call them point_0..7), plus a
  tree of edges (only used for drawing / bottom-up PAFs) and the left/right ear symmetry that
  data.yaml's flip_idx [0,2,1,3,4,5,6,7] encodes;
* drops the reader's synthetic tracks (it names instances track_0, track_1, ... by line order, which
  is not an identity and would make the config generator think the data has identity classes);
* YOLO visibility 0 -> missing point (NaN), 1/2 -> visible (the reader's rule, unchanged);
* drops instances with no visible point (none expected, counted);
* resizes every non-1024x1024 image to 1024x1024 (square images only: 2048, 2000 and 640 px) and
  scales its keypoints by the same factor.  This is what the v4 detector's training saw too
  (ultralytics imgsz=1024 resizes the long side to 1024, up or down), and it keeps SLEAP from padding
  every frame to 2048x2048.  The resized copies are written as new PNG files under --out; the
  dataset itself is read-only and the 1024 px images are referenced in place.

Writes <out>/{train,val}.slp (frames referenced, not embedded) and <out>/convert_dataset.json.
Refuses to overwrite anything.
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import sleap_io as sio

NODES = ["nose", "left_ear", "right_ear", "neck", "back", "tail_base", "head", "lumbar"]
EDGES = [("nose", "head"), ("head", "left_ear"), ("head", "right_ear"), ("head", "neck"),
         ("neck", "back"), ("back", "lumbar"), ("lumbar", "tail_base")]
SYMMETRIES = [("left_ear", "right_ear")]
TARGET = 1024


def make_skeleton():
    nodes = [sio.Node(n) for n in NODES]
    by = {n.name: n for n in nodes}
    edges = [sio.Edge(by[a], by[b]) for a, b in EDGES]
    syms = [sio.Symmetry({by[a], by[b]}) for a, b in SYMMETRIES]
    return sio.Skeleton(nodes=nodes, edges=edges, symmetries=syms, name="mouse8")


def convert_split(ds, split, out, skel):
    labels = sio.load_ultralytics(str(ds), split=split, skeleton=skel)
    img_dir = out / "images_1024" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    st = collections.Counter()
    sizes = collections.Counter()
    lfs, videos = [], []
    for lf in labels.labeled_frames:
        fn = lf.video.filename
        if isinstance(fn, (list, tuple)):          # single-image ImageVideo keeps a 1-element list
            assert len(fn) == 1, fn
            fn = fn[0]
        img = lf.video[lf.frame_idx]
        h, w = img.shape[:2]
        sizes[f"{w}x{h}"] += 1
        s = 1.0
        if (h, w) != (TARGET, TARGET):
            if h != w:
                raise SystemExit(f"non-square image {fn}: {w}x{h}")
            s = TARGET / float(h)
            interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
            im = img[..., 0] if (img.ndim == 3 and img.shape[2] == 1) else img
            im2 = cv2.resize(im, (TARGET, TARGET), interpolation=interp)
            if im2.ndim == 3 and im2.shape[2] == 3:
                im2 = cv2.cvtColor(im2, cv2.COLOR_RGB2BGR)   # sleap-io returns RGB
            newp = img_dir / (Path(fn).stem + ".png")
            if newp.exists():
                raise SystemExit(f"refusing to overwrite {newp}")
            if not cv2.imwrite(str(newp), im2):
                raise SystemExit(f"failed to write {newp}")
            video = sio.Video.from_filename(str(newp))
            st["resized"] += 1
        else:
            video = sio.Video.from_filename(fn)
        insts = []
        for inst in lf.instances:
            pts = inst.numpy()[:, :2].astype(np.float64)
            vis = np.isfinite(pts).all(axis=1)
            if vis.sum() == 0:
                st["dropped_no_visible_point"] += 1
                continue
            insts.append(sio.Instance.from_numpy(pts * s, skeleton=skel))   # no track
            st["instances"] += 1
            st["visible_points"] += int(vis.sum())
            st["missing_points"] += int((~vis).sum())
        if not insts:
            st["frames_without_instances"] += 1
        lfs.append(sio.LabeledFrame(video=video, frame_idx=0, instances=insts))
        videos.append(video)
        st["frames"] += 1
    new = sio.Labels(labeled_frames=lfs, videos=videos, skeletons=[skel], tracks=[],
                     provenance={"source": str(ds), "split": split,
                                 "converted_by": "trackbench methods/sleap/convert_dataset.py",
                                 "resized_to": TARGET})
    dst = out / f"{split}.slp"
    if dst.exists():
        raise SystemExit(f"refusing to overwrite {dst}")
    new.save(str(dst))
    # reload check
    back = sio.load_slp(str(dst))
    n_inst = sum(len(f.instances) for f in back.labeled_frames)
    shapes = collections.Counter(tuple(v.shape[1:3]) for v in back.videos[:50])
    info = dict(st)
    info.update({"split": split, "slp": str(dst), "orig_sizes": dict(sizes),
                 "reload_frames": len(back.labeled_frames), "reload_instances": n_inst,
                 "reload_tracks": len(back.tracks), "video_shapes_first50": {str(k): v for k, v in shapes.items()}})
    assert n_inst == st["instances"] and len(back.tracks) == 0
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="<pose8-v4-full>/yolo_pose8_v4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    js = out / "convert_dataset.json"
    if js.exists():
        raise SystemExit(f"refusing to overwrite {js}")
    skel = make_skeleton()
    res = {"sleap_io": sio.__version__, "dataset": a.dataset, "nodes": NODES, "edges": EDGES,
           "symmetries": SYMMETRIES, "splits": {}}
    for sp in a.splits:
        res["splits"][sp] = convert_split(Path(a.dataset), sp, out, skel)
        print(json.dumps(res["splits"][sp]), flush=True)
    js.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
