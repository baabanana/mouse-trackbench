"""M04: build a DeepLabCut 3.0.2 multi-animal project from our YOLO-pose 8-point dataset.

Run inside container trackbench with /workspace/envs/dlc:
  python make_project.py --data <yolo_pose8_v4 dir> --workdir /workspace/runs/M04_dlc/project --video <video for video_sets>

- individuals = individual1..N, N = max mice in one train/val image (the dataset has no identities;
  mice are assigned to individuals in label-file order).
- multianimalbodyparts = our 8 keypoints, no uniquebodyparts.
- Images are symlinked (not copied) into labeled-data/pose8_train and labeled-data/pose8_val;
  the source dataset is read only.
- Keypoints with YOLO visibility v == 0 are unlabeled (NaN). v = 1 and v = 2 are both kept as labeled.
- Split = the dataset's own train / val split (test not used), passed as trainIndices / testIndices.
- Two shuffles with the same split and the project default net (default_net_type, resnet_50 for a
  PyTorch multi-animal project): shuffle 1 = short timing probe, shuffle 2 = main training.
- Nothing existing is overwritten: the work dir must not exist.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

KPTS = ["nose", "left_ear", "right_ear", "neck", "back", "tail_base", "head", "lumbar"]
SKELETON = [["nose", "head"], ["left_ear", "head"], ["right_ear", "head"], ["head", "neck"],
            ["neck", "back"], ["back", "lumbar"], ["lumbar", "tail_base"]]
SCORER = "tb"


def read_split(data: Path, split: str):
    imgs = sorted((data / split / "images").iterdir())
    rows = []
    vis_counts = {0: 0, 1: 0, 2: 0}
    for img in imgs:
        w, h = Image.open(img).size
        lab = data / split / "labels" / (img.stem + ".txt")
        mice = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                v = line.split()
                if not v:
                    continue
                vals = np.array(list(map(float, v[5:])), dtype=float).reshape(-1, 3)
                assert vals.shape[0] == len(KPTS), (lab, vals.shape)
                xy = np.full((len(KPTS), 2), np.nan)
                for k, (x, y, vis) in enumerate(vals):
                    vis_counts[int(round(vis))] = vis_counts.get(int(round(vis)), 0) + 1
                    if vis > 0:
                        xy[k] = (x * w, y * h)
                mice.append(xy)
        rows.append((img, (w, h), mice))
    return rows, vis_counts


def build_df(rows, folder: str, n_ind: int) -> pd.DataFrame:
    inds = [f"individual{i + 1}" for i in range(n_ind)]
    cols = pd.MultiIndex.from_product([[SCORER], inds, KPTS, ["x", "y"]],
                                      names=["scorer", "individuals", "bodyparts", "coords"])
    index = pd.MultiIndex.from_tuples([("labeled-data", folder, img.name) for img, _, _ in rows])
    arr = np.full((len(rows), len(cols)), np.nan)
    for r, (_, _, mice) in enumerate(rows):
        for i, xy in enumerate(mice):
            arr[r, i * len(KPTS) * 2:(i + 1) * len(KPTS) * 2] = xy.reshape(-1)
    return pd.DataFrame(arr, index=index, columns=cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--video", required=True)
    a = ap.parse_args()
    data, workdir = Path(a.data), Path(a.workdir)
    if workdir.exists():
        raise SystemExit(f"exists: {workdir}")
    workdir.mkdir(parents=True)

    import deeplabcut
    from deeplabcut.utils import auxiliaryfunctions

    splits = {s: read_split(data, s) for s in ("train", "val")}
    n_ind = max(len(m) for s in splits.values() for _, _, m in s[0])
    stats = {s: {"images": len(r), "mice": sum(len(m) for _, _, m in r),
                 "max_mice": max(len(m) for _, _, m in r), "vis_counts": vc,
                 "sizes": pd.Series([f"{w}x{h}" for _, (w, h), _ in r]).value_counts().to_dict()}
             for s, (r, vc) in splits.items()}
    stats["n_individuals"] = n_ind
    print(json.dumps(stats, indent=1))

    cfg_path = deeplabcut.create_new_project("M04pose8", SCORER, [a.video], working_directory=str(workdir),
                                             copy_videos=False, multianimal=True)
    cfg_path = Path(cfg_path)
    proj = cfg_path.parent
    print("config:", cfg_path)

    video_sets = {a.video: {"crop": "0, 1024, 0, 1024"}}
    for s, (rows, _) in splits.items():
        folder = f"pose8_{s}"
        # placeholder video path: DLC finds labeled-data/<video stem>/ through video_sets keys
        video_sets[str(proj / "videos" / f"{folder}.mp4")] = {"crop": "0, 1024, 0, 1024"}
        d = proj / "labeled-data" / folder
        d.mkdir(parents=True)
        for img, _, _ in rows:
            os.symlink(img, d / img.name)
        df = build_df(rows, folder, n_ind)
        df.to_hdf(d / f"CollectedData_{SCORER}.h5", key="df_with_missing", mode="w")
        df.to_csv(d / f"CollectedData_{SCORER}.csv")

    auxiliaryfunctions.edit_config(str(cfg_path), {
        "individuals": [f"individual{i + 1}" for i in range(n_ind)],
        "multianimalbodyparts": KPTS,
        "uniquebodyparts": [],
        "skeleton": SKELETON,
        "video_sets": video_sets,
    })
    cfg = auxiliaryfunctions.read_config(str(cfg_path))
    print("engine:", cfg.get("engine"), "default_net_type:", cfg.get("default_net_type"),
          "default_track_method:", cfg.get("default_track_method"), "pcutoff:", cfg.get("pcutoff"))

    # Same order as merge_annotateddatasets: concat then sort_index.
    merged = pd.concat([pd.read_hdf(proj / "labeled-data" / f"pose8_{s}" / f"CollectedData_{SCORER}.h5")
                        for s in ("train", "val")]).sort_index()
    folders = merged.index.get_level_values(1)
    train_idx = [int(i) for i in np.flatnonzero(folders == "pose8_train")]
    test_idx = [int(i) for i in np.flatnonzero(folders == "pose8_val")]
    print("train/test:", len(train_idx), len(test_idx))

    deeplabcut.create_training_dataset(str(cfg_path), Shuffles=[1, 2],
                                       trainIndices=[train_idx, train_idx], testIndices=[test_idx, test_idx],
                                       net_type=None, userfeedback=False)
    # trainingsetindex 0 must point at the fraction of our split (DLC rounds 1237/1379 to 0.9);
    # create_training_dataset does not update TrainingFraction (default [0.95]) for custom indices.
    frac = round(len(train_idx) / (len(train_idx) + len(test_idx)), 2)
    auxiliaryfunctions.edit_config(str(cfg_path), {"TrainingFraction": [frac]})
    (workdir / "make_project.json").write_text(json.dumps({"config": str(cfg_path), **stats}, indent=1))
    print("done", cfg_path)


if __name__ == "__main__":
    main()
