"""idtracker.ai session -> unified CSV  frame_id,track_id,cx,cy,w,h   (+ coordinate self-check, no scoring).

Run inside the container with the idtracker.ai env (unpickling the blobs needs the idtrackerai classes):
  /workspace/envs/idtrackerai/bin/python -I convert.py --session /workspace/runs/M01_idtrackerai/session_M01 \
      --out /workspace/runs/M01_idtrackerai/result.csv

Rules
- Positions: trajectories/trajectories.npy["trajectories"], shape (n_frames, 19, 2), original video pixels
  (idtracker.ai segments the full-resolution frame; `resolution_reduction` only shrinks the identification images).
  NaN = identity missing in that frame -> no row.
- track_id = idtracker.ai identity (1..19).
- frame_id = 4052512 + video frame index.
- Box: the blob that produced the trajectory point is looked up in preprocessing/list_of_blobs.pickle, replicating
  idtracker.ai's produce_output_dict (for every blob, for every (identity, centroid) in final_ids_and_centroids,
  last one wins).  If that blob carries exactly one identity (list(blob.final_identities) == [identity]) the
  blob's contour bounding box is used (cx, cy = box centre, w = x1 - x0 + 1, h = y1 - y0 + 1, pixel-index
  convention like idtracker.ai's centroids); otherwise (crossing blob shared by several identities, or no blob
  found) a fixed 45 x 37 box centred on the trajectory point.  Counts of each kind go to the stats JSON.
Refuses to overwrite existing outputs.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

FRAME0 = 4052512
FIXED_W, FIXED_H = 45.0, 37.0

ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True, help="idtracker.ai session folder (session_<name>)")
ap.add_argument("--out", required=True, help="result CSV path (must not exist)")
ap.add_argument("--v4", default="/workspace/data/v4_detections_window.csv")
ap.add_argument("--v4-min-score", type=float, default=0.35)
ap.add_argument("--max-frames", type=int, default=7200)
a = ap.parse_args()

sess = Path(a.session)
out = Path(a.out)
stats_path = out.with_name(out.stem + "_convert_stats.json")
for p in (out, stats_path):
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")

traj_dict = np.load(sess / "trajectories" / "trajectories.npy", allow_pickle=True).item()
traj = np.asarray(traj_dict["trajectories"], dtype=float)  # (n_frames, n_animals, 2)
n_frames, n_animals, _ = traj.shape
print(f"trajectories {traj.shape}, video {traj_dict.get('width')}x{traj_dict.get('height')}")

# ---- blob lookup (same iteration order as idtracker.ai's produce_output_dict) ----
from idtrackerai import ListOfBlobs  # noqa: E402

lob = ListOfBlobs.load(sess / "preprocessing" / "list_of_blobs.pickle")
assert len(lob.blobs_in_video) == n_frames, (len(lob.blobs_in_video), n_frames)
source = {}  # (frame, identity) -> (centroid, blob)
dup = 0
for f, blobs in enumerate(lob.blobs_in_video):
    for blob in blobs:
        for identity, centroid in blob.final_ids_and_centroids:
            if identity not in (None, 0):
                if (f, identity) in source:
                    dup += 1
                source[(f, identity)] = (centroid, blob)

kinds = Counter()
mismatch = 0
rows = []
for f in range(min(n_frames, a.max_frames)):
    for i in range(n_animals):
        x, y = traj[f, i]
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        identity = i + 1
        src = source.get((f, identity))
        box = None
        if src is None:
            kinds["fixed_no_blob"] += 1
        else:
            centroid, blob = src
            if abs(centroid[0] - x) > 1e-6 or abs(centroid[1] - y) > 1e-6:
                mismatch += 1
            ids = list(blob.final_identities)
            if len(ids) == 1 and ids[0] == identity:
                c = blob.contour
                x0, y0 = c.min(0)
                x1, y1 = c.max(0)
                box = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, float(x1 - x0 + 1), float(y1 - y0 + 1))
                kinds["blob_eroded" if getattr(blob, "pixels_are_from_eroded_blob", False) else "blob"] += 1
            else:
                kinds["fixed_shared_blob"] += 1
        if box is None:
            box = (float(x), float(y), FIXED_W, FIXED_H)
        rows.append((FRAME0 + f, identity, *box))

with out.open("x", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frame_id", "track_id", "cx", "cy", "w", "h"])
    for r in rows:
        w.writerow([r[0], r[1], f"{r[2]:.2f}", f"{r[3]:.2f}", f"{r[4]:.1f}", f"{r[5]:.1f}"])
print(f"wrote {len(rows)} rows -> {out}")

# ---- coordinate self-check against v4 detections (score >= 0.35): NOT a score ----
v4 = {}
with open(a.v4, newline="") as fh:
    for r in csv.DictReader(fh):
        if float(r["score"]) >= a.v4_min_score:
            v4.setdefault(int(r["frame_id"]), []).append((float(r["cx"]), float(r["cy"])))
by_frame = {}
for r in rows:
    by_frame.setdefault(r[0], []).append((r[2], r[3]))
dists = []
for fid, pts in by_frame.items():
    d = np.asarray(v4.get(fid, []))
    if len(d) == 0:
        continue
    p = np.asarray(pts)
    dd = np.sqrt(((p[:, None, :] - d[None, :, :]) ** 2).sum(-1)).min(1)
    dists.extend(dd.tolist())
dists = np.asarray(dists)
covered = range(FRAME0, FRAME0 + min(n_frames, a.max_frames))
per_frame = np.asarray([len(by_frame.get(fid, [])) for fid in covered])

with open(sess / "session.json") as fh:
    sj = json.load(fh)
keys = ["version", "number_of_animals", "intensity_ths", "area_ths", "use_bkg", "roi_list", "tracking_intervals",
        "resolution_reduction", "id_image_size", "median_body_length", "number_of_error_frames",
        "estimated_accuracy", "silhouette_score", "fragment_connectivity", "ratio_accumulated_images",
        "identity_transfer_succeeded", "velocity_threshold", "individual_fragments_stats", "timers",
        "accumulation_statistics_data"]
idt_self_report = {k: sj.get(k) for k in keys if k in sj}
if "accumulation_statistics_data" in idt_self_report:  # keep it small
    asd = idt_self_report.pop("accumulation_statistics_data") or {}
    idt_self_report["accumulation_statistics_keys"] = list(asd)
tracked = np.zeros(n_frames, bool)
for s, e in (sj.get("tracking_intervals") or [[0, n_frames]]):
    tracked[s:e] = True
finite = np.isfinite(traj[..., 0])

stats = {
    "session": str(sess),
    "rows": len(rows),
    "box_kinds": dict(kinds),
    "centroid_mismatch_vs_trajectories": mismatch,
    "identity_in_two_blobs_same_frame": dup,
    "frames_covered": [FRAME0, FRAME0 + min(n_frames, a.max_frames) - 1],
    "boxes_per_frame": {str(k): int(v) for k, v in sorted(Counter(per_frame.tolist()).items())},
    "boxes_per_frame_mean": float(per_frame.mean()),
    "selfcheck_v4_nearest_center_dist_px": {
        "n": int(dists.size),
        "median": float(np.median(dists)) if dists.size else None,
        "p90": float(np.percentile(dists, 90)) if dists.size else None,
        "frac_lt_10px": float((dists < 10).mean()) if dists.size else None,
    },
    "idtrackerai_self_report": {
        "estimated_accuracy": traj_dict.get("estimated_accuracy"),
        "fraction_identified_all_frames": float(traj_dict.get("fraction_identified", np.nan)),
        "fraction_identified_tracked_frames": float(finite[tracked].mean()),
        "silhouette_score": traj_dict.get("silhouette_score"),
        "fragment_connectivity": traj_dict.get("fragment_connectivity"),
        "body_length": traj_dict.get("body_length"),
        "session_json": idt_self_report,
    },
}
with stats_path.open("x") as fh:
    json.dump(stats, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
s = dict(stats)
s["idtrackerai_self_report"] = {k: v for k, v in stats["idtrackerai_self_report"].items() if k != "session_json"}
print(json.dumps(s, indent=1, default=str))
