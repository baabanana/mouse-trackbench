"""Score one method's result on the rec1 gold (0:00-4:00) the same way for every method.

usage: TRACKBENCH_KIT=<data package>/eval_kit python -I eval/score.py RESULT.csv OUT_DIR [--label NAME]   (OUT_DIR must not exist)

RESULT.csv: frame_id, track_id, cx, cy, w, h [, mouse_id]   pixel space of the video (1024x1024); mouse_id = public card code

1. check the file (columns, frame range, duplicates, boxes per frame)            -> OUT_DIR/check.json
2. the data package's eval kit as given (rekey_eval.py with -I, from the output's parent directory)
     with mouse_id: OUT_DIR/direct/       without: OUT_DIR/anon/ (tracker metrics only)
3. without mouse_id (anonymous ids, e.g. idtracker.ai / TRex / plain MOT): post-hoc optimal one-to-one mapping
   track_id -> RFID tag by overlap on the gold trajectory (gold_tracks_0000-0400.csv, through the kit's box match),
   Hungarian on the overlap counts; unmapped tracks get mouse_id "unknown"; then the kit again -> OUT_DIR/posthoc/.
   This uses the answer key to name the tracks, so it is OPTIMISTIC ("事后最优对应"). Also reports the many-to-one
   purity (every track takes its majority tag), an upper bound for a perfect re-identification of fragments.
4. OUT_DIR/row.json: the numbers for the summary table.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

KIT = os.environ.get("TRACKBENCH_KIT", "")          # <data package>/eval_kit (rec1-identity-gold-4min-v1)
KIT_PY = os.environ.get("TRACKBENCH_KIT_PY", sys.executable)   # a Python with numpy + pandas for rekey_eval / idgold
F0, F1 = 4052512, 4059711
UNKNOWN = {"unknown", "", "nan", "none", "null", "missing"}


def run_kit(result, out):
    if not KIT or not os.path.exists(f"{KIT}/rekey_eval.py"):
        sys.exit("set TRACKBENCH_KIT to the eval_kit directory of the data package")
    p = subprocess.run([KIT_PY, "-I", f"{KIT}/rekey_eval.py", os.path.abspath(result), os.path.abspath(out)],
                       cwd=os.path.dirname(os.path.abspath(out)), capture_output=True, text=True)
    open(os.path.abspath(out) + ".log", "w").write(p.stdout + "\n--- stderr\n" + p.stderr)
    if p.returncode:
        sys.exit(f"rekey_eval failed ({p.returncode}), see {out}.log")
    return json.load(open(f"{out}/summary.json"))


def numbers(d):
    m = json.load(open(f"{d}/metrics/metrics.json"))
    t = m["tracker"]["overall"]; s = json.load(open(f"{d}/summary.json"))
    r = {"letter_acc": t["letter_accuracy"]["rate"], "letter_n": t["letter_accuracy"]["n"],
         "question_acc": t["question_accuracy"]["rate"],
         "swap": t["error_shares"]["swap"]["rate"], "broken": t["error_shares"]["broken"]["rate"],
         "false_continue": t["error_shares"]["false_continue"]["rate"],
         "matched_share": s["matched_share"], "boxes_per_frame": s["new_boxes_per_frame"],
         "item_matched": s.get("item_matched", 0), "item_unmatched": s.get("item_unmatched", 0)}
    i = m.get("identity", {})
    if i.get("available"):
        o = i["overall"]
        r.update(id_lenient=o["lenient"]["rate"], id_strict=o["strict"]["rate"], id_coverage=o["coverage"]["rate"])
    if "per_frame_gold" in s:
        g = s["per_frame_gold"]; r.update(per_frame=g["agree"] / g["rows"], per_frame_rows=g["rows"],
                                          per_frame_other=g["other_tag"] / g["rows"], per_frame_nobox=g["no_box"] / g["rows"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result"); ap.add_argument("out"); ap.add_argument("--label", default="")
    a = ap.parse_args()
    os.makedirs(a.out)
    df = pd.read_csv(a.result, dtype={"mouse_id": str})
    need = ["frame_id", "track_id", "cx", "cy", "w", "h"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        sys.exit(f"missing columns {miss}")
    win = df[(df.frame_id >= F0) & (df.frame_id <= F1)]
    per = win.groupby("frame_id").size()
    check = {"label": a.label, "result": os.path.basename(a.result), "rows": int(len(df)), "rows_in_window": int(len(win)),
             "frames_with_boxes": int(per.size), "frames_in_window": F1 - F0 + 1,
             "boxes_per_frame": per.describe().round(2).to_dict(),
             "dup_frame_track": int(win.duplicated(["frame_id", "track_id"]).sum()),
             "tracks": int(win.track_id.nunique()), "has_mouse_id": "mouse_id" in df.columns,
             "nan_boxes": int(win[["cx", "cy", "w", "h"]].isna().any(axis=1).sum()),
             "x_range": [float(win.cx.min()), float(win.cx.max())], "y_range": [float(win.cy.min()), float(win.cy.max())],
             "wh_median": [float(win.w.median()), float(win.h.median())]}
    json.dump(check, open(f"{a.out}/check.json", "w"), indent=1)
    if check["dup_frame_track"] or check["nan_boxes"]:
        sys.exit(f"bad result file: {check}")

    row = {"label": a.label, "result": os.path.basename(a.result), "tracks": check["tracks"]}
    if check["has_mouse_id"]:
        run_kit(a.result, f"{a.out}/direct"); row["mode"] = "own_ids"; row.update(numbers(f"{a.out}/direct"))
    else:
        run_kit(a.result, f"{a.out}/anon"); row["mode"] = "posthoc"
        row.update(numbers(f"{a.out}/anon"))
        # post-hoc mapping on the gold trajectory
        g = pd.read_csv(f"{KIT}/gold_tracks_0000-0400.csv", dtype={"tag": str})
        bm = pd.read_csv(f"{a.out}/anon/box_match.csv")
        m = g.merge(bm.rename(columns={"old_track": "track_id"}), on=["frame_id", "track_id"], how="left")
        hit = m[m.new_track.notna()]
        C = hit.groupby(["new_track", "tag"]).size().unstack(fill_value=0)
        ri, ci = linear_sum_assignment(-C.values)
        mp = pd.DataFrame({"track_id": C.index[ri].astype(int), "tag": C.columns[ci], "overlap": C.values[ri, ci],
                           "track_gold_rows": C.values[ri].sum(1)})
        mp = mp[mp.overlap > 0]
        mp.to_csv(f"{a.out}/posthoc_map.csv", index=False)
        tag = dict(zip(mp.track_id, mp.tag))
        d2 = df.copy(); d2["mouse_id"] = d2.track_id.map(tag).fillna("unknown")
        d2.to_csv(f"{a.out}/result_posthoc.csv", index=False)
        run_kit(f"{a.out}/result_posthoc.csv", f"{a.out}/posthoc")
        p = numbers(f"{a.out}/posthoc")
        row.update({k: p[k] for k in ("id_lenient", "id_strict", "id_coverage", "per_frame", "per_frame_rows",
                                      "per_frame_other", "per_frame_nobox") if k in p})
        row["posthoc_mapped_tracks"] = int(len(mp))
        row["posthoc_gold_share_top19"] = float(mp.overlap.sum() / len(m))
        row["purity_many_to_one"] = float(C.max(axis=1).sum() / len(m))
    json.dump(row, open(f"{a.out}/row.json", "w"), indent=1)
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
