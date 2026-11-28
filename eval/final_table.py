"""Final numbers table - the single source of every number reported for the method comparison.

usage: .venv/bin/python -I eval/final_table.py OUT_PREFIX        -> OUT_PREFIX.csv and OUT_PREFIX.md (overwrites these two)
Reads $TRACKBENCH_SCORED/<ID>/{row.json, retention_<mode>.json, direct|anon/metrics/metrics.json} (eval/score.py,
eval/retention.py). Nothing is typed by hand except names, families, run status and notes.

Definitions (all on rec1, frames 4052512-4059711, 0:00-4:00):
- first_seen: frame-level identity accuracy on the gold trajectory (42,654 box-frames, 17 mice); anonymous ids are named
  once, in the 10 s after each mouse first appears in the gold data, never changed (eval/retention.py --mode first_seen).
  Runs with their own RFID tags (B02) use those tags.
- posthoc: same rows, anonymous ids named by the whole-segment optimal one-to-one assignment (Hungarian on overlap with the
  gold) = an upper bound (eval/score.py). Not applicable to runs with their own tags.
- start_subset: robustness check - names from the first 10 s of the segment only, all runs scored on the 10 mice seen then.
- last30: first_seen accuracy over the last 30 s (frames from 4058812).
- intervals: 95 % percentile intervals from a block bootstrap over the 24 blocks of 10 s, 2000 draws, seed 0.
- letter: tracker continuity through contacts - share of the 612 contact letters (one mouse through one 5-s contact
  slice) whose track id reaches the human-confirmed end box; Clopper-Pearson 95 % interval from idgold. swap / broken /
  false_continue are shares of the same 612 letters.
- matched_share: share of the old tracker's boxes in 0:00-4:00 that match a box of the run at IoU >= 0.3 (coverage of the
  boxes the questions and the gold are built on).
"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORED = os.environ.get("TRACKBENCH_SCORED", "scored")

# id, name, family, notes   (order = the order of the table); run status (from the run records) in STATUS
STATUS = {"B02": "pass", "B03": "pass", "X02": "partial", "G01": "pass", "X03": "pass", "G02": "pass", "G03": "pass", "M05": "pass",
          "M03": "pass", "M02": "partial", "M04": "pass", "M04b": "pass", "M01": "pass", "M06": "fail"}
RUNS = [
    ("B02", "v4 + rules (our system, RFID identity)", "ours_rfid", "own RFID tags; posthoc not applicable"),
    ("B03", "v4 tracker without RFID", "ours_no_rfid", "B02's tracker ids with the RFID tags removed"),
    ("X02", "TRex tracker on v4 boxes", "published_tracker_on_v4", "visual identification crashed (TRex error); tracker ids only; 19 ids reused"),
    ("G01", "ByteTrack on v4 boxes", "generic_on_v4", "boxmot 26.0.0 defaults"),
    ("X03", "SLEAP tracker on v4 boxes", "published_tracker_on_v4", "track-only, local_queues, max_tracks 19"),
    ("G02", "BoT-SORT on v4 boxes", "generic_on_v4", "boxmot 26.0.0 defaults, default ReID weights"),
    ("G03", "OC-SORT on v4 boxes", "generic_on_v4", "boxmot 26.0.0 defaults (use_byte=False drops 5.1 % of boxes)"),
    ("M05", "SAM 2.1 (v4 boxes as frame-0 prompts)", "published_own", "16 prompts at frame 0 only; 3 mice never tracked"),
    ("M03", "SLEAP (trained on our pose data)", "published_own", "top-down, 46.5 min training"),
    ("M02", "TRex (official pipeline)", "published_own", "visual identification crashed (TRex error); tracker ids only"),
    ("M04", "DeepLabCut multi-animal (trained on our pose data)", "published_own", "stitching produced 14 tracks"),
    ("M04b", "DeepLabCut + transformer re-ID", "published_own", "M04 plus default transformer_reID; card registered after the run"),
    ("M01", "idtracker.ai v6", "published_own", "threshold segmentation cannot split touching black mice"),
    ("M06", "SAM 3.1 (text prompt)", "published_own", "not run: > 20 GB GPU memory at default settings, more than a 24 GB RTX 3090 had free"),
]
COLS = ["id", "name", "family", "status", "id_source", "gold_rows",
        "first_seen", "first_seen_lo", "first_seen_hi", "posthoc", "posthoc_lo", "posthoc_hi",
        "start_subset", "start_subset_lo", "start_subset_hi", "last30_first_seen", "last30_rows", "first_below_80_s",
        "letter_acc", "letter_lo", "letter_hi", "letter_n", "question_acc", "swap", "broken", "false_continue",
        "matched_share", "boxes_per_frame", "tracks", "notes"]


def r6(x):
    return "" if x is None else f"{x:.6f}"


def row_for(i, name, fam, note):
    status = STATUS.get(i, "")
    d = f"{SCORED}/{i}"
    r = {k: "" for k in COLS}
    r.update(id=i, name=name, family=fam, status=status, notes=note)
    if not os.path.exists(f"{d}/row.json"):
        r["status"] = "not run" if status in ("", "fail") else status
        return r
    row = json.load(open(f"{d}/row.json"))
    own = row["mode"] == "own_ids"
    fs = json.load(open(f"{d}/retention_first_seen.json"))
    ss = json.load(open(f"{d}/retention_start_subset.json"))
    m = json.load(open(f"{d}/{'direct' if own else 'anon'}/metrics/metrics.json"))["tracker"]["overall"]
    r.update(id_source="rfid" if own else "anonymous", gold_rows=fs["rows"],
             first_seen=r6(fs["acc"]), first_seen_lo=r6(fs["acc_ci"][0]), first_seen_hi=r6(fs["acc_ci"][1]),
             start_subset=r6(ss["acc"]), start_subset_lo=r6(ss["acc_ci"][0]), start_subset_hi=r6(ss["acc_ci"][1]),
             last30_first_seen=r6(fs["last30_acc"]), last30_rows=fs["last30_rows"],
             first_below_80_s="" if fs["first_below_80_s"] is None else fs["first_below_80_s"],
             letter_acc=r6(m["letter_accuracy"]["rate"]), letter_lo=r6(m["letter_accuracy"]["lo"]),
             letter_hi=r6(m["letter_accuracy"]["hi"]), letter_n=m["letter_accuracy"]["n"],
             question_acc=r6(m["question_accuracy"]["rate"]), swap=r6(m["error_shares"]["swap"]["rate"]),
             broken=r6(m["error_shares"]["broken"]["rate"]), false_continue=r6(m["error_shares"]["false_continue"]["rate"]),
             matched_share=r6(row["matched_share"]), boxes_per_frame=f"{row['boxes_per_frame']:.3f}", tracks=row["tracks"])
    if not own:
        r.update(posthoc=r6(fs["whole_posthoc_acc"]), posthoc_lo=r6(fs["whole_ci"][0]), posthoc_hi=r6(fs["whole_ci"][1]))
        assert abs(fs["whole_posthoc_acc"] - row["per_frame"]) < 1e-12, (i, "posthoc mismatch between score.py and retention.py")
    return r


def pct(v, d=1):
    return "" if v == "" else f"{100 * float(v):.{d}f}"


def ci(r, k):
    return "" if r[k] == "" else f"{pct(r[k])} [{pct(r[k + '_lo'])}, {pct(r[k + '_hi'])}]"


def main(prefix):
    rows = [row_for(*x) for x in RUNS]
    with open(prefix + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    L = ["# Final numbers table (rec1, 0:00-4:00)", "",
         "Single source of the comparison's numbers; generated by `eval/final_table.py` from the scored runs (do not edit).",
         "Percent; [95 % interval]. first_seen = main identity measure (each mouse named once, in the 10 s after it first",
         "appears in the gold data); posthoc = whole-segment optimal assignment (upper bound); start_subset = robustness check.",
         "Frame-level intervals: block bootstrap, 24 blocks of 10 s, 2000 draws. Letter interval: Clopper-Pearson.",
         "n: 42,654 gold box-frames (17 mice); 612 contact letters; last 30 s = 6,442 box-frames.", "",
         "| ID | Run | Status | first_seen | posthoc | start_subset | last 30 s (first_seen) | Through contact (letter) | swap / broken / false cont. | matched_share | boxes/frame | tracks | Notes |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["first_seen"] == "":
            L.append(f"| {r['id']} | {r['name']} | {r['status']} | | | | | | | | | | {r['notes']} |"); continue
        err = f"{pct(r['swap'])} / {pct(r['broken'])} / {pct(r['false_continue'])}"
        L.append(f"| {r['id']} | {r['name']} | {r['status']} | {ci(r, 'first_seen')} | {ci(r, 'posthoc') or 'n/a'} | "
                 f"{ci(r, 'start_subset')} | {pct(r['last30_first_seen'])} | {pct(r['letter_acc'])} [{pct(r['letter_lo'])}, {pct(r['letter_hi'])}] | "
                 f"{err} | {pct(r['matched_share'])} | {float(r['boxes_per_frame']):.1f} | {r['tracks']} | {r['notes']} |")
    L += ["", "Status: pass = ran as intended; partial = ran, but part of the method failed (see notes); not run = no result.",
          "Our previous release (B01 in the run records) is not part of the comparison."]
    open(prefix + ".md", "w").write("\n".join(L) + "\n")
    print(f"{len(rows)} rows -> {prefix}.csv, {prefix}.md")


if __name__ == "__main__":
    main(sys.argv[1])
