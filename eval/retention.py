"""Identity-retention curve for figure 2 (plan: ~/claude-tasks/2026-11-27-trackbench-figures.md).

usage: .venv/bin/python -I eval/retention.py [--mode start|first_seen|start_subset] ID [ID ...]
Needs $TRACKBENCH_SCORED/<ID>/ from eval/score.py and $TRACKBENCH_KIT (the data package's eval_kit). Writes retention_<mode>.csv / .json there
(refuses to overwrite). (retention.csv / retention.json from the first run are the same as mode "start".)

Modes for anonymous ids (own-tag methods are scored the same way in start / first_seen):
- start (the plan as written): names fixed from the first 300 frames of the segment. Caveat found 2026-11-27: the gold
  trajectory has only 10 of its 17 tags in the first 10 s (the rest first appear at 31-213 s, 27.5 % of the rows), so
  anonymous methods can never be right on those 7 mice -> ceiling 72.5 %, and the curve also drops as new tags appear.
- first_seen: each tag is named from the first 300 frames after its own first appearance in the gold trajectory
  ("identify each mouse once, when it is first seen clearly"); one-to-one Hungarian over all tags with those counts.
- start_subset: names from the first 300 frames as in "start", but every method (own tags too) is scored only on the
  tags present in the gold trajectory in the first 300 frames.

Rows = the gold trajectory (gold_tracks_0000-0400.csv, 42,654 box-frames outside contacts with a known tag), joined to the
method's boxes through the kit's own box match (IoU >= 0.3, scored/<ID>/{direct,anon}/box_match.csv).
- Methods with their own tags (B01, B02): the tag they give.
- Anonymous ids: "early mapping" - only the first 10 s (300 frames) decide the names: Hungarian one-to-one on the
  overlap counts track_id x tag in frames 4052512..4052811; never changed afterwards. Tracks born later have no name,
  a track that drifts to another mouse keeps its name -> both count as wrong. Simulates "identify the mice once at the
  start, then rely on the tracker".
A row is correct when the method's tag for the matched box equals the gold tag; no matched box = wrong.
Bins of 10 s (300 frames), 24 bins. Also: accuracy in the last 30 s, first bin below 80 %, a cluster bootstrap 95 %
interval for the whole-segment accuracy over the 24 bins (frames are strongly correlated, so a per-row binomial interval
would be far too narrow); the same bootstrap for the whole-segment post-hoc accuracy of score.py (figure 1, right).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

KIT = os.environ.get("TRACKBENCH_KIT", "")          # <data package>/eval_kit
SCORED = os.environ.get("TRACKBENCH_SCORED", "scored")
F0, BIN, NBIN = 4052512, 300, 24
UNKNOWN = {"unknown", "", "nan", "none", "null", "missing"}


def boot(bins_rows, bins_agree, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(bins_rows), (reps, len(bins_rows)))
    r = bins_agree[idx].sum(1) / bins_rows[idx].sum(1)
    return [float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))]


def predictions(i, gold, mode):
    """Gold rows joined to the method's boxes, with the method's tag per row in column `pred` (None = no box / no tag /
    unmapped track). Shared with eval/raster.py (figure 6) so both use the same mapping rule."""
    d = f"{SCORED}/{i}"
    row = json.load(open(f"{d}/row.json"))
    own = row["mode"] == "own_ids"
    bm = pd.read_csv(f"{d}/{'direct' if own else 'anon'}/box_match.csv", dtype={"new_mouse": str})
    m = gold.merge(bm.rename(columns={"old_track": "track_id"}), on=["frame_id", "track_id"], how="left")
    if mode == "start_subset":
        keep = set(gold.tag[gold.frame_id < F0 + BIN])
        m = m[m.tag.isin(keep)].copy()
    m["bin"] = (m.frame_id - F0) // BIN
    info = {"id": i, "mode": mode, "own_tags": own, "rows": int(len(m))}
    if own:
        m["pred"] = m.new_mouse.where(~m.new_mouse.fillna("unknown").str.lower().isin(UNKNOWN))
    else:
        if mode == "first_seen":
            first = m.groupby("tag").frame_id.transform("min")
            early = m[(m.frame_id < first + BIN) & m.new_track.notna()]
        else:
            early = m[(m.frame_id < F0 + BIN) & m.new_track.notna()]
        C = early.groupby(["new_track", "tag"]).size().unstack(fill_value=0)
        ri, ci = linear_sum_assignment(-C.values)
        mp = {int(C.index[a]): C.columns[b] for a, b in zip(ri, ci) if C.values[a, b] > 0}
        info["early_mapped_tracks"] = len(mp)
        info["early_tags_seen"] = int(early.tag.nunique())
        m["pred"] = m.new_track.map(lambda t: mp.get(int(t)) if pd.notna(t) else None)
        # whole-segment post-hoc (score.py's number), per bin, for the bootstrap interval of figure 1
        ph = pd.read_csv(f"{d}/posthoc_map.csv", dtype={"tag": str})
        php = dict(zip(ph.track_id.astype(int), ph.tag))
        m["posthoc_ok"] = m.new_track.map(lambda t: php.get(int(t)) if pd.notna(t) else None) == m.tag
    return m, info


def one(i, gold, mode):
    d = f"{SCORED}/{i}"
    for f in (f"retention_{mode}.csv", f"retention_{mode}.json"):
        if os.path.exists(f"{d}/{f}"):
            sys.exit(f"exists: {d}/{f}")
    m, out = predictions(i, gold, mode)
    own, pred = out["own_tags"], m.pred
    m["ok"] = pred == m.tag
    t = m.groupby("bin").agg(rows=("ok", "size"), agree=("ok", "sum")).reindex(range(NBIN), fill_value=0)
    t["t0_s"] = t.index * 10
    t["acc"] = t.agree / t.rows
    if not own:
        t["posthoc_agree"] = m.groupby("bin").posthoc_ok.sum().reindex(range(NBIN), fill_value=0)
    t.to_csv(f"{d}/retention_{mode}.csv", index_label="bin")
    below = t.index[t.acc < 0.8]
    out.update(acc=float(t.agree.sum() / t.rows.sum()), acc_ci=boot(t.rows.values, t.agree.values),
               last30_acc=float(t.agree[21:].sum() / t.rows[21:].sum()), last30_rows=int(t.rows[21:].sum()),
               first_below_80_s=int(below[0] * 10) if len(below) else None)
    if own:
        out["whole_ci"] = out["acc_ci"]
    else:
        out["whole_posthoc_acc"] = float(t.posthoc_agree.sum() / t.rows.sum())
        out["whole_ci"] = boot(t.rows.values, t.posthoc_agree.values)
    json.dump(out, open(f"{d}/retention_{mode}.json", "w"), indent=1)
    return out


def main(argv):
    mode = "start"
    if argv[:1] == ["--mode"]:
        mode, argv = argv[1], argv[2:]
    assert mode in ("start", "first_seen", "start_subset"), mode
    gold = pd.read_csv(f"{KIT}/gold_tracks_0000-0400.csv", dtype={"tag": str})
    for i in argv:
        o = one(i, gold, mode)
        print(i, o["mode"], f"acc={o['acc']:.3f}", f"last30={o['last30_acc']:.3f}", f"first<80%={o['first_below_80_s']}",
              f"early_mapped={o.get('early_mapped_tracks', '')}", f"whole_posthoc={o.get('whole_posthoc_acc', '')}")


if __name__ == "__main__":
    main(sys.argv[1:])
