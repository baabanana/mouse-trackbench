"""Unit tests on synthetic data (no recordings, no network)."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = [sys.executable, "-I"]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic_kit_and_scores(tmp: Path):
    """gold: mouse T01 from frame 0, T02 from frame 600 (20 s); run X: track 1 follows T01 throughout; track 2 follows T02
    until frame 1200, then a new track 3 continues T02."""
    kit, scored = tmp / "kit", tmp / "scored"
    kit.mkdir()
    rows, bm = [], []
    f0 = 4052512
    for k in range(7200):
        rows.append((f0 + k, 0.0, "T01", "C1", 100, 0, 0, 1, 1))
        bm.append((100, f0 + k, 1, 0.9))
        if k >= 600:
            rows.append((f0 + k, 0.0, "T02", "C2", 200, 0, 0, 1, 1))
            bm.append((200, f0 + k, 2 if k < 1200 else 3, 0.9))
    pd.DataFrame(rows, columns=["frame_id", "t_s", "tag", "chain", "track_id", "cx", "cy", "w", "h"]).to_csv(kit / "gold_tracks_0000-0400.csv", index=False)
    d = scored / "X"
    (d / "anon").mkdir(parents=True)
    pd.DataFrame(bm, columns=["old_track", "frame_id", "new_track", "iou"]).to_csv(d / "anon" / "box_match.csv", index=False)
    (d / "row.json").write_text(json.dumps({"mode": "posthoc"}))
    pd.DataFrame({"track_id": [1, 3], "tag": ["T01", "T02"], "overlap": [7200, 6000], "track_gold_rows": [7200, 6000]}).to_csv(d / "posthoc_map.csv", index=False)
    return kit, scored


def test_first_seen_names_each_mouse_once(tmp_path, monkeypatch):
    kit, scored = synthetic_kit_and_scores(tmp_path)
    monkeypatch.setenv("TRACKBENCH_KIT", str(kit))
    monkeypatch.setenv("TRACKBENCH_SCORED", str(scored))
    R = load("retention", ROOT / "eval" / "retention.py")
    gold = pd.read_csv(kit / "gold_tracks_0000-0400.csv", dtype={"tag": str})
    m, info = R.predictions("X", gold, "first_seen")
    assert info["early_mapped_tracks"] == 2          # T01 -> track 1 (frames 0-299), T02 -> track 2 (frames 600-899)
    ok = (m.pred == m.tag)
    # T02 rows after frame 1200 are on track 3, born later and never named: wrong under first_seen
    assert ok[m.tag == "T01"].all()
    t2 = m[m.tag == "T02"]
    assert ok[t2.index[t2.frame_id < 4052512 + 1200]].all() and not ok[t2.index[t2.frame_id >= 4052512 + 1200]].any()
    m2, _ = R.predictions("X", gold, "start")       # only the first 10 s: T02 is not there yet, so never named
    assert not (m2.pred == m2.tag)[m2.tag == "T02"].any()


def test_final_table_and_compare(tmp_path):
    kit, scored = synthetic_kit_and_scores(tmp_path)
    env = {**os.environ, "TRACKBENCH_KIT": str(kit), "TRACKBENCH_SCORED": str(scored)}
    subprocess.run(PY + [str(ROOT / "eval" / "final_table.py"), str(tmp_path / "t")], env=env, check=True, capture_output=True)
    t = pd.read_csv(tmp_path / "t.csv", dtype=str, keep_default_na=False)
    assert list(t["id"])[:2] == ["B02", "B03"] and len(t) == 14
    assert t.set_index("id").at["M06", "status"] == "not run"
    assert (tmp_path / "t.md").read_text().startswith("# Final numbers table")
    # compare: identical copies pass, one changed number fails
    (tmp_path / "a" / "Y" / "anon" / "metrics").mkdir(parents=True)
    for f, v in (("row.json", {"mode": "posthoc", "x": 1}), ("anon/metrics/metrics.json", {"m": 2})):
        (tmp_path / "a" / "Y" / f).write_text(json.dumps(v))
    for m in ("start", "first_seen", "start_subset"):
        (tmp_path / "a" / "Y" / f"retention_{m}.json").write_text(json.dumps({"acc": 0.5}))
        pd.DataFrame({"bin": [0], "acc": [0.5]}).to_csv(tmp_path / "a" / "Y" / f"retention_{m}.csv", index=False)
    subprocess.run(["cp", "-R", str(tmp_path / "a"), str(tmp_path / "b")], check=True)
    cmp = PY + [str(ROOT / "eval" / "compare_rebuild.py"), str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path / "t.csv"), str(tmp_path / "t.csv"), "Y"]
    assert subprocess.run(cmp, capture_output=True).returncode == 0
    (tmp_path / "b" / "Y" / "row.json").write_text(json.dumps({"mode": "posthoc", "x": 2}))
    assert subprocess.run(cmp, capture_output=True).returncode == 1


def test_tag_mapping_extends_with_u_codes(tmp_path):
    M = load("make_data_release", ROOT / "scripts" / "make_data_release.py")
    tm = tmp_path / "map.json"
    tm.write_text(json.dumps({"mapping": {"AAAA": "T01", "BBBB": "T02", "ZZZZ": "U01"}}))
    mp = M.mapping_for(tm, ["AAAA", "BBBB"], {"AAAA", "CCCC", "DDDD"})
    assert mp["AAAA"] == "T01" and mp["CCCC"] == "U02" and mp["DDDD"] == "U03"
