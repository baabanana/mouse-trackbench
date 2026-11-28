#!/usr/bin/env python3
"""Build the results package trackbench-results-v1: every run's raw output CSV (public card codes), the scored directories
and the final table, all produced by this repository's scorer from the data package.

    python3 scripts/make_results_release.py --results-src <dir with the runs' result CSVs> --tag-map <private tag map> \
        --data <extracted rec1-identity-gold-4min-v1 dir> --reference-table <final_table.csv the paper uses> \
        --license-file <CC BY 4.0 text> --datacard <DATACARD.md> --name trackbench-results-v1 --out <staging dir>/trackbench-results-v1

- results/<ID>.csv: copied byte for byte, except B02 whose mouse_id column (RFID card ids) is mapped to the public codes;
- scored/<ID>/: eval/score.py + eval/retention.py (3 modes) run on results/<ID>.csv with the data package's eval kit;
  absolute paths written by the scorer are made relative and its *.log files are left out;
- final_table.{csv,md}: eval/final_table.py; must equal --reference-table cell for cell, or the build fails.
The package (tar with sorted members, fixed mtime and owner) is byte-identical for the same inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MTIME = 1_767_225_600
IDS = ["B02", "B03", "G01", "G02", "G03", "X02", "X03", "M01", "M02", "M03", "M04", "M04b", "M05"]
SRC_NAME = {"B02": "B02_v4rules.csv", "B03": "B03_v4tracker_anon.csv"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd: list[str], env: dict) -> None:
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=ROOT)
    if p.returncode:
        raise SystemExit(f"failed: {' '.join(cmd)}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")


def build_tree(a: argparse.Namespace, tree: Path) -> dict:
    mp = json.loads(Path(a.tag_map).read_text(encoding="utf-8"))["mapping"]
    res = tree / "results"
    res.mkdir(parents=True)
    for i in IDS:
        src = Path(a.results_src) / SRC_NAME.get(i, f"{i}.csv")
        d = pd.read_csv(src, dtype=str, keep_default_na=False)
        if "mouse_id" in d.columns:
            d["mouse_id"] = d["mouse_id"].map(lambda t: mp.get(t, t))
            d.to_csv(res / f"{i}.csv", index=False, lineterminator="\n")
        else:
            shutil.copyfile(src, res / f"{i}.csv")
    env = {**os.environ, "TRACKBENCH_KIT": str(Path(a.data) / "eval_kit"), "TRACKBENCH_SCORED": str(tree / "scored"),
           "TRACKBENCH_KIT_PY": sys.executable}
    py = [sys.executable, "-I"]
    for i in IDS:
        run(py + ["eval/score.py", str(res / f"{i}.csv"), str(tree / "scored" / i), "--label", i], env)
    for m in ("start", "first_seen", "start_subset"):
        run(py + ["eval/retention.py", "--mode", m] + IDS, env)
    run(py + ["eval/final_table.py", str(tree / "final_table")], env)
    # scorer side files: logs (absolute paths, stdout) out; absolute paths in JSON -> relative to the package root
    for log in (tree / "scored").glob("*/*.log"):
        log.unlink()
    prefix = str(tree) + "/"
    for f in (tree / "scored").rglob("*.json"):
        s = f.read_text(encoding="utf-8")
        if prefix in s:
            f.write_text(s.replace(prefix, ""), encoding="utf-8")
    leftover = [str(f.relative_to(tree)) for f in tree.rglob("*") if f.is_file() and f.suffix in (".json", ".csv", ".md")
                and (str(tree) in f.read_text(encoding="utf-8", errors="ignore") or tempfile.gettempdir() in f.read_text(encoding="utf-8", errors="ignore"))]
    if leftover:
        raise SystemExit(f"absolute paths left in {leftover[:5]}")
    ref = pd.read_csv(a.reference_table, dtype=str, keep_default_na=False)
    new = pd.read_csv(tree / "final_table.csv", dtype=str, keep_default_na=False)
    if ref.shape != new.shape or not (ref.values == new.values).all():
        diff = [(r, c) for r in range(min(len(ref), len(new))) for c in ref.columns if ref.at[r, c] != new.at[r, c]]
        raise SystemExit(f"final table differs from the reference: {diff[:10]}")
    return {"runs": len(IDS), "table_cells_equal_reference": int(ref.size)}


README = """# {name}

The outputs of every run in the mouse-trackbench method comparison on rec1 0:00-4:00, and their scores.

    results/<ID>.csv        each run's output in the common format frame_id,track_id,cx,cy,w,h[,mouse_id]
                            (B02 = our system with RFID identity, mouse_id = public card code; all others anonymous ids)
    scored/<ID>/            eval/score.py + eval/retention.py output (scorer of mouse-trackbench, eval kit of
                            rec1-identity-gold-4min-v1): row.json, check.json, retention_<mode>.{{csv,json}},
                            direct|anon/ (box match, rekeyed questions, idgold metrics), posthoc map (anonymous ids)
    final_table.csv / .md   the final numbers table (the single source of the comparison's numbers)
    LICENSE-DATA.txt        CC BY 4.0

Runs: {ids}. M06 (SAM 3.1) has no output (not run). Regenerate everything with
scripts/reproduce.sh --data <rec1-identity-gold-4min-v1> --results <this package> in mouse-trackbench.
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("results-src", "tag-map", "data", "reference-table", "license-file", "datacard", "name", "out"):
        p.add_argument(f"--{k}", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    lic = Path(a.license_file)
    if "Attribution 4.0 International" not in lic.read_text(encoding="utf-8"):
        raise SystemExit("--license-file must be the CC BY 4.0 text")
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "tree"
        tree.mkdir()
        info = build_tree(a, tree)
        shutil.copyfile(lic, tree / "LICENSE-DATA.txt")
        (tree / "README.md").write_text(README.format(name=a.name, ids=", ".join(IDS)), encoding="utf-8")
        files = sorted(x for x in tree.rglob("*") if x.is_file())
        out.mkdir(parents=True)
        tar_path = out / f"{a.name}.tar"
        with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
            for x in files:
                ti = tf.gettarinfo(str(x), arcname=f"{a.name}/{x.relative_to(tree).as_posix()}")
                ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname, ti.mode = MTIME, 0, 0, "", "", 0o644
                with open(x, "rb") as h:
                    tf.addfile(ti, h)
        (out / "MANIFEST.sha256").write_text("".join(f"{sha256(x)}  {a.name}/{x.relative_to(tree).as_posix()}\n" for x in files), encoding="utf-8")
    shutil.copyfile(lic, out / "LICENSE-DATA.txt")
    shutil.copyfile(a.datacard, out / "DATACARD.md")
    shutil.copyfile(ROOT / "scripts" / "verify_release.py", out / "verify_release.py")
    names = sorted(x.name for x in out.iterdir() if x.is_file() and x.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / n)}  {n}\n" for n in names), encoding="utf-8")
    print(json.dumps({"out": str(out), "tar_bytes": tar_path.stat().st_size, "files": len(files), **info}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
