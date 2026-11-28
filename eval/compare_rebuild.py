"""Compare a rebuilt set of scores with the reference set, number by number (used by eval/rebuild_all.sh).

usage: python -I eval/compare_rebuild.py REF_SCORED NEW_SCORED REF_TABLE.csv NEW_TABLE.csv ID [ID ...]   -> markdown on stdout
Compares, per ID: every number in row.json, in retention_<mode>.json (3 modes) and in retention_<mode>.csv, and the idgold
metrics.json; then the two final tables cell by cell. Exact equality is required (no tolerance).
"""
import json
import sys

import pandas as pd


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{p}.{k}" if p else k)
    elif isinstance(x, list):
        for k, v in enumerate(x):
            yield from flat(v, f"{p}[{k}]")
    else:
        yield p, x


def cmp_json(a, b, skip=("result",)):
    A, B = dict(flat(json.load(open(a)))), dict(flat(json.load(open(b))))
    keys = sorted(set(A) | set(B))
    diff = [k for k in keys if not any(k.startswith(s) for s in skip) and A.get(k) != B.get(k)]
    return len(keys), diff


def main(ref, new, ref_tab, new_tab, ids):
    out, bad = ["# Rebuild check", "", f"reference: `{ref}`", f"rebuilt: `{new}`", "",
                "| ID | file | values compared | differences |", "|---|---|---|---|"], 0
    for i in ids:
        row = json.load(open(f"{ref}/{i}/row.json"))
        sub = "direct" if row["mode"] == "own_ids" else "anon"
        files = ["row.json", f"{sub}/metrics/metrics.json"] + [f"retention_{m}.json" for m in ("start", "first_seen", "start_subset")]
        for f in files:
            n, d = cmp_json(f"{ref}/{i}/{f}", f"{new}/{i}/{f}")
            bad += len(d)
            out.append(f"| {i} | {f} | {n} | {len(d)}{(': ' + ', '.join(d[:5])) if d else ''} |")
        for m in ("start", "first_seen", "start_subset"):
            a, b = pd.read_csv(f"{ref}/{i}/retention_{m}.csv"), pd.read_csv(f"{new}/{i}/retention_{m}.csv")
            same = a.shape == b.shape and (a.values == b.values).all()
            bad += 0 if same else 1
            out.append(f"| {i} | retention_{m}.csv | {a.size} | {0 if same else 'DIFFERENT'} |")
    a, b = pd.read_csv(ref_tab, dtype=str).fillna(""), pd.read_csv(new_tab, dtype=str).fillna("")
    same = a.shape == b.shape and (a.values == b.values).all()
    bad += 0 if same else 1
    out += ["", f"Final table: {a.size} cells compared, {'identical' if same else 'DIFFERENT'} "
            f"(`{ref_tab}` vs `{new_tab}`).", "",
            f"**Result: {'all numbers identical' if bad == 0 else f'{bad} differences'}.**"]
    print("\n".join(out))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
