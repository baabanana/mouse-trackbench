#!/usr/bin/env python3
"""Build the data package rec1-identity-gold-4min-v1: the 4-minute window of one record that the method comparison uses
(video, frame table, v4 detections and tracks, identity layer, RFID reads), the gold standard and the evaluation kit.

    python3 scripts/make_data_release.py --record <record dir> --hour 2026-11-03_21h --chunks 4504-4511 \
        --v4-detections <csv> --v4-visual-tracks <csv> --v4-tracks <csv> --v4-identity-events <csv> \
        --old-boxes <segments/tracks_window.csv> --scenes <scenes.json> --kit <eval kit dir> \
        --idgold-repo <mouse-identity-gold checkout> --idgold-commit <commit> \
        --tag-map <private tag map json> --tag-map-out <new private file> \
        --record-name rec1 --site siteE --license-file <CC BY 4.0 text> --datacard <DATACARD.md> \
        --name rec1-identity-gold-4min-v1 --out <staging>/rec1-identity-gold-4min-v1

What changes on the way into the package (same rules as the mouse-identity-gold sample package):
- card ids -> T01..T20 with the existing public mapping (--tag-map; cards read but not in it -> next U codes, written only
  to --tag-map-out); printed card numbers blanked; reader names keep only row / column; record.json keeps only the
  fields the tools read and the public site code; the record id is replaced by --record-name everywhere;
- videos are copied byte for byte (sha256 checked against the record's manifest) and renamed raw_<chunk>.mp4;
- every table keeps only the rows of the window (frames of the chunks; RFID reads within the window +-1 s);
- the evaluation kit: rekey_eval.py with one changed line (the idgold directory name) and idgold from
  mouse-identity-gold at --idgold-commit plus the one-line "missing is not a tag" fix the comparison used.
The package (tar with sorted members, fixed mtime and owner) is byte-identical for the same inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MTIME = 1_767_225_600  # 2026-01-01T00:00:00Z, fixed for reproducible tars
MISSING_FIX = ('UNKNOWN_IDS = {"", "unknown", "nan", "none", "null"}',
               'UNKNOWN_IDS = {"", "unknown", "nan", "none", "null", "missing"}  # comparison fix: missing is not a tag')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path) -> pd.DataFrame:
    """every column as text, so the rows that are kept stay byte for byte as in the source (no number re-formatting)"""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def mapping_for(tag_map: Path, roster: list[str], read: set[str]) -> dict[str, str]:
    mp = dict(json.loads(tag_map.read_text(encoding="utf-8"))["mapping"])
    missing = sorted(t for t in roster if t not in mp)
    if missing:
        raise SystemExit(f"roster cards not in the public mapping: {len(missing)}")
    used = {v for v in mp.values() if v.startswith("U")}
    n = max([int(v[1:]) for v in used] or [0])
    for t in sorted(read - set(mp)):
        n += 1
        mp[t] = f"U{n:02d}"
    return mp


def build_tree(a: argparse.Namespace, tree: Path) -> dict:
    src = Path(a.record)
    hour_src = src / a.hour
    record = json.loads((src / "record.json").read_text(encoding="utf-8"))
    c0, c1 = (int(x) for x in a.chunks.split("-"))
    chunks = set(range(c0, c1 + 1))
    frames = read(hour_src / "frames.csv")
    frames = frames[frames["chunk_index"].astype(int).isin(chunks)]
    f0, f1 = int(frames["frame_id"].astype(int).min()), int(frames["frame_id"].astype(int).max())
    t0, t1 = frames["time"].astype(float).min(), frames["time"].astype(float).max()
    rfid = read(hour_src / "rfid.csv")
    rfid = rfid[(rfid["time"].astype(float) >= t0 - 1) & (rfid["time"].astype(float) <= t1 + 1)].copy()
    roster = [str(m["card_id"]) for m in record.get("mice", []) if m.get("card_id")]
    mp = mapping_for(Path(a.tag_map), roster, set(rfid["tag"]) - {""})
    tag = lambda t: mp.get(t, t)  # noqa: E731
    alias = lambda t: f"M{mp[t][1:]}" if t in mp and mp[t].startswith("T") else ""  # noqa: E731

    rec = tree / "records" / a.record_name
    hd = rec / a.hour
    (hd / "video").mkdir(parents=True)
    (rec / "arena").mkdir()
    public = {
        "record_id": a.record_name, "site": a.site, "format_version": record.get("format_version"),
        "coordinate_space": record.get("coordinate_space"),
        "timezone": {"utc_offset": record.get("timezone", {}).get("utc_offset")},
        "light": {k: v for k, v in (record.get("light") or {}).items() if k in ("lights_on", "lights_off")},
        "units": record.get("units"), "keypoints": record.get("keypoints"), "skeleton": record.get("skeleton"),
        "mice": [{"alias": alias(str(m["card_id"])), "card_id": mp[str(m["card_id"])]}
                 for m in sorted(record.get("mice", []), key=lambda m: mp[str(m["card_id"])])],
        "note": "card ids pseudonymised (T01...); only the fields the tools read are kept",
    }
    (rec / "record.json").write_text(json.dumps(public, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    regions = json.loads((src / "arena" / "regions.json").read_text(encoding="utf-8"))
    for region in regions["content"]["regions"]:
        region.pop("id", None)
        region.pop("description", None)
    (rec / "arena" / "regions.json").write_text(json.dumps(regions, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    manifest = pd.read_csv(src / "manifest.csv")
    manifest = manifest[manifest["chunk_index"].isin(chunks) & manifest["video"].notna()].drop_duplicates("chunk_index", keep="last")
    rows = []
    for e in manifest.sort_values("chunk_index").itertuples(index=False):
        name = f"raw_{int(e.chunk_index):06d}.mp4"
        shutil.copyfile(hour_src / "video" / e.video, hd / "video" / name)
        if sha256(hd / "video" / name) != e.video_sha256:
            raise SystemExit(f"sha256 mismatch for chunk {e.chunk_index}")
        rows.append({"chunk_index": int(e.chunk_index), "hour": a.hour, "first_frame_id": int(e.first_frame_id),
                     "last_frame_id": int(e.last_frame_id), "frames": int(e.frames), "video": name, "video_sha256": e.video_sha256})
    if [r["chunk_index"] for r in rows] != sorted(chunks):
        raise SystemExit("manifest does not cover every chunk")
    write_csv(pd.DataFrame(rows), rec / "manifest.csv")

    win = lambda d: d[(d["frame_id"].astype(int) >= f0) & (d["frame_id"].astype(int) <= f1)].copy()  # noqa: E731
    write_csv(frames, hd / "frames.csv")
    rfid["tag"] = rfid["tag"].map(tag)
    if "number" in rfid:
        rfid["number"] = ""
    rfid["reader"] = rfid["reader"].map(lambda r: r.split(":")[-1])
    write_csv(rfid, hd / "rfid.csv")
    write_csv(win(read(a.v4_detections)), hd / "detections.csv")
    write_csv(win(read(a.v4_visual_tracks)), hd / "visual_tracks.csv")
    tr = win(read(a.v4_tracks))
    tr["mouse"] = tr["mouse_id"].map(alias).where(tr["mouse_id"].isin(mp), tr["mouse"])
    tr["mouse_id"] = tr["mouse_id"].map(tag)
    write_csv(tr, hd / "tracks.csv")
    ev = win(read(a.v4_identity_events))
    ev["mouse_id"] = ev["mouse_id"].map(tag)
    quoted = re.compile(r'"(' + "|".join(map(re.escape, sorted(mp, key=len, reverse=True))) + r')"')
    ev["details"] = ev["details"].map(lambda s: quoted.sub(lambda m: f'"{mp[m.group(1)]}"', s))
    write_csv(ev, hd / "identity_events.csv")

    # the reference boxes the questions are built on (old tracker), scenes, and the evaluation kit
    old = read(a.old_boxes)
    write_csv(old[old["frame_id"].astype(int) <= f1], tree / "segments" / "tracks_window.csv")
    (tree / "scenes").mkdir()
    shutil.copyfile(a.scenes, tree / "scenes" / "scenes.json")
    kit = Path(a.kit)
    kd = tree / "eval_kit"
    kd.mkdir()
    q = json.loads((kit / "questions_0000-0400.json").read_text(encoding="utf-8"))
    q["meta"]["session"] = a.record_name
    (kd / "questions_0000-0400.json").write_text(json.dumps(q, indent=1) + "\n", encoding="utf-8")
    g = json.loads((kit / "gold.json").read_text(encoding="utf-8"))
    qids = {x["id"] for x in q["questions"]}
    g = {"meta": {**g["meta"], "session": a.record_name}, "answers": {k: v for k, v in sorted(g["answers"].items()) if k in qids}}
    (kd / "gold.json").write_text(json.dumps(g, indent=1) + "\n", encoding="utf-8")
    gt = read(kit / "gold_tracks_0000-0400.csv")
    gt["tag"] = gt["tag"].map(tag)
    write_csv(gt, kd / "gold_tracks_0000-0400.csv")
    gt["frame_id"] = gt["frame_id"].astype(int)
    per = gt.groupby("tag").agg(gold_box_frames=("frame_id", "size"), first_frame=("frame_id", "min"),
                                last_frame=("frame_id", "max"), chains=("chain", "nunique")).reset_index()
    per["gold_seconds"] = (per["gold_box_frames"] / 30).round(1)
    write_csv(per[["tag", "gold_box_frames", "gold_seconds", "first_frame", "last_frame", "chains"]], kd / "gold_per_mouse_0000-0400.csv")
    rk = (kit / "rekey_eval.py").read_text(encoding="utf-8")
    pkg = f"idgold_{a.idgold_commit[:7]}_missingfix"
    if rk.count('"idgold_21e72fc_missingfix"') != 1:
        raise SystemExit("rekey_eval.py: expected one idgold directory reference")
    (kd / "rekey_eval.py").write_text(rk.replace('"idgold_21e72fc_missingfix"', f'"{pkg}"'), encoding="utf-8")
    arch = subprocess.run(["git", "-C", a.idgold_repo, "archive", "--format=tar", a.idgold_commit, "idgold", "LICENSE", "pyproject.toml"],
                          check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(arch)) as tf:
        tf.extractall(kd / pkg, filter="data")
    met = kd / pkg / "idgold" / "metrics.py"
    s = met.read_text(encoding="utf-8")
    if s.count(MISSING_FIX[0]) != 1:
        raise SystemExit("idgold metrics.py: the UNKNOWN_IDS line changed upstream; check the fix")
    met.write_text(s.replace(MISSING_FIX[0], MISSING_FIX[1]), encoding="utf-8")
    return {"f0": f0, "f1": f1, "chunks": sorted(chunks), "mapping": mp, "roster": len(roster), "rfid_rows": len(rfid),
            "tracks_rows": len(tr), "questions": len(q["questions"]), "gold_answers": len(g["answers"]), "idgold": pkg}


README = """# {name}

rec1, the first 4 minutes (frames {f0}-{f1}, {frames} frames at 30 fps, 8 original 30-s HEVC chunks), as used by the
method comparison in mouse-trackbench. Large arena ({site}), 20 cards on the roster (one never worn), dark phase.

    records/{record}/                 record directory (mouse-identity-gold format)
      record.json, manifest.csv, arena/regions.json
      {hour}/video/raw_<chunk>.mp4    original video chunks, byte for byte
      {hour}/frames.csv               frame table (frame_id, time, chunk, frame within chunk)
      {hour}/detections.csv           v4 detector boxes + 8 keypoints (mouse-pose8 pose8v4-x weights; score >= 0.35)
      {hour}/visual_tracks.csv        v4 tracker tracks
      {hour}/tracks.csv               v4 tracks with the identity layer (mouse_id = public card code)
      {hour}/identity_events.csv      the identity layer's own events
      {hour}/rfid.csv                 RFID reads (card codes T01...; reader row/column only)
    segments/tracks_window.csv        reference boxes (previous tracker) the questions and the gold are built on
    scenes/scenes.json                scene label per question
    eval_kit/                         gold standard and scorer
      questions_0000-0400.json        304 questions (5-s contact slices and track gaps)
      gold.json                       answers: 296 human-confirmed, 8 marked wrong and not fixed (not scored)
      gold_tracks_0000-0400.csv       per-frame gold trajectory (42,654 box-frames, 17 cards)
      gold_per_mouse_0000-0400.csv    gold coverage per card
      rekey_eval.py, {idgold}/        scorer (see DATACARD.md)
    LICENSE-DATA.txt                  CC BY 4.0

See DATACARD.md for how the questions and the gold were made, the processing, and the limitations.
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("record", "hour", "chunks", "v4-detections", "v4-visual-tracks", "v4-tracks", "v4-identity-events", "old-boxes",
              "scenes", "kit", "idgold-repo", "idgold-commit", "tag-map", "tag-map-out", "license-file", "datacard", "name", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--record-name", default="rec1")
    p.add_argument("--site", required=True)
    a = p.parse_args()
    out, tmo = Path(a.out), Path(a.tag_map_out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    if tmo.exists() or out.resolve() in tmo.resolve().parents:
        raise SystemExit("--tag-map-out must be a new file outside the package")
    lic = Path(a.license_file)
    if "Attribution 4.0 International" not in lic.read_text(encoding="utf-8"):
        raise SystemExit("--license-file must be the CC BY 4.0 text")
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "tree"
        tree.mkdir()
        info = build_tree(a, tree)
        shutil.copyfile(lic, tree / "LICENSE-DATA.txt")
        (tree / "README.md").write_text(README.format(name=a.name, f0=info["f0"], f1=info["f1"], frames=info["f1"] - info["f0"] + 1,
                                                      site=a.site, record=a.record_name, hour=a.hour, idgold=info["idgold"]), encoding="utf-8")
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
    new_u = {k: v for k, v in info["mapping"].items() if v.startswith("U")}
    tmo.write_text(json.dumps({"package": a.name, "mapping": info["mapping"], "u_codes": sorted(new_u.values())}, indent=1) + "\n", encoding="utf-8")
    info.pop("mapping")
    print(json.dumps({"out": str(out), "tar_bytes": tar_path.stat().st_size, "files": len(files), **info}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
