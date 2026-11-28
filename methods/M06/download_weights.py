#!/usr/bin/env python3
"""Anonymous download of SAM 3 / SAM 3.1 checkpoints from ModelScope (no login, no token).

ModelScope org "facebook" (FullName "AI at Meta") mirrors the gated HF repos facebook/sam3 and
facebook/sam3.1 with ApprovalMode 0 (no approval).  Byte sizes equal the official HF listing
(sam3.pt 3450062241, sam3.1_multiplex.pt 3502755717); HF hides the sha256 of gated files, so we
verify against the sha256 ModelScope publishes in its file listing.

usage: download_weights.py <dest_dir> <model_id> <file> [<model_id> <file> ...]
Never overwrites: refuses if the destination file exists.
"""
import hashlib, json, os, sys, time, urllib.request

UA = {"User-Agent": "python-urllib"}

def listing(model_id):
    url = f"https://modelscope.cn/api/v1/models/{model_id}/repo/files?Revision=master&Recursive=true"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return {f["Path"]: f for f in json.load(r)["Data"]["Files"]}

def fetch(model_id, path, dest_dir):
    meta = listing(model_id)[path]
    dest = os.path.join(dest_dir, path)
    part = dest + ".part"
    if os.path.exists(dest):
        raise SystemExit(f"exists, not overwriting: {dest}")
    url = f"https://modelscope.cn/models/{model_id}/resolve/master/{path}"
    have = os.path.getsize(part) if os.path.exists(part) else 0   # resume an interrupted .part (append only)
    print(f"{model_id}/{path}: size {meta['Size']} sha256 {meta['Sha256']} rev {meta['Revision']} resume_from {have}", flush=True)
    t0 = time.time()
    while have < meta["Size"]:
        req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab") as f:
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    f.write(b); have += len(b)
                    if have % (512 << 20) < (8 << 20):
                        print(f"  {have/1e9:.2f}/{meta['Size']/1e9:.2f} GB  {have/1e6/(time.time()-t0+1e-9):.1f} MB/s", flush=True)
        except Exception as e:
            print("  retry after error:", repr(e), flush=True); time.sleep(5)
    h = hashlib.sha256()
    with open(part, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    if h.hexdigest() != meta["Sha256"] or os.path.getsize(part) != meta["Size"]:
        raise SystemExit(f"CHECKSUM MISMATCH {part}: {h.hexdigest()} vs {meta['Sha256']}")
    os.link(part, dest)          # new name, no overwrite; the .part hard link is left in place (no deletion)
    print(f"OK {dest} sha256 {h.hexdigest()} {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    d = sys.argv[1]; os.makedirs(d, exist_ok=True)
    args = sys.argv[2:]
    for i in range(0, len(args), 2):
        fetch(args[i], args[i + 1], d)
