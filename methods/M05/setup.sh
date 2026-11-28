#!/usr/bin/env bash
# M05 (SAM 2.1 video predictor) setup.  Run INSIDE the container `trackbench` (run.sh calls it when the
# env, the sam2 source or the checkpoint is missing; it can also be run on its own):
#   bash setup.sh
#
# Creates (never overwrites):
#   $SAM2_ENV  (default /workspace/envs/sam2)               uv venv, Python 3.11.15, torch 2.6.0+cu124
#   $SAM2_HOME/src/sam2-<SHA>/  (default /workspace/methods/sam2)   facebookresearch/sam2 at a fixed commit (codeload tar.gz)
#   $SAM2_HOME/checkpoints/sam2.1_hiera_large.pt
# The optional CUDA extension sam2._C is NOT built (SAM2_BUILD_CUDA=0; no nvcc in the container).
# Its only use at inference is the hole-filling post-processing (fill_hole_area=8 on the 256x256
# low-res mask); SAM 2 then warns once and skips it (see README section 7).
#
# Differences from the copy that built the env on 2026-11-26 (/workspace/methods/sam2/code_v1/setup.sh):
#   * paths are variables (same defaults);
#   * the opencv override file is the copy next to this script (same 2 lines as the shared
#     /workspace/envs/no-gui-opencv.overrides.txt used then);
#   * every install is constrained to the versions in env.txt (the freeze of the env that produced the
#     result); the 2026-11-26 run resolved the same requirement list unpinned;
#   * Python is pinned to 3.11.15 (the version uv picked then for "3.11");
#   * a tarball sha256 mismatch now stops the script (it was only printed).
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
E=${SAM2_ENV:-/workspace/envs/sam2}
M=${SAM2_HOME:-/workspace/methods/sam2}
SHA=2b90b9f5ceec907a1c18123530e92e794ad901a4      # main HEAD, 2024-12-16 (#495); still the HEAD of main on 2026-11-27
TARBALL_SHA256=1f2fbfad3ffa38110368abac76c6ef9df9c282a66d5c2807bc94abf4d2fb30f8   # codeload tar.gz, 55645345 bytes
SRC=$M/src/sam2-$SHA
CK=$M/checkpoints/sam2.1_hiera_large.pt
IDX=(-i https://pypi.tuna.tsinghua.edu.cn/simple)
TORCH=("torch==2.6.0+cu124" "torchvision==0.21.0+cu124" -f https://mirrors.aliyun.com/pytorch-wheels/cu124/)
OV=$D/no-gui-opencv.overrides.txt                  # keeps GUI opencv (needs libGL) out
pins() { grep -v -e '^-e ' -e '^#' "$D/env.txt"; }   # env.txt without comments / the editable sam2 line
mkdir -p $M/src $M/checkpoints

echo "== $(date -Is) env $E"
if [ -e $E ]; then echo "env exists, not touching it: $E"; else
  uv venv $E --python 3.11.15
  uv pip install --python $E/bin/python "${TORCH[@]}" "${IDX[@]}" -c <(pins)
  uv pip install --python $E/bin/python "${IDX[@]}" --override $OV "${TORCH[@]}" -c <(pins) \
    setuptools wheel "numpy<2.3" pandas opencv-python-headless
fi

echo "== $(date -Is) source $SRC"
if [ -e $SRC ]; then echo "source exists: $SRC"; else
  $E/bin/python -I - "$SHA" "$M/src" "$TARBALL_SHA256" <<'PYEOF'
import hashlib, io, sys, tarfile, urllib.request
sha, dest, want = sys.argv[1:4]
url = f"https://codeload.github.com/facebookresearch/sam2/tar.gz/{sha}"
data = urllib.request.urlopen(url, timeout=300).read()
got = hashlib.sha256(data).hexdigest()
print("tarball", url, len(data), "bytes sha256", got, "(as expected)" if got == want else f"(DIFFERS from {want})")
if got != want:
    sys.exit("tarball sha256 mismatch; not extracting")
with open(f"{dest}/sam2-{sha}.tar.gz", "xb") as f:
    f.write(data)
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    names = t.getnames()
    assert all(n.startswith(f"sam2-{sha}") for n in names), "unexpected archive layout"
    t.extractall(dest, filter="data")
PYEOF
fi
if $E/bin/python -I -c "import sam2" 2>/dev/null; then echo "sam2 already installed"; else
  # --no-build-isolation: pyproject's build requirement torch>=2.5.1 is already in the env (avoid pulling a 2nd torch)
  ( cd $SRC && SAM2_BUILD_CUDA=0 uv pip install --python $E/bin/python "${IDX[@]}" "${TORCH[@]}" -c <(pins) --no-build-isolation -e . )
fi

echo "== $(date -Is) checkpoint $CK"
if [ -e $CK ]; then echo "checkpoint exists: $CK"; else
  $E/bin/python -I - "$CK" <<'PYEOF'
import hashlib, json, os, sys, urllib.request
dest = sys.argv[1]
# reference size / sha256 from the HF repo metadata (LFS oid) via hf-mirror (huggingface.co is unreachable)
meta = json.load(urllib.request.urlopen(
    "https://hf-mirror.com/api/models/facebook/sam2.1-hiera-large/tree/main", timeout=120))
ref = {m["path"]: m for m in meta}
lfs = ref["sam2.1_hiera_large.pt"].get("lfs", {})
want_sha, want_size = lfs.get("oid"), lfs.get("size", ref["sam2.1_hiera_large.pt"].get("size"))
print("HF reference:", want_size, "bytes sha256", want_sha)
urls = ["https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
        "https://hf-mirror.com/facebook/sam2.1-hiera-large/resolve/main/sam2.1_hiera_large.pt"]
tmp = dest + ".part"
assert not os.path.exists(tmp), f"{tmp} exists (earlier failed download?); refusing to overwrite"
for url in urls:
    try:
        h = hashlib.sha256(); n = 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=120) as r, open(tmp, "xb") as f:
            while True:
                b = r.read(1 << 22)
                if not b: break
                f.write(b); h.update(b); n += len(b)
        got = h.hexdigest()
        print("downloaded", url, n, "bytes sha256", got)
        if (want_sha and got != want_sha) or (want_size and n != want_size):
            raise RuntimeError("size/sha256 mismatch vs HF reference")
        os.link(tmp, dest)   # new name; the .part hard link is left as is (no deletes on the cluster)
        print("ok ->", dest, "(source:", url + ")")
        break
    except Exception as e:
        print("FAILED", url, repr(e))
        if os.path.exists(tmp):
            tmp = tmp + "x"      # never overwrite: next attempt goes to a new name
else:
    sys.exit("no checkpoint source worked")
PYEOF
fi
sha256sum $CK; stat -c '%s bytes' $CK

echo "== $(date -Is) check"
$E/bin/python -I -c "
import torch, torchvision, sam2, numpy, cv2, pandas, hydra
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| torchvision', torchvision.__version__,
      '| numpy', numpy.__version__, '| cv2', cv2.__version__, '| pandas', pandas.__version__, '| hydra', hydra.__version__)
print('sam2 from', sam2.__file__)
try:
    import sam2._C; print('sam2._C present')
except Exception as e:
    print('sam2._C not built (expected):', e)
"
uv pip freeze --python $E/bin/python > $M/sam2.freeze.$(date +%Y%m%dT%H%M%S).txt
echo "== $(date -Is) setup done"
