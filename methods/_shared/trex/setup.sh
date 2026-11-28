#!/usr/bin/env bash
# TRex 2.0.1 setup (M02 / X02).  Run INSIDE the container `trackbench` (uid 1048, no root):
#   bash methods/_shared/trex/setup.sh [official|cu124|all]   (default all; methods/M02|X02/run.sh call it with cu124)
# TREX_DIR (default /workspace/methods/trex, the directory the archived runs used) holds the downloads, the local
# conda channel, the nss_wrapper passwd/group files and TRex's HOME.  It is state, not code: the scripts can live anywhere.
#
# What it builds (nothing shared is touched; every step skips if its target already exists):
#   /workspace/envs/bin/micromamba        micromamba 2.10.0-0 static binary (GitHub release, sha256 checked)
#   /workspace/envs/mamba-root            MAMBA_ROOT_PREFIX (package cache) -- new, used only by TRex
#   $TREX_DIR/channel                     local conda channel holding the official v2.0.1 conda package
#                                         (GitHub release asset trex-conda-linux-64.zip, sha256 checked).
#                                         The `trexing` anaconda channel only has 2.0.0 for linux-64; 2.0.1
#                                         (2026-05-29, latest release) is only published as this release asset.
#   /workspace/envs/trex                  "official" env: trex 2.0.1 + conda-forge deps; the package's own
#                                         post-link script pip-installs torch/ultralytics/... from the default
#                                         index (here the Tsinghua PyPI mirror) -> latest torch (CUDA 13 build)
#   /workspace/envs/trex-cu124            same, but torch 2.6.0+cu124 / torchvision 0.21.0+cu124 (aliyun) are
#                                         installed BEFORE trex, so the post-link's "torch>=2.0,<3" is already
#                                         satisfied and kept (driver 550 supports CUDA <= 12.4).
set -euo pipefail
WHAT=${1:-all}
MM_VER=2.10.0-0
MM_SHA=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd
TREX_ZIP_URL=https://github.com/mooch443/trex/releases/download/v2.0.1/trex-conda-linux-64.zip
TREX_ZIP_SHA=1f809e0432f28e59258ad86832753faabf6965970e16a24a43bab3c9c211a828
TREX_PKG=trex-2.0.1-v2.0.1_ga270db9f_0.conda
MM=/workspace/envs/bin/micromamba
D=${TREX_DIR:-/workspace/methods/trex}
CH=$D/channel
export MAMBA_ROOT_PREFIX=/workspace/envs/mamba-root
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HOME=$D/home            # keep TRex / ultralytics / pip config out of the shared /workspace/.home
mkdir -p /workspace/envs/bin "$MAMBA_ROOT_PREFIX" "$D/pkgs" "$CH/linux-64" "$CH/noarch" "$HOME"

dl() {  # dl URL DEST SHA256   (never overwrites)
  /opt/conda/bin/python3 -I - "$@" <<'PY'
import hashlib, os, sys, urllib.request
url, dest, sha = sys.argv[1:4]
if os.path.exists(dest):
    print("exists:", dest)
    data = open(dest, "rb").read()
else:
    import time
    for attempt in range(5):          # the cluster proxy sometimes answers 503; retry
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()       # files here are < 50 MB: download fully, check, then write once
            break
        except Exception as e:
            print("download attempt", attempt, "failed:", e); time.sleep(10)
    else:
        sys.exit("download failed: " + url)
h = hashlib.sha256(data).hexdigest()
print("sha256", h)
if h != sha:
    sys.exit(f"sha256 mismatch for {url}: {h} != {sha}")
if not os.path.exists(dest):
    with open(dest, "xb") as f:
        f.write(data)
    print("downloaded:", dest)
PY
}

# 1. micromamba
dl "https://github.com/mamba-org/micromamba-releases/releases/download/$MM_VER/micromamba-linux-64" "$MM" "$MM_SHA"
chmod +x "$MM"
"$MM" --version

# 2. local channel with the official v2.0.1 package
dl "$TREX_ZIP_URL" "$D/pkgs/trex-conda-linux-64.zip" "$TREX_ZIP_SHA"
if [ ! -e "$CH/linux-64/$TREX_PKG" ]; then
  /opt/conda/bin/python3 -I - "$D/pkgs/trex-conda-linux-64.zip" "$CH/linux-64" "$TREX_PKG" <<'PY'
import sys, zipfile, os
z, out, name = sys.argv[1:4]
with zipfile.ZipFile(z) as zf, zf.open(name) as src, open(os.path.join(out, name), "xb") as dst:
    dst.write(src.read())
PY
fi
if [ ! -e "$CH/linux-64/repodata.json" ]; then
  /opt/conda/bin/python3 -I - "$CH" "$TREX_PKG" <<'PY'
import sys, os, json, hashlib, zipfile, io, tarfile
ch, name = sys.argv[1:3]
p = os.path.join(ch, "linux-64", name)
data = open(p, "rb").read()
# index.json lives in info-*.tar.zst inside the .conda zip; reading zstd needs a module we may not have,
# so the metadata below is copied from that index.json (checked on the local machine with tar --zstd).
idx = {
  "arch": "x86_64", "build": "v2.0.1_ga270db9f_0", "build_number": 1780412032,
  "depends": ["__glibc >=2.17,<3.0.a0", "ffmpeg >=7.1.1,<7.1.2.0a0", "git", "icu >=78.3,<78.4.0a0",
              "libgcc >=15", "libstdcxx >=15", "numpy", "pip", "psutil",
              "python >=3.11.15,<3.11.16.0a0", "python_abi 3.11.* *_cp311", "requests"],
  "license": "AGPL-3.0-or-later", "name": "trex", "platform": "linux", "subdir": "linux-64",
  "timestamp": 1780502417228, "version": "2.0.1",
  "md5": hashlib.md5(data).hexdigest(), "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
for sub, pk in (("linux-64", {name: idx}), ("noarch", {})):
    with open(os.path.join(ch, sub, "repodata.json"), "x") as f:
        json.dump({"info": {"subdir": sub}, "packages": {}, "packages.conda": pk, "repodata_version": 1}, f, indent=1)
print("channel written", idx["sha256"])
PY
fi
CHANNELS=(--override-channels -c "file://$CH" -c conda-forge)

# 3a. official env (post-link installs the newest torch from PyPI)
if [[ $WHAT == official || $WHAT == all ]]; then
  if [ -e /workspace/envs/trex ]; then echo "exists: /workspace/envs/trex"; else
    "$MM" create -y -p /workspace/envs/trex "${CHANNELS[@]}" "trex=2.0.1=v2.0.1_ga270db9f_0"
    echo "--- post-link messages"; cat /workspace/envs/trex/.messages.txt 2>/dev/null | tail -40 || true
  fi
  /workspace/envs/trex/bin/python -c "import torch,sys; print('official env: torch', torch.__version__, 'cuda build', torch.version.cuda, 'cuda available', torch.cuda.is_available())" || true
fi

# 3b. cu124 env: python + numpy first, torch cu124 via pip, then trex (post-link keeps torch 2.6.0)
if [[ $WHAT == cu124 || $WHAT == all ]]; then
  E=/workspace/envs/trex-cu124
  if [ -e $E ]; then echo "exists: $E"; else
    "$MM" create -y -p $E "${CHANNELS[@]}" "python=3.11.15" pip numpy psutil requests git
    $E/bin/python -m pip install "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" \
        -f https://mirrors.aliyun.com/pytorch-wheels/cu124/
    "$MM" install -y -p $E "${CHANNELS[@]}" "trex=2.0.1=v2.0.1_ga270db9f_0"
    echo "--- post-link messages"; cat $E/.messages.txt 2>/dev/null | tail -40 || true
  fi
  # The post-link pip call aborted on the first build because `git clone` of ultralytics/CLIP got a
  # 503 from the cluster proxy, so none of its packages were installed.  Re-run exactly that package
  # list (from bin/.trex-post-link.sh), retrying; torch 2.6.0+cu124 already satisfies "torch>=2,<3".
  # git clone through the proxy kept failing (503), so CLIP comes as a codeload tarball of the commit
  # the official env resolved (7ffa84b3).
  CLIP=https://codeload.github.com/ultralytics/CLIP/tar.gz/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40
  if ! $E/bin/python -c "import ultralytics, timm, torchmetrics, cv2, clip" 2>/dev/null; then
    for i in 1 2 3 4 5; do
      PATH=$E/bin:$PATH $E/bin/python -m pip install "torch>=2.0.0,<3.0.0" "torchvision>=0.15.1" torchmetrics tqdm "opencv-python>=4,<5" \
        "ultralytics>=8.3.0,<9" dill timm scikit-learn "$CLIP" \
        "numpy==$($E/bin/python -c 'import numpy; print(numpy.__version__)')" && break
      sleep 20
    done
  fi
  $E/bin/python -c "import torch; print('cu124 env: torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"
  $E/bin/python -m pip list 2>/dev/null | grep -i -E '^(torch|torchvision|ultralytics|numpy|opencv|timm|torchmetrics|scikit-learn|clip) '
fi
# 4. nss_wrapper: the container user (uid 1048) has no passwd entry and TRex segfaults in a static
#    initialiser (getpwuid(getuid())->pw_dir).  LD_PRELOAD'ed by trex_run.sh with these two files.
[ -e /workspace/envs/trex-nss ] || "$MM" create -y -q -p /workspace/envs/trex-nss --override-channels -c conda-forge "nss_wrapper=1.1.16=h4bc722e_0"   # the archived env was created unpinned and got this build
# (archived files, uid 1048 / gid 1052 in the container: "trex:x:1048:1052:trex:/workspace/methods/trex/home:/bin/bash"
#  and "trex:x:1052:")
[ -e $D/passwd ] || printf "trex:x:$(id -u):$(id -g):trex:$D/home:/bin/bash\n" > $D/passwd
[ -e $D/group ]  || printf "trex:x:$(id -g):\n" > $D/group
"$MM" list -p /workspace/envs/trex-cu124 2>/dev/null | grep -E ' (trex|python|numpy|ffmpeg|libstdcxx|icu) ' || true
