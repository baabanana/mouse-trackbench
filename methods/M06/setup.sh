#!/usr/bin/env bash
# M06 (SAM 3.1 text-prompt video tracking) setup.  Run INSIDE the container `trackbench`; run.sh calls it when the env,
# the sam3 source or the checkpoint is missing.  CPU + network only.
#
# - code: github.com/facebookresearch/sam3 at a fixed commit, tarball from codeload (no git in the container)
# - env $SAM3_ENV: Python 3.12.13 (uv), torch 2.7.1+cu126 / torchvision 0.22.1+cu126 from the aliyun mirror
#   (driver 550 = CUDA 12.4; the cu126 wheels run through CUDA 12.x minor-version compatibility, sm_86 SASS is in the wheel)
#   Every package is constrained to env.txt (the freeze of the env the attempts ran in), so a rerun resolves the same set.
# - weights: anonymous ModelScope mirror (org "facebook" = "AI at Meta", ApprovalMode 0), see download_weights.py;
#   run.sh checks the sha256 against weights.sha256 before every run.
# Each step runs only when its product is absent; nothing is overwritten.
#
# Compared with the copy that built the archived env (/workspace/methods/sam3/setup_v2.sh):
#   + einops, pycocotools in the same install command (as run they came from two extra `uv pip install <pkg>` calls after
#     the import check failed: sam3's pyproject does not declare them, but sam3/sam/rope.py imports einops and
#     sam3/model/sam3_tracker_base.py imports pycocotools via sam3/train/data/coco_json_loaders.py)
#   + `-c env.txt` constraints, python pinned to 3.12.13 (as run: `uv python install 3.12`, which resolved to 3.12.13)
#   + paths are variables; the env step is skipped (not an error) when the env exists
#   - the unused SAM 3 checkpoint sam3.pt is no longer downloaded
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
WS=${WS:-/workspace}
SAM3_ENV=${SAM3_ENV:-$WS/envs/sam3}
SAM3_HOME=${SAM3_HOME:-$WS/methods/sam3}            # src/sam3-<sha>/ and weights/ (archived location)
SHA=31cb7e624e4fe95301b1be1d4e809111593d2e45          # facebookresearch/sam3 main @ 2026-11-17
TAR_SHA256=b2485ee0433c667e714dbf623c59e8c7ca396c21fdb7510832f067a89edfcae1
IDX=https://pypi.tuna.tsinghua.edu.cn/simple
TW=https://mirrors.aliyun.com/pytorch-wheels/cu126/
OV=$D/no-gui-opencv.overrides.txt                     # blocks GUI opencv (no libGL in the container)
mkdir -p "$SAM3_HOME/src" "$SAM3_HOME/weights"

# 1. code
if [ ! -e "$SAM3_HOME/src/sam3-$SHA" ]; then
  [ -e "$SAM3_HOME/src/sam3-$SHA.tar.gz" ] || /opt/conda/bin/python3 -I - "$SHA" "$SAM3_HOME/src/sam3-$SHA.tar.gz" <<'PYEOF'
import sys, urllib.request, os
sha, dest = sys.argv[1], sys.argv[2]
assert not os.path.exists(dest)
url = f"https://codeload.github.com/facebookresearch/sam3/tar.gz/{sha}"
with urllib.request.urlopen(url, timeout=300) as r, open(dest, "xb") as f:
    f.write(r.read())
print("downloaded", dest, os.path.getsize(dest))
PYEOF
  echo "$TAR_SHA256  $SAM3_HOME/src/sam3-$SHA.tar.gz" | sha256sum -c -
  tar -xzf "$SAM3_HOME/src/sam3-$SHA.tar.gz" -C "$SAM3_HOME/src"
fi

# 2. env
if [ ! -e "$SAM3_ENV" ]; then
  C=$(mktemp)
  grep -v '^sam3 @' "$D/env.txt" > "$C"                # env.txt minus the local sam3 line = version constraints
  uv python install 3.12.13
  uv venv "$SAM3_ENV" --python 3.12.13
  uv pip install --python "$SAM3_ENV/bin/python" -i $IDX --override "$OV" -c "$C" -f $TW \
    "torch==2.7.1+cu126" "torchvision==0.22.1+cu126" \
    "$SAM3_HOME/src/sam3-$SHA" \
    "setuptools<81" psutil opencv-python-headless pandas einops pycocotools
  "$SAM3_ENV/bin/python" -c "import torch, torchvision, sam3, cv2; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available(), 'tv', torchvision.__version__, 'cv2', cv2.__version__, 'sam3', sam3.__file__)"
  [ -e "$SAM3_ENV.freeze.txt" ] || uv pip freeze --python "$SAM3_ENV/bin/python" > "$SAM3_ENV.freeze.txt"
fi

# 3. weights (anonymous ModelScope; download_weights.py checks size + sha256 against the ModelScope listing)
[ -e "$SAM3_HOME/weights/sam3.1_multiplex.pt" ] || \
  /opt/conda/bin/python3 -I -u "$D/download_weights.py" "$SAM3_HOME/weights" facebook/sam3.1 sam3.1_multiplex.pt
