#!/usr/bin/env bash
# M01 idtracker.ai 6.0.14 environment.  Called by run.sh when the env is missing; can also be run on its own
# INSIDE the container `trackbench`:
#   bash methods/M01/setup.sh [/workspace/envs/idtrackerai]
#
# These are the install commands that built /workspace/envs/idtrackerai on 2026-11-26 (log:
# /workspace/runs/M01_idtrackerai_setup/setup.log); the resulting package list is env.txt.
# - New uv venv (Python 3.11).  Refuses to touch an existing directory (use a new name, e.g. envs/idtrackerai-v2).
# - torch 2.6.0+cu124 / torchvision 0.21.0+cu124 from the aliyun mirror (download.pytorch.org is unreachable
#   from the cluster; driver 550 supports CUDA <= 12.4).
# - idtrackerai==6.0.14 from the Tsinghua PyPI mirror.
# - The container has no libGL and no root: opencv-python / opencv-contrib-python are excluded with the uv
#   override file (no-gui-opencv.overrides.txt; the archived install used the identical shared copy
#   /workspace/envs/no-gui-opencv.overrides.txt written by data/make_common_env.sh).  idtrackerai 6.0.14 itself
#   requires opencv-python-headless, so the override changed nothing here.  PyQt6 is installed (hard dependency)
#   but only the GUI imports it; run.sh sets QT_QPA_PLATFORM=offscreen anyway.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=${1:-/workspace/envs/idtrackerai}
[ -e "$E" ] && { echo "exists: $E (use a new directory name)" >&2; exit 1; }
OV=${OV:-$HERE/no-gui-opencv.overrides.txt}   # 'opencv-python ; sys_platform == "never"' (+ contrib)
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple
ALI=https://mirrors.aliyun.com/pytorch-wheels/cu124/

# -c env.txt (added for the paper-prep copy): pins every package to the versions recorded in env.txt, so a fresh
# install resolves to the same environment.  The archived install ran these two commands without -c and resolved
# to exactly the env.txt versions on 2026-11-26.
CONS=${CONS:-$HERE/env.txt}

uv venv "$E" --python 3.11
uv pip install --python "$E/bin/python" -i "$TUNA" -f "$ALI" -c "$CONS" "torch==2.6.0+cu124" "torchvision==0.21.0+cu124"
uv pip install --python "$E/bin/python" -i "$TUNA" -f "$ALI" -c "$CONS" --override "$OV" \
  "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" "idtrackerai==6.0.14" opencv-python-headless
QT_QPA_PLATFORM=offscreen "$E/bin/python" -c "
import torch, cv2, idtrackerai, numpy
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| cv2', cv2.__version__,
      '| idtrackerai', getattr(idtrackerai, '__version__', '?'), '| numpy', numpy.__version__)"
uv pip freeze --python "$E/bin/python" > "$E.freeze.txt"
echo "setup done: $E"
