#!/usr/bin/env bash
# DeepLabCut 3.0.2 (PyTorch engine), headless; used by M04 and M04b. Run inside container trackbench:
#   bash methods/_shared/dlc/setup.sh <env dir (must not exist)> <freeze file used as version constraints>
#   e.g. bash methods/_shared/dlc/setup.sh /workspace/envs/dlc-v2 methods/M04/env.txt
# Provenance: same commands as /workspace/methods/dlc_v3/setup.sh, which built /workspace/envs/dlc-v2 (the env of the
#   archived inference results) with REF=/workspace/envs/dlc.freeze.txt. That file and methods/M04/env.txt differ only in
#   the filterpy line, which is dropped from the constraints and pinned to 1.4.5 below. Only change from dlc_v3:
#   the env dir and REF are arguments (dlc_v3 had the defaults /workspace/envs/dlc-v2 and /workspace/envs/dlc.freeze.txt).
# History: /workspace/envs/dlc (first env, kept) resolved filterpy 2.0.0, whose kinematic_kf(order_by_dim=False)
#   builds a wrong measurement matrix H ([[1,1,0,0],[1,1,0,0]] for dim 2); DLC's ellipse tracker then never matches
#   across frames (all tracklets length 1 -> stitch_tracklets "Tracklets are empty"). dlc-v2 = same versions as
#   dlc.freeze.txt (used as constraints) except filterpy==1.4.5.
# - torch 2.6.0+cu124 from the aliyun mirror (download.pytorch.org is unreachable, driver 550 -> CUDA <= 12.4)
# - deeplabcut==3.0.2 without the [gui] extras, from Tsinghua PyPI
# - opencv-python / opencv-contrib-python are excluded with a uv override (no libGL in the container);
#   opencv-python-headless provides cv2 instead. The override file is created by data/make_common_env.sh.
set -euo pipefail
E=${1:?usage: setup.sh <env dir> <constraints freeze file>}
REF=${2:?usage: setup.sh <env dir> <constraints freeze file>}   # versions of the env that produced the results
CONS=$E.constraints.txt
[ -e "$E" ] && { echo "exists: $E" >&2; exit 1; }
OV=/workspace/envs/no-gui-opencv.overrides.txt   # shared, created by data/make_common_env.sh; read only here
[ -e "$OV" ] || { echo "missing $OV" >&2; exit 1; }
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple
TORCH=https://mirrors.aliyun.com/pytorch-wheels/cu124/
[ -e "$CONS" ] && { echo "exists: $CONS" >&2; exit 1; }
grep -v -i '^filterpy==' "$REF" > "$CONS"
uv venv "$E" --python 3.11
uv pip install --python "$E/bin/python" -i $TUNA -f $TORCH --override "$OV" -c "$CONS" \
  "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" \
  "deeplabcut==3.0.2" opencv-python-headless "filterpy==1.4.5"
export MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 YOLO_OFFLINE=1
"$E/bin/python" -c "import torch, deeplabcut, cv2, tables, pandas, filterpy; print('torch', torch.__version__, torch.cuda.is_available(), 'dlc', deeplabcut.__version__, 'cv2', cv2.__version__, 'tables', tables.__version__, 'pandas', pandas.__version__, 'filterpy', filterpy.__version__)"
"$E/bin/python" -c "from filterpy.common import kinematic_kf; import numpy as np; H = kinematic_kf(2, 1, dim_z=2, order_by_dim=False).H; print('H', H.tolist()); assert np.array_equal(H, [[1, 0, 0, 0], [0, 1, 0, 0]])"
uv pip freeze --python "$E/bin/python" > "$E.freeze.txt"
echo setup_done
