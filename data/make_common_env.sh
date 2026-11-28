#!/usr/bin/env bash
# Shared tools env (inside container trackbench): /workspace/envs/common3
# numpy/pandas/scipy/opencv for converters and the alignment check, ultralytics for re-running the v4 detector on a few frames,
# boxmot for the ByteTrack / BoT-SORT baseline. torch 2.6.0 cu124 (driver 550).
# History (kept, not deleted): envs/common  - download.pytorch.org timed out;
#                              envs/common2 - ultralytics pulled in opencv-python (needs libGL, missing in the container).
set -euo pipefail
E=${1:-/workspace/envs/common3}
[ -e $E ] && { echo "exists: $E" >&2; exit 1; }
OV=/workspace/envs/no-gui-opencv.overrides.txt
[ -e $OV ] || printf 'opencv-python ; sys_platform == "never"\nopencv-contrib-python ; sys_platform == "never"\n' > $OV
uv venv $E --python 3.11
# download.pytorch.org is unreachable through the cluster proxy; the aliyun mirror serves the same cu124 wheels
uv pip install --python $E/bin/python "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" -f https://mirrors.aliyun.com/pytorch-wheels/cu124/ -i https://pypi.tuna.tsinghua.edu.cn/simple
uv pip install --python $E/bin/python -i https://pypi.tuna.tsinghua.edu.cn/simple --override $OV \
  "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" -f https://mirrors.aliyun.com/pytorch-wheels/cu124/ \
  "numpy<2.3" pandas scipy opencv-python-headless ultralytics boxmot lap
$E/bin/python -c "import torch, ultralytics, boxmot, cv2, pandas; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__, boxmot.__version__, cv2.__version__, pandas.__version__)"
uv pip freeze --python $E/bin/python > $E.freeze.txt
