#!/usr/bin/env bash
# M03 / X03 (SLEAP, PyTorch backend sleap-nn) environment.  Run INSIDE the container `trackbench`:
#   docker exec trackbench bash <repo>/methods/_shared/sleap/setup.sh [/workspace/envs/sleap] [/workspace/envs/sleap-gl]
#   (methods/M03/run.sh and methods/X03/run.sh call it when an env is missing)
#
# 1. New Python env (never touches common3 or other envs). Python 3.11, torch 2.6.0+cu124 (driver 550 ->
#    CUDA <= 12.4) from the aliyun mirror (download.pytorch.org is unreachable), sleap-nn 0.3.5 (latest
#    stable on PyPI, 2026-10-23) + sleap-io 0.9.6 (newest allowed by sleap-nn's pin >=0.9.3,<0.10) from
#    Tsinghua PyPI. sleap-nn requires opencv-python (GUI build -> needs libGL): excluded with the shared
#    override file (read-only use) and replaced by opencv-python-headless.
# 2. skia-python 138 (sleap-nn's cropping / augmentation) links libEGL.so.1, libGL.so.1, libexpat.so.1,
#    which the container does not have (no root, no apt). They are installed user-space from conda-forge
#    with the micromamba binary already at /workspace/envs/bin/micromamba (executed only) into a separate
#    prefix with its OWN package cache (the shared envs/mamba-root is not used), and only those .so files
#    are exposed through symlinks in <gl>/egl-only, used as LD_LIBRARY_PATH by the run scripts.
# Each stage is skipped if its target already exists (nothing is overwritten).
set -euo pipefail
E=${1:-/workspace/envs/sleap}
G=${2:-/workspace/envs/sleap-gl}
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple
TORCH_FL=https://mirrors.aliyun.com/pytorch-wheels/cu124/

if [ -e "$E" ]; then
  echo "stage 1 skipped: $E exists"
else
  OV=/workspace/envs/no-gui-opencv.overrides.txt     # 'opencv-python ; sys_platform == "never"' (+ contrib)
  [ -e "$OV" ] || { echo "missing $OV" >&2; exit 1; }
  uv venv "$E" --python 3.11
  uv pip install --python "$E/bin/python" -i "$TUNA" -f "$TORCH_FL" \
    "torch==2.6.0+cu124" "torchvision==0.21.0+cu124"
  uv pip install --python "$E/bin/python" -i "$TUNA" -f "$TORCH_FL" --override "$OV" \
    "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" \
    "sleap-nn==0.3.5" "sleap-io[pyav]==0.9.6" opencv-python-headless
  uv pip freeze --python "$E/bin/python" > "$E.freeze.txt"
fi

if [ -e "$G" ]; then
  echo "stage 2 skipped: $G exists"
else
  MM=/workspace/envs/bin/micromamba
  MAMBA_ROOT_PREFIX=${G}-mamba-root "$MM" create -y -p "$G" -c conda-forge --override-channels \
    libegl libgl libexpat
  mkdir -p "$G/egl-only"
  for so in libEGL.so.1 libGL.so.1 libGLdispatch.so.0 libGLX.so.0 libexpat.so.1 libX11.so.6 libxcb.so.1 libXau.so.6 libXdmcp.so.6; do
    [ -e "$G/egl-only/$so" ] || { [ -e "$G/lib/$so" ] && ln -s "$G/lib/$so" "$G/egl-only/$so" || echo "note: $so not in $G/lib"; }
  done
  ls -la "$G/egl-only"
  MAMBA_ROOT_PREFIX=${G}-mamba-root "$MM" list -p "$G" > "$G.list.txt"
fi

export LD_LIBRARY_PATH=$G/egl-only${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
"$E/bin/python" -I -c "import torch, sleap_nn, sleap_io, cv2, skia; print('torch', torch.__version__, torch.cuda.is_available(), '| sleap_nn', sleap_nn.__version__, '| sleap_io', sleap_io.__version__, '| cv2', cv2.__version__, '| skia', skia.__version__)"
"$E/bin/sleap-nn" --help | head -30
echo "setup done $(date -Is)"
