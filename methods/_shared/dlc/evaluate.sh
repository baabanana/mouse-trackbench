#!/usr/bin/env bash
# M04: deeplabcut.evaluate_network on the val split (DLC "test" images) for the snapshot that analyze_videos uses
# (config snapshotindex -1 = best by test mAP). Run inside container trackbench:
#   DLC_CACHE=<dir> bash methods/_shared/dlc/evaluate.sh <config.yaml> <shuffle>
#   optional env: DLC_ENV (default /workspace/envs/dlc-v2), GPU (default 1), GPU_LOCK (default /workspace/locks/gpu1.lock)
# Writes into <project>/evaluation-results-pytorch/ (new folder created by DLC).
# NOTE: for this DLCRNet (PAF) model, evaluate_network first runs DLC's benchmark_paf_graphs, which prunes the PAF graph
# and WRITES the chosen edges into the shuffle's train/pytorch_config.yaml (edges_to_keep) and test/pose_cfg.yaml
# (paf_best). analyze_videos then assembles with that pruned graph, so this step must run before inference.
# Provenance: the archived evaluation ran /workspace/methods/dlc_v2/evaluate.sh with env /workspace/envs/dlc
# (env dlc-v2 did not exist yet); dlc_v3/evaluate.sh differs from it only in the env path. Here env, GPU, lock and
# cache dir are variables instead of hard-coded paths; the Python block is unchanged.
set -euo pipefail
CFG=$1; SH=$2
DLC_ENV=${DLC_ENV:-/workspace/envs/dlc-v2}; GPU=${GPU:-1}; GPU_LOCK=${GPU_LOCK:-/workspace/locks/gpu1.lock}
: "${DLC_CACHE:?set DLC_CACHE (parent dir of hf_home/ and torch_home/; archived run: /workspace/runs/M04_dlc)}"
export CUDA_VISIBLE_DEVICES=$GPU MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com} HF_HOME=$DLC_CACHE/hf_home TORCH_HOME=$DLC_CACHE/torch_home
# No telemetry (coordinator rule): huggingface_hub telemetry / agent detection off, no hub calls at all at inference
# (weights are cached), ultralytics offline in case a dependency pulls it in.
export HF_HUB_DISABLE_TELEMETRY=1 YOLO_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo "start $(date -u +%FT%TZ)"
flock "$GPU_LOCK" "$DLC_ENV/bin/python" - "$CFG" "$SH" <<'PY'
import sys, time
import deeplabcut
cfg, sh = sys.argv[1], int(sys.argv[2])
t = time.time()
deeplabcut.evaluate_network(cfg, Shuffles=[sh], plotting=False)
print(f"evaluate_network returned after {time.time() - t:.0f} s", flush=True)
PY
echo "end $(date -u +%FT%TZ)"
