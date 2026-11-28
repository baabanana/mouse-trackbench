#!/usr/bin/env bash
# M04 DLC 3.0.2 training (PyTorch engine). Run inside container trackbench:
#   DLC_CACHE=<dir for hf_home/ and torch_home/> bash methods/_shared/dlc/train.sh <config.yaml> <shuffle> <epochs> <time_limit_min>
#   optional env: DLC_ENV (default /workspace/envs/dlc-v2), GPU (default 1), GPU_LOCK (default /workspace/locks/gpu1.lock),
#                 HF_ENDPOINT (default https://hf-mirror.com); export HF_HUB_OFFLINE=1 if the ImageNet weights are already cached.
# Provenance: the archived model (/workspace/runs/M04_dlc, shuffle 2) was trained by /workspace/methods/dlc/train.sh with
#   env /workspace/envs/dlc and DLC_CACHE=/workspace/runs/M04_dlc. That file lacked the HF_HUB_DISABLE_TELEMETRY / YOLO_OFFLINE
#   line (added in dlc_v2 / dlc_v3 after the coordinator's telemetry rule); everything else, including the Python block, is
#   identical. Here env, GPU, lock and cache dir are variables instead of hard-coded paths.
# Model/augmentation/optimizer = the project defaults written by create_training_dataset
# (net_type resnet_50 -> bottom-up ResNet-50-GN + DLCRNet head with PAFs, ImageNet init, AdamW lr 5e-4,
#  batch 8, 448x448 hybrid crop sampling).
# Changed by us (to fit the 60 min wall-clock limit / shared GPU):
#   epochs (default 200) -> <epochs>; LR milestones scaled from the default [90, 120]/200 to the same fractions;
#   save_epochs 25 -> 5 and max_snapshots 5 -> 1000 (so a time-limit stop loses <= 5 epochs and DLC does not
#   rotate old snapshots away); dataloader_workers 0 -> 8 + pin_memory (speed only).
# The hard wall-clock cap is `timeout <time_limit_min>` around the training process (lock wait not counted).
set -euo pipefail
CFG=$1; SH=$2; EP=$3; LIM=$4
DLC_ENV=${DLC_ENV:-/workspace/envs/dlc-v2}; GPU=${GPU:-1}; GPU_LOCK=${GPU_LOCK:-/workspace/locks/gpu1.lock}
: "${DLC_CACHE:?set DLC_CACHE (parent dir of hf_home/ and torch_home/; archived run: /workspace/runs/M04_dlc)}"
export CUDA_VISIBLE_DEVICES=$GPU MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com} HF_HOME=$DLC_CACHE/hf_home TORCH_HOME=$DLC_CACHE/torch_home
# No telemetry (coordinator rule): huggingface_hub telemetry / agent detection off, no hub calls at all at inference
# (weights are cached), ultralytics offline in case a dependency pulls it in.
export HF_HUB_DISABLE_TELEMETRY=1 YOLO_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
echo "start $(date -u +%FT%TZ) cfg=$CFG shuffle=$SH epochs=$EP limit=${LIM}min"
T0=$(date +%s)
set +e
flock "$GPU_LOCK" bash -c "echo lock_acquired \$(date -u +%FT%TZ); exec timeout ${LIM}m '$DLC_ENV/bin/python' - '$CFG' '$SH' '$EP'" <<'PY'
import sys, time
import deeplabcut
cfg, sh, ep = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m1, m2 = max(1, round(ep * 90 / 200)), max(2, round(ep * 120 / 200))
print("milestones", [m1, m2], flush=True)
t = time.time()
deeplabcut.train_network(
    cfg, shuffle=sh, epochs=ep, save_epochs=5, batch_size=8, max_snapshots_to_keep=1000,
    pytorch_cfg_updates={
        "runner.scheduler.params.milestones": [m1, m2],
        "train_settings.dataloader_workers": 8,
        "train_settings.dataloader_pin_memory": True,
    },
)
print(f"train_network returned after {time.time() - t:.0f} s", flush=True)
PY
RC=$?
set -e
echo "end $(date -u +%FT%TZ) rc=$RC wall_s=$(( $(date +%s) - T0 ))  (rc 124 = stopped by the time limit)"
exit $RC
