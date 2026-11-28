#!/usr/bin/env bash
# M04b: DLC 3.0.2 transformer_reID on top of the M04 run. Run inside container trackbench:
#   DLC_CACHE=<dir> bash methods/_shared/dlc/run_reid.sh <config.yaml> <M04 analyze dir> <new out dir (must not exist)> [shuffle=2]
#   optional env: DLC_ENV (default /workspace/envs/dlc-v2), GPU (default 1), GPU_LOCK (default /workspace/locks/gpu1.lock)
# The M04 outputs (detections, assemblies, ellipse tracklets) are COPIED (cp -n) into the new folder so that
# nothing in the M04 folder is touched; transformer_reID then (1) re-runs the pose network to extract backbone
# features at the keypoints (_bpt_features.pickle), (2) mines triplets from the ellipse tracklets, (3) trains the
# re-ID transformer, (4) stitches the tracklets again with the transformer similarity, output *_el_tr.h5.
# The steps of deeplabcut.transformer_reID are called one by one (checkpoint saved in <out>, not in the model folder).
# All transformer_reID arguments are the 3.0.2 defaults (track_method "ellipse", n_triplets 1000, train_epochs 100,
# train_frac 0.8) except n_tracks=19.
# Disk: the feature file *_bpt_features.pickle.db was 14.7 GB for the 7200-frame video.
# Provenance: = /workspace/methods/dlc_v3/run_reid.sh (produced /workspace/runs/M04_dlc/full_b_reid = M04b); the config
# path (hard-coded there) is now the first argument, and env, GPU, lock and cache dir are variables. Python block unchanged.
set -euo pipefail
CFG=$1; SRC=$2; OUT=$3; SH=${4:-2}
DLC_ENV=${DLC_ENV:-/workspace/envs/dlc-v2}; GPU=${GPU:-1}; GPU_LOCK=${GPU_LOCK:-/workspace/locks/gpu1.lock}
: "${DLC_CACHE:?set DLC_CACHE (parent dir of hf_home/ and torch_home/; archived run: /workspace/runs/M04_dlc)}"
[ -e "$OUT" ] && { echo "exists: $OUT" >&2; exit 1; }
mkdir -p "$OUT"
VID=$(find "$SRC" -maxdepth 1 -name '*.mp4' | head -1)
ln -s "$(readlink -f "$VID")" "$OUT/$(basename "$VID")"
for f in "$SRC"/*_full.pickle "$SRC"/*_meta.pickle "$SRC"/*_assemblies.pickle "$SRC"/*_el.pickle; do cp -n "$f" "$OUT/"; done
export CUDA_VISIBLE_DEVICES=$GPU MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com} HF_HOME=$DLC_CACHE/hf_home TORCH_HOME=$DLC_CACHE/torch_home
# No telemetry (coordinator rule): huggingface_hub telemetry / agent detection off, no hub calls at all at inference
# (weights are cached), ultralytics offline in case a dependency pulls it in.
export HF_HUB_DISABLE_TELEMETRY=1 YOLO_OFFLINE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
echo "start $(date -u +%FT%TZ) src=$SRC out=$OUT shuffle=$SH"
T0=$(date +%s)
flock "$GPU_LOCK" bash -c "echo lock_acquired \$(date -u +%FT%TZ); exec '$DLC_ENV/bin/python' - '$CFG' '$OUT/$(basename "$VID")' '$OUT' '$SH'" <<'PY'
import sys, time
import deeplabcut
cfg, video, out, sh = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
from pathlib import Path
from deeplabcut.utils import auxiliaryfunctions
# Same steps and defaults as deeplabcut.transformer_reID (3.0.2 pose_tracking_pytorch/apis.py), except that the
# transformer checkpoint goes to <out> instead of the shared model folder (so reruns never overwrite it there).
n_triplets, train_epochs, train_frac, track_method = 1000, 100, 0.8, "ellipse"
c = auxiliaryfunctions.read_config(cfg)
scorer, _ = auxiliaryfunctions.GetScorerName(c, shuffle=sh, trainFraction=c["TrainingFraction"][0])
t = time.time()
deeplabcut.compat.create_tracking_dataset(cfg, [video], track_method, shuffle=sh, n_triplets=n_triplets, destfolder=out)
print(f"create_tracking_dataset done {time.time() - t:.0f} s", flush=True)
deeplabcut.pose_tracking_pytorch.train_tracking_transformer(cfg, scorer, [video], train_frac=train_frac,
                                                            train_epochs=train_epochs, ckpt_folder=out, destfolder=out)
print(f"train_tracking_transformer done {time.time() - t:.0f} s", flush=True)
ckpt = Path(out) / f"dlc_transreid_{train_epochs}.pth"
assert ckpt.exists(), ckpt
deeplabcut.stitch_tracklets(cfg, [video], shuffle=sh, track_method=track_method, n_tracks=19,
                            transformer_checkpoint=str(ckpt), destfolder=out)
print(f"transformer re-ID pipeline returned after {time.time() - t:.0f} s", flush=True)
PY
echo "end $(date -u +%FT%TZ) wall_s=$(( $(date +%s) - T0 ))"
ls -la "$OUT"
