#!/usr/bin/env bash
# G02: BoT-SORT with ReID (boxmot 26.0.0, every tracker parameter at its default, boxmot's default ReID model
# osnet_x0_25_msmt17) on the v4 detector boxes.  Run INSIDE the container `trackbench` on gpu-server.
# The ReID network runs on one GPU under a lock; the rest (tracking, GMC optical flow) runs on the CPU.
# Full 7200 frames take about 3 minutes.
#   bash methods/G02/run.sh <out_dir> [N_FRAMES=7200]
# env overrides (defaults = the container layout and the archived run):
#   PY            python of the tool env     /workspace/envs/common3/bin/python
#   VIDEO         input video                /workspace/data/rec1_0000-0400.mp4
#   DETS          v4 detector boxes          /workspace/data/v4_detections_window.csv
#   REID_WEIGHTS  ReID weights file          /workspace/methods/mot_baselines/weights/osnet_x0_25_msmt17.pt
#   GPU_ID        card (CUDA_VISIBLE_DEVICES) 1
#   GPU_LOCK      lock file held while the job runs   /workspace/locks/gpu1b.lock
# Steps: 1. env check (the env is built with data/make_common_env.sh if it is missing; boxmot must be 26.0.0)
#        2. ReID weights: downloaded by methods/_shared/mot_baselines/setup.sh if missing, sha256 checked
#           against methods/G02/weights.sha256
#        3. flock $GPU_LOCK, methods/_shared/mot_baselines/run.py: video + detections -> BoT-SORT -> result.csv
#           (frame_id,track_id,cx,cy,w,h) + coordinate self-check against the detections
# Writes <out_dir>/{run.log,done,params.json,result.csv,selfcheck.json}.  Refuses to overwrite.
set -uo pipefail
OUT=${1:?output dir}
N=${2:-7200}
D=$(cd "$(dirname "$0")" && pwd)
SH=$D/../_shared/mot_baselines
PY=${PY:-/workspace/envs/common3/bin/python}
VIDEO=${VIDEO:-/workspace/data/rec1_0000-0400.mp4}
DETS=${DETS:-/workspace/data/v4_detections_window.csv}
REID_W=${REID_WEIGHTS:-/workspace/methods/mot_baselines/weights/osnet_x0_25_msmt17.pt}
GPU_ID=${GPU_ID:-1}
GPU_LOCK=${GPU_LOCK:-/workspace/locks/gpu1b.lock}
REID_SHA=$(awk '$2 == "osnet_x0_25_msmt17.pt" {print $1}' "$D/weights.sha256")
mkdir -p "$OUT"
for f in run.log done result.csv; do
  [ -e "$OUT/$f" ] && { echo "refusing: $OUT/$f exists, use a new output dir" >&2; exit 2; }
done

# CPU threads <= 16 (cluster rule).  The offline / no-telemetry switches are set defensively; none of the
# modules that read them (ultralytics, huggingface_hub) is imported by this pipeline.
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16
export YOLO_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1

(
  echo "start $(date -Is)  tracker=botsort  frames=$N  out=$OUT  code=$D"
  if [ ! -x "$PY" ]; then
    echo "env $PY is missing: building it with data/make_common_env.sh"
    bash "$D/../../data/make_common_env.sh" "$(dirname "$(dirname "$PY")")" || exit 4
  fi
  "$PY" -I -c 'import sys, boxmot; sys.exit(0 if boxmot.__version__ == "26.0.0" else 7)' \
    || { echo "boxmot 26.0.0 is required (exact package list: $D/env.txt)" >&2; exit 7; }
  PY="$PY" EXPECTED_SHA256="$REID_SHA" bash "$SH/setup.sh" "$REID_W" || exit 5
  echo "waiting for $GPU_LOCK  $(date -Is)"
  flock "$GPU_LOCK" bash -c '
    echo "got lock $(date -Is)"
    export CUDA_VISIBLE_DEVICES='"$GPU_ID"'
    exec "$@"' _ "$PY" -I "$SH/run.py" --tracker botsort --video "$VIDEO" --dets "$DETS" --out "$OUT" \
      --max-frames "$N" --reid-weights "$REID_W" --reid-device cuda:0
  rc=$?
  echo "end $(date -Is) rc=$rc"
  exit $rc
) > "$OUT/run.log" 2>&1
rc=$?
echo "exit=$rc" > "$OUT/done"
exit $rc
