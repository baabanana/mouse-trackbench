#!/usr/bin/env bash
# M06: SAM 3.1 (Object Multiplex) official video predictor, text prompt "mouse" given once on frame 0; the model detects
# and tracks every mouse itself (no external detections).
#
# NOT RUN TO COMPLETION.  On an RTX 3090 (24 GB) every attempt stopped in the 900-frame smoke, the last one out of GPU
# memory after 16 frames (README section 7).  This is the version that would run on a GPU with enough free memory.
#
# Single entry point, from the prepared inputs to result.csv.  Run INSIDE the container `trackbench`, in the background:
#   docker exec -d trackbench bash -c 'bash /workspace/methods/M06/run.sh /workspace/runs/M06_<new> \
#       > /workspace/runs/M06_<new>.log 2>&1; echo exit=$? > /workspace/runs/M06_<new>.done'
#   bash run.sh <out_dir> [MODE=all]
#     all    900-frame smoke, then the full 7200 frames under the same lock hold, then convert   (what was attempted)
#     smoke  the 900-frame smoke only, converted to <out>/smoke_result.csv
#     full   the 7200 frames with SEG_LEN / OVERLAP from the environment (default 7200 / 0 = one session), then convert
# Steps: 0. setup.sh if the env / sam3 source / checkpoint is missing (CPU, network); checkpoint sha256 check
#        1. decode the video once to JPEGs $FRAMES/00000.jpg ... (official notebook recipe; CPU, no lock)
#        2. under flock on every lock in $LOCKS, GPU $GPU_ID:
#             cudatest2.py (CUDA sanity check, informational, never fatal)
#             run.py smoke 900 frames -> decide_segments.py picks SEG_LEN / OVERLAP -> run.py full 7200 frames
#        3. convert.py (common3 env, CPU) -> <out>/result.csv + coordinate self-check
# Writes <out>/{smoke900/,smoke900.log,full7200/,full7200.log,nvsmi.log,convert.log,result.csv}.  Refuses to overwrite.
#
# Paths are variables; the defaults are the container layout of the archived attempts.  Compared with the copy the
# attempts ran (/workspace/methods/sam3/run.sh, attempt f), the run.py / decide_segments.py commands and parameters are
# the same (run.py gets --ckpt explicitly, with the value that was its default); added: the variables, step 0, step 1
# (as run the frames were decoded once by hand with the same ffmpeg command), step 3 (as run it was a separate
# command), output names under <out>/ instead of /workspace/runs/M06_sam3/smoke900<x>.
set -euo pipefail
OUT=${1:?usage: run.sh <new_out_dir> [all|smoke|full]}
MODE=${2:-all}
case $MODE in all|smoke|full) ;; *) echo "MODE must be all|smoke|full" >&2; exit 2 ;; esac
D=$(cd "$(dirname "$0")" && pwd)
WS=${WS:-/workspace}
VIDEO=${VIDEO:-$WS/data/rec1_0000-0400.mp4}           # H.264, 30 fps, 1024x1024, 7200 frames; frame k = 4052512 + k
V4=${V4:-$WS/data/v4_detections_window.csv}            # only for convert.py's coordinate self-check
SAM3_ENV=${SAM3_ENV:-$WS/envs/sam3}                    # made by setup.sh
SAM3_HOME=${SAM3_HOME:-$WS/methods/sam3}               # src/sam3-<sha>/ and weights/, made by setup.sh
COMMON_ENV=${COMMON_ENV:-$WS/envs/common3}             # shared, read-only: numpy / pandas / scipy for convert.py
FFMPEG=${FFMPEG:-/opt/conda/bin/ffmpeg}                # ffmpeg 4.3 of the container image
FRAMES=${FRAMES:-$WS/runs/M06_sam3/frames}             # JPEG dir, decoded once, never rewritten
GPU_ID=${GPU_ID:-0}
LOCKS=${LOCKS:-"$WS/locks/gpu0.lock $WS/locks/gpu0b.lock"}   # both slots of the card (attempt f); b-d held gpu0b only
SEG_LEN=${SEG_LEN:-7200}; OVERLAP=${OVERLAP:-0}       # MODE=full only; MODE=all takes them from decide_segments.py
CKPT=$SAM3_HOME/weights/sam3.1_multiplex.pt
SHA=31cb7e624e4fe95301b1be1d4e809111593d2e45

[ -e "$OUT" ] && { echo "exists: $OUT" >&2; exit 1; }

# 0. environment, code, weights
if [ ! -e "$SAM3_ENV/bin/python" ] || [ ! -e "$SAM3_HOME/src/sam3-$SHA" ] || [ ! -e "$CKPT" ]; then
  bash "$D/setup.sh"
fi
echo "$(cut -d' ' -f1 "$D/weights.sha256")  $CKPT" | sha256sum -c -

# 1. frames: official notebook recipe (ffmpeg -q:v 2 -start_number 0 '%05d.jpg'); JPEG folder = official video input
if [ ! -e "$FRAMES" ]; then
  mkdir -p "$FRAMES"
  "$FFMPEG" -nostdin -threads 16 -i "$VIDEO" -vsync 0 -q:v 2 -start_number 0 "$FRAMES/%05d.jpg"
fi
[ "$(ls "$FRAMES" | wc -l)" -eq 7200 ] || { echo "frames dir incomplete: $FRAMES" >&2; exit 1; }

mkdir -p "$OUT/triton_cache"
SMOKE=$OUT/smoke900
FULL=$OUT/full7200
export CUDA_VISIBLE_DEVICES=$GPU_ID PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-}
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
export TRITON_CACHE_DIR=$OUT/triton_cache HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 YOLO_OFFLINE=1
export MODE OUT SMOKE FULL SEG_LEN OVERLAP SAM3_ENV D FRAMES CKPT GPU_ID

# 2. GPU stage (same body as the archived run.sh)
INNER=$(cat <<'EOF'
  echo "got lock $(date -Is)"; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader -i $GPU_ID; free -g | head -2
  ( while sleep 30; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -i $GPU_ID) $(free -g | awk "/Mem/{print \"used_GB=\"\$3}")"; done ) > $OUT/nvsmi.log 2>&1 &
  W=$!
  rc=0
  $SAM3_ENV/bin/python -I $D/cudatest2.py || true
  if [ $MODE = smoke ] || [ $MODE = all ]; then
    $SAM3_ENV/bin/python -I $D/run.py --frames-dir $FRAMES --out $SMOKE --start 0 --num-frames 900 --seg-len 900 --overlap 0 --ckpt $CKPT > $SMOKE.log 2>&1 || rc=1
    grep -v propagate_in_video $SMOKE.log | tail -5
  fi
  if [ $MODE = all ] && [ $rc = 0 ]; then
    read SEG_LEN OVERLAP < <($SAM3_ENV/bin/python -I $D/decide_segments.py $SMOKE.log | tee /dev/stderr | tail -1)
    echo "full run: SEG_LEN=$SEG_LEN OVERLAP=$OVERLAP"
  fi
  if { [ $MODE = full ] || [ $MODE = all ]; } && [ $rc = 0 ]; then
    $SAM3_ENV/bin/python -I $D/run.py --frames-dir $FRAMES --out $FULL --start 0 --num-frames 7200 --seg-len $SEG_LEN --overlap $OVERLAP --ckpt $CKPT > $FULL.log 2>&1 || rc=1
    grep -v propagate_in_video $FULL.log | tail -5
  fi
  kill $W
  echo "released lock $(date -Is) rc=$rc"
  exit $rc
EOF
)
read -r -a LOCK_ARR <<< "$LOCKS"
cmd=(bash -c "$INNER")
for l in "${LOCK_ARR[@]}"; do cmd=(flock "$l" "${cmd[@]}"); done
"${cmd[@]}" || { echo "GPU stage failed, see $OUT/*.log" >&2; exit 1; }

# 3. native npz -> result.csv  (frame_id,track_id,cx,cy,w,h; mask bounding box; README section 8)
if [ "$MODE" = smoke ]; then SRC=$SMOKE; CSV=$OUT/smoke_result.csv; else SRC=$FULL; CSV=$OUT/result.csv; fi
"$COMMON_ENV/bin/python" -I "$D/convert.py" "$SRC" "$CSV" --v4 "$V4" 2>&1 | tee "$OUT/convert.log"
sha256sum "$CSV"
