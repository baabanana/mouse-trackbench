#!/usr/bin/env bash
# M05: SAM 2.1 hiera_large, prompted once on frame 0 with the 16 v4 boxes of score >= 0.35, then pure propagation.
# Single entry point, from the prepared inputs to result.csv.  Run INSIDE the container `trackbench`
# (normally in the background, see README section 2):
#   bash run.sh <out_dir> [N_FRAMES=7200] [MODE=stream]
#     MODE=stream    the experiment (frames read on demand, memory outside SAM 2's window dropped; README section 7)
#     MODE=official  unmodified official pipeline on the first N frames (reference for check_equiv.py)
# Steps: 0. setup.sh if the env / sam2 source / checkpoint is missing (CPU, network); checkpoint sha256 check
#        1. decode the video once to JPEGs  $FRAMES/00000.jpg ...
#           (official recipe: ffmpeg -q:v 2 -start_number 0 '%05d.jpg'; CPU, no lock)
#        2. run.py: SAM 2.1 under flock $GPU_LOCK on GPU $GPU_ID  -> <out>/masks/*.npz, prompts.csv, params.json, stats.json
#        3. convert.py (CPU, stream mode only) -> <out>/result.csv, selfcheck.json, convert_stats.json
# Writes <out>/{run.log,done,gpu_mem.log,...}.  Refuses to overwrite.
#
# Paths are variables; the defaults are the container layout of the archived run (data/README.md).
# Compared with the copy that produced the archived result (/workspace/methods/sam2/code_v1/run.sh) the
# commands and parameters are the same; added: the variables, step 0, the telemetry exports below.
set -uo pipefail
OUT=${1:?output dir}
N=${2:-7200}
MODE=${3:-stream}
D=$(cd "$(dirname "$0")" && pwd)
WS=${WS:-/workspace}
VIDEO=${VIDEO:-$WS/data/rec1_0000-0400_copy.mp4}      # original HEVC packets, 7200 frames (D01: offset 0 on 55/55 frames)
DETS=${DETS:-$WS/data/v4_detections_window.csv}       # v4 detections; frame 0 boxes with score >= 0.35 are the prompts
SAM2_ENV=${SAM2_ENV:-$WS/envs/sam2}                   # made by setup.sh
SAM2_HOME=${SAM2_HOME:-$WS/methods/sam2}              # src/sam2-<sha>/ and checkpoints/, made by setup.sh
FF_ENV=${FF_ENV:-$WS/envs/ffmpeg}                     # shared, read-only: imageio-ffmpeg's static ffmpeg
FRAMES=${FRAMES:-$WS/runs/M05_sam21/frames}           # JPEG dir, decoded once, shared by all runs, never rewritten
GPU_ID=${GPU_ID:-0}
GPU_LOCK=${GPU_LOCK:-$WS/locks/gpu0b.lock}
PY=$SAM2_ENV/bin/python
CKPT=$SAM2_HOME/checkpoints/sam2.1_hiera_large.pt
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16
# telemetry: sam2 has no telemetry code and the env has neither ultralytics nor huggingface_hub; set anyway.
export YOLO_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$OUT"
for f in run.log done result.csv stats.json masks; do
  [ -e "$OUT/$f" ] && { echo "refusing: $OUT/$f exists, use a new output dir" >&2; exit 2; }
done

(
  echo "start $(date -Is)  out=$OUT  frames=$N  mode=$MODE  code=$D"
  # 0. environment, sam2 source, checkpoint (setup.sh never overwrites; skipped when all are present)
  if [ ! -x "$PY" ] || [ ! -e "$CKPT" ] || ! "$PY" -I -c "import sam2" 2>/dev/null; then
    echo "setup $(date -Is)"
    SAM2_ENV=$SAM2_ENV SAM2_HOME=$SAM2_HOME bash "$D/setup.sh" || exit 7
  fi
  want=$(cut -d' ' -f1 "$D/weights.sha256")
  got=$(sha256sum "$CKPT" | cut -d' ' -f1)
  echo "checkpoint $CKPT sha256 $got"
  [ "$got" = "$want" ] || { echo "checkpoint sha256 differs from weights.sha256 ($want)" >&2; exit 8; }

  FF=$("$FF_ENV/bin/python" -I -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
  # 1. frames (shared by all runs; made once, never rewritten)
  if [ ! -e "$FRAMES.done" ]; then
    [ -e "$FRAMES" ] && { echo "frames dir $FRAMES exists without $FRAMES.done (interrupted?); not touching it" >&2; exit 3; }
    mkdir -p "$FRAMES"
    echo "decode $(date -Is)  $($FF -version | head -1)"
    $FF -hide_banner -loglevel error -nostdin -n -threads 16 -i "$VIDEO" -map 0:v:0 -fps_mode passthrough \
        -q:v 2 -start_number 0 "$FRAMES/%05d.jpg" || exit 4
    nf=$(ls "$FRAMES" | grep -c '\.jpg$')
    echo "decoded $nf frames $(date -Is)"
    [ "$nf" = 7200 ] || { echo "expected 7200 frames, got $nf" >&2; exit 5; }
    echo "frames=$nf video=$VIDEO ffmpeg=$FF opts=-q:v 2 -start_number 0 -fps_mode passthrough  $(date -Is)" > "$FRAMES.done"
  fi
  FR=$FRAMES
  if [ "$MODE" = official ]; then
    # the official loader reads every JPEG of a folder: hard-link the first N frames into their own folder
    FR=${FRAMES}_first$N
    if [ ! -e "$FR" ]; then
      mkdir -p "$FR"
      for i in $(seq 0 $((N - 1))); do f=$(printf '%05d.jpg' $i); ln "$FRAMES/$f" "$FR/$f"; done
    fi
  fi

  # 2. SAM 2.1 on the GPU (sample whole-card memory every 15 s while running)
  echo "waiting for $GPU_LOCK  $(date -Is)"
  flock "$GPU_LOCK" bash -c '
    echo "got lock $(date -Is)"; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader -i '"$GPU_ID"'
    ( while sleep 15; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i '"$GPU_ID"')"; done ) >> "'"$OUT"'/gpu_mem.log" 2>&1 &
    SAMPLER=$!
    export CUDA_VISIBLE_DEVICES='"$GPU_ID"'
    "$@"; rc=$?
    kill $SAMPLER 2>/dev/null
    echo "released lock $(date -Is) rc=$rc"; exit $rc' _ \
    "$PY" -I "$D/run.py" --frames "$FR" --dets "$DETS" --ckpt "$CKPT" --out "$OUT" --max-frames "$N" --mode "$MODE"
  rc=$?
  [ $rc = 0 ] || exit $rc

  # 3. unified CSV + coordinate self-check (CPU)
  if [ "$MODE" = stream ]; then
    "$PY" -I "$D/convert.py" --run "$OUT" --dets "$DETS" --n-frames "$N" || exit 6
  fi
  echo "end $(date -Is)"
) > "$OUT/run.log" 2>&1
rc=$?
echo "exit=$rc" > "$OUT/done"
exit $rc
