#!/usr/bin/env bash
# M03 -- SLEAP (sleap-nn 0.3.5) trained on our 8-point pose dataset: own top-down detection + SLEAP classic tracker.
# Single entry point.  Run INSIDE the container `trackbench` (container layout: data/README.md), normally detached:
#   docker exec -d trackbench bash -c 'bash <repo>/methods/M03/run.sh <work_dir> [n_frames] > <work_dir>.log 2>&1'
#   bash methods/M03/run.sh <work_dir> [n_frames=7200]
#
# Stages (selected with STAGES, default all four; the env check always runs):
#   env     /workspace/envs/sleap + /workspace/envs/sleap-gl, created by ../_shared/sleap/setup.sh if missing
#   data    <work>/data/{train,val}.slp + images_1024/   ../_shared/sleap/convert_dataset.py            CPU
#   config  <work>/configs_auto/config_{centroid,centered_instance}.yaml   sleap-nn config --auto       CPU
#   train   <work>/<MODELS>/{centroid,centered_instance}/  ../_shared/sleap/train.sh (60 min cap)      GPU, lock
#   track   <work>/full (7200 frames) or <work>/smoke<N>: tracked.slp, result.csv, convert.json, run.log  GPU, lock
# Every stage refuses to overwrite existing output (the scripts exit non-zero); nothing is deleted.
#
# Variables (defaults = what produced the archived result /workspace/runs/M03_sleap/full):
#   STAGES="data config train track"   e.g. STAGES=track MODELS_DIR=/workspace/runs/M03_sleap/models_v2 to reuse models
#   MODELS=models        models dir name under <work> for the train stage (the archived run used models_v2, see README)
#   MODELS_DIR=<work>/<MODELS>   models used by the track stage
#   GPU_ID=0  GPU_LOCK=/workspace/locks/gpu0.lock  THREADS=16 (track stage CPU threads; train.sh uses 2)
#   SLEAP_ENV=/workspace/envs/sleap  SLEAP_GL=/workspace/envs/sleap-gl
#   DATASET=<pose8-v4-full>/yolo_pose8_v4
#   VIDEO=/workspace/data/rec1_0000-0400.mp4   DETS=/workspace/data/v4_detections_window.csv (coordinate self-check only)
set -uo pipefail
W=${1:?usage: run.sh <work_dir> [n_frames]}
N=${2:-7200}
SH=$(cd "$(dirname "${BASH_SOURCE[0]}")/../_shared/sleap" && pwd)
STAGES=${STAGES:-data config train track}
MODELS=${MODELS:-models}
MD=${MODELS_DIR:-$W/$MODELS}
E=${SLEAP_ENV:-/workspace/envs/sleap}
G=${SLEAP_GL:-/workspace/envs/sleap-gl}
DATASET=${DATASET:-<pose8-v4-full>/yolo_pose8_v4}
VIDEO=${VIDEO:-/workspace/data/rec1_0000-0400.mp4}
DETS=${DETS:-/workspace/data/v4_detections_window.csv}
export GPU_ID=${GPU_ID:-0} GPU_LOCK=${GPU_LOCK:-/workspace/locks/gpu0.lock}
export HF_HUB_DISABLE_TELEMETRY=1 YOLO_OFFLINE=1   # set at the archived launch; sleap-nn itself uses neither
has() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
mkdir -p "$W"

# ---- env
if [ ! -x "$E/bin/sleap-nn" ] || [ ! -e "$G/egl-only/libEGL.so.1" ]; then
  bash "$SH/setup.sh" "$E" "$G" || { echo "setup failed" >&2; exit 1; }
fi

# ---- data: YOLO-pose train/val -> .slp (391 non-1024 px images resized to 1024 px, keypoint-less instances dropped)
if has data; then
  echo "stage data start $(date -Is)"
  LD_LIBRARY_PATH=$G/egl-only "$E/bin/python" -I "$SH/convert_dataset.py" --dataset "$DATASET" --out "$W/data" \
    > "$W/convert_dataset.log" 2>&1 || { echo "stage data failed, see $W/convert_dataset.log" >&2; exit 1; }
fi

# ---- config: sleap-nn's own config generator, non-interactive (top-down recommended for our data)
if has config; then
  echo "stage config start $(date -Is)"
  mkdir "$W/configs_auto" || exit 1
  LD_LIBRARY_PATH=$G/egl-only "$E/bin/sleap-nn" config "$W/data/train.slp" --auto -o "$W/configs_auto/config.yaml" \
    > "$W/config.log" 2>&1 || { echo "stage config failed, see $W/config.log" >&2; exit 1; }
fi

# ---- train: centroid then centered_instance, 60 min wall clock in total (Lightning max_time via train_capped.py)
if has train; then
  echo "stage train start $(date -Is) models=$W/$MODELS"
  [ -e "$W/train.log" ] && { echo "refusing: $W/train.log exists" >&2; exit 2; }
  MODELS=$MODELS SLEAP_ENV=$E SLEAP_GL=$G bash "$SH/train.sh" "$W" > "$W/train.log" 2>&1
  rc=$?; echo "exit=$rc" > "$W/train.done"
  [ $rc -eq 0 ] || { echo "stage train failed (rc=$rc), see $W/train.log" >&2; exit 1; }
fi

# ---- track: inference (sleap-nn predict defaults) + classic tracker (../_shared/sleap/tracking_flags.sh) + convert
# (identical to the archived methods/sleap/run_m03.sh)
if has track; then
  if [ "$N" -ge 7200 ]; then OUT=$W/full; else OUT=$W/smoke$N; fi
  echo "stage track start $(date -Is) out=$OUT"
  LOCK=$GPU_LOCK
  export CUDA_VISIBLE_DEVICES=$GPU_ID
  export LD_LIBRARY_PATH=$G/egl-only
  T=${THREADS:-16}                       # CPU threads (cluster rule <= 16 in total)
  export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T NUMEXPR_NUM_THREADS=$T
  source "$SH/tracking_flags.sh"
  mkdir -p "$OUT"
  for f in run.log done tracked.slp result.csv convert.json; do
    [ -e "$OUT/$f" ] && { echo "refusing: $OUT/$f exists" >&2; exit 2; }
  done
  FR=()
  [ "$N" -lt 7200 ] && FR=(--frames "0-$((N-1))")
  (
    echo "start $(date -Is) M03 frames=$N models=$MD out=$OUT flags=${TRACK_FLAGS[*]} threads=$T code=$SH"
    echo "waiting for $LOCK $(date -Is)"
    exec 9>>"$LOCK"
    flock 9
    echo "got lock $(date -Is)"
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
    t0=$(date +%s)
    "$E/bin/sleap-nn" predict -i "$VIDEO" -m "$MD/centroid" -m "$MD/centered_instance" "${FR[@]}" \
        "${TRACK_FLAGS[@]}" --device cuda -o "$OUT/tracked.slp" || exit 1
    t1=$(date +%s); echo "inference+tracking done $(date -Is) ($((t1-t0)) s)"
    exec 9>&-                               # release the GPU lock before the CPU-only conversion
    "$E/bin/python" -I "$SH/convert.py" --slp "$OUT/tracked.slp" --out "$OUT" --n-frames "$N" --dets "$DETS" || exit 1
    t2=$(date +%s); echo "convert done $(date -Is) ($((t2-t1)) s); total $((t2-t0)) s"
  ) > "$OUT/run.log" 2>&1
  rc=$?
  echo "exit=$rc" > "$OUT/done"
  echo "stage track end $(date -Is) rc=$rc result=$OUT/result.csv"
  exit $rc
fi
