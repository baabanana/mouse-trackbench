#!/usr/bin/env bash
# TRex 2.0.1 run (shared by methods/M02/run.sh and methods/X02/run.sh).  Run INSIDE the container `trackbench`:
#   bash trex_run.sh m02|x02|x02coord OUT_DIR [N_FRAMES=7200]
# This is the script the archived results came from (cluster copy /workspace/methods/trex/r10/trex_run.sh); the only
# change since is that the paths below are variables (defaults = the values the archived runs used).
#
# Two TRex calls (official headless batch flow, docs/batch.rst):
#   1. convert : video -> OUT/convert/rec1_0000-0400.pv (+ background, live tracking, export of OUT/convert/data/*.npz)
#                CPU only, no GPU lock.  The archived M02/X02 results are this step's export (SKIP_TRACK=1).
#   2. track   : .pv -> tracking + visual identification (auto_train) -> OUT/track/data/*.npz
#                GPU1 under /workspace/locks/gpu1b.lock (only the identity network uses the GPU).
#                Fails in TRex 2.0.1 on this video (ValueError at the first epoch evaluation, then hangs; README).
# Separate output folders per step, so TRex never rewrites a file of the other step.
# Every parameter is written to OUT/trex_params.settings (also passed with -s).  Refuses to reuse OUT.
# x02coord: 60-frame check of the precomputed x,y convention (check_precomputed_xy.py reads its output).
set -uo pipefail
MODE=${1:?m02|x02|x02coord}
OUT=${2:?output dir}
N=${3:-7200}
ENV=${TREX_ENV:-/workspace/envs/trex-cu124}
GPU_ID=${GPU_ID:-1}
GPU_LOCK=${GPU_LOCK:-/workspace/locks/gpu1b.lock}
CPUS=${CPUS:-32-47}                       # <= 16 cores (brief section 5)
VIDEO=${VIDEO:-/workspace/data/rec1_0000-0400.mp4}
V4CSV=${V4CSV:-/workspace/runs/trex_prep/v4_precomputed_k0-7199_s035.csv}   # made by prep.py precomputed
STEM=$(basename "$VIDEO" .mp4)
TREX_DIR=${TREX_DIR:-/workspace/methods/trex}      # TRex state dir made by setup.sh (passwd/group, home)
TREX_HOME=${TREX_HOME:-$TREX_DIR/home}
NSS_ENV=${NSS_ENV:-/workspace/envs/trex-nss}
NSS_PASSWD=${NSS_PASSWD:-$TREX_DIR/passwd}
NSS_GROUP=${NSS_GROUP:-$TREX_DIR/group}

mkdir "$OUT" || { echo "refusing: $OUT exists" >&2; exit 2; }
mkdir "$OUT/convert" "$OUT/track"
export HOME=$TREX_HOME   # TRex / ultralytics / matplotlib config stays out of the shared HOME
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16
export PATH="$ENV/bin:$PATH" QT_QPA_PLATFORM=offscreen
# uid 1048 has no /etc/passwd entry in the container; TRex's static initialisation does
# getpwuid(getuid())->pw_dir and segfaults on the NULL (gdb on the core: rax=0, read at +0x20 = pw_dir).
# nss_wrapper (conda-forge, env /workspace/envs/trex-nss) supplies a passwd entry for this process only.
export LD_PRELOAD=$NSS_ENV/lib/libnss_wrapper.so \
       NSS_WRAPPER_PASSWD=$NSS_PASSWD NSS_WRAPPER_GROUP=$NSS_GROUP
ulimit -c 0
# no telemetry: ultralytics sends no events with YOLO_OFFLINE=1; TRex's only online call is the release
# check against api.github.com, which runs only if app_check_for_updates = automatically (set to manually below)
export YOLO_OFFLINE=1

# ---------------------------------------------------------------- parameters
# Scene parameters we set (everything else = TRex 2.0.1 defaults):
#   cm_per_pixel 0.16 : v4 keypoints nose->tail_base p90 = 56 px ~ 9 cm adult mouse body (prep.py scene);
#                       meta_real_width = 1024 px * 0.16 so TRex's own conversion agrees.
#   track_size_filter [4,41] cm2 = [156,1600] px2 of thresholded mouse pixels (single-mouse blobs at
#                       threshold 35 were ~400-1300 px2, two touching mice 1700-2800 px2 -> split candidates)
#   track_max_speed 120 cm/s = 750 px/s = 25 px/frame (v4 box nearest-neighbour motion p99.5 = 17 px/frame)
#   track_include     : arena rectangle from the brief (x 45-1010, y 35-990), pixel coords, blob centre test
#   detect_threshold 35: chosen by eye from TRex-rule segmentation previews (15/25/35/50) of 4 frames
{
cat <<EOF
app_check_for_updates = manually
track_max_individuals = 19
cm_per_pixel = 0.16
meta_real_width = 163.84
track_max_speed = 120
track_include = [[[45,35],[1010,35],[1010,990],[45,990]]]
detect_threshold = 35
gpu_torch_device = cuda
auto_train = true
output_fields = [["X",["RAW","WCENTROID"]],["Y",["RAW","WCENTROID"]],["X",["RAW","CENTROID"]],["Y",["RAW","CENTROID"]],["frame",[]],["missing",[]],["num_pixels",[]],["blobid",[]],["blob_x",[]],["blob_y",[]],["blob_width",[]],["blob_height",[]],["tracklet_id",[]],["visual_identification_p",[]],["time",[]]]
EOF
case $MODE in
  m02) echo "detect_type = background_subtraction"
       echo "track_size_filter = [[4,41]]" ;;
  x02|x02coord)
       cp "$V4CSV" "$OUT/v4_precomputed.csv"          # private copy: TRex writes its .pdcache next to it
       echo "detect_type = precomputed"
       # TRex 2.0.1 turns every precomputed box into a FILLED rectangle blob (num_pixels == w*h; the
       # detect_threshold>0 branch in PrecomuptedDetection::apply is not taken here), so the size filter
       # must be in box-area units: v4 box areas p1-p99 = 847-2944 px2 -> [15,92] cm2 = [586,3594] px2.
       # (With M02's [4,41] the first X02 attempt dropped every box > 1600 px2, i.e. half of them.)
       echo "track_size_filter = [[15,92]]"
       echo "detect_precomputed_file = \"$OUT/v4_precomputed.csv\"" ;;
  *) echo "bad mode $MODE" >&2; exit 2 ;;
esac
# x02coord: coordinate-convention check only -- blobs = the raw CSV rectangles (no thresholding)
[ "$MODE" = x02coord ] && echo "detect_threshold = 0"
} > "$OUT/trex_params.settings"

RANGE=()
[ "$N" -lt 7200 ] && RANGE=(-video_conversion_range "[0,$N]")

(
  echo "start $(date -Is) mode=$MODE N=$N env=$ENV cpus=$CPUS"
  trex -v 2>/dev/null | head -3 || true      # TRex 2.0.1 aborts on -v (logged as "Aborted"); harmless, kept as run
  echo "=== 1. convert $(date -Is)"
  taskset -c "$CPUS" env CUDA_VISIBLE_DEVICES="" trex -i "$VIDEO" -d "$OUT/convert" -s "$OUT/trex_params.settings" \
      -task convert -nowindow -auto_quit -auto_train false -gpu_torch_device cpu "${RANGE[@]}" > "$OUT/convert.log" 2>&1
  rc1=$?
  echo "convert rc=$rc1 $(date -Is)"; ls -la "$OUT/convert"
  [ "$MODE" = x02coord ] && exit $rc1
  # SKIP_TRACK=1: stop after step 1 (live tracking export in OUT/convert/data, no visual identification).
  # Used for the final runs because auto_train crashes in TRex 2.0.1 on this video (README).
  [ "${SKIP_TRACK:-0}" = 1 ] && exit $rc1
  [ -e "$OUT/convert/$STEM.pv" ] || { echo "no .pv produced"; exit 3; }
  echo "=== 2. track + auto_train, waiting for $GPU_LOCK $(date -Is)"
  flock "$GPU_LOCK" bash -c '
    echo "got lock $(date -Is)"; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
    export CUDA_VISIBLE_DEVICES='"$GPU_ID"'
    exec timeout -k 60 '"${TRACK_TIMEOUT:-15m}"' taskset -c '"$CPUS"' "$@"' _ trex -i "$OUT/convert/$STEM.pv" -d "$OUT/track" -s "$OUT/trex_params.settings" \
      -task track -nowindow -auto_quit -auto_train > "$OUT/track.log" 2>&1
  rc2=$?
  echo "track rc=$rc2 $(date -Is)"; ls -la "$OUT/track" "$OUT/track/data" 2>/dev/null | head -60
  exit $rc2
) > "$OUT/run.log" 2>&1
rc=$?
echo "exit=$rc" > "$OUT/done"
exit $rc
