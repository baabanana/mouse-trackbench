#!/usr/bin/env bash
# M01 idtracker.ai 6.0.14 -- single entry point: environment (if missing) -> idtracker.ai tracking -> result.csv
#
# Run INSIDE the container `trackbench` (container layout: /workspace/{data,envs,runs,locks}):
#   bash methods/M01/run.sh OUT_DIR [full|smoke]
#     full  : all 7200 frames of rec1_0000-0400.mp4 (archived: /workspace/runs/M01_idtrackerai -> results/M01.csv)
#     smoke : frames [0, 900) only, via tracking_intervals = [[0, 900]] (archived: /workspace/runs/M01_idtrackerai_smoke)
# OUT_DIR must not exist.  Writes OUT_DIR/{settings.toml, settings_smoke.toml, setup.log, run.log, gpu.log,
# idtrackerai.log, session_M01/, convert.log, result.csv, result_convert_stats.json, done}.
#
# Variables (defaults = what produced the archived result):
#   IDT_ENV  /workspace/envs/idtrackerai        uv venv; built with setup.sh if $IDT_ENV/bin/idtrackerai is missing
#   GPU_ID   1                                  physical GPU (settings.toml says device = "cuda:0" = the only visible one)
#   GPU_LOCK /workspace/locks/gpu1b.lock        flock'ed around the tracking step
#   VIDEO    /workspace/data/rec1_0000-0400.mp4 if different, only the video_paths line of OUT_DIR/settings.toml changes
#   V4       /workspace/data/v4_detections_window.csv  used by convert.py for the coordinate self-check only
#
# Tracking command (identical to the archived runs):
#   cd OUT && CUDA_VISIBLE_DEVICES=$GPU_ID idtrackerai --load OUT/settings.toml [OUT/settings_smoke.toml] --output_dir OUT --track
# Conversion command (identical to the archived runs):
#   python -I convert.py --session OUT/session_M01 --out OUT/result.csv [--max-frames 900 in smoke mode]
# Archived scripts: the full run used /workspace/methods/idtrackerai/run_v2.sh, the smoke run the earlier run.sh in the
# same directory (same command and settings; it did not set IDTRACKERAI_DISABLE_ANALYTICS and wrote the raw exit status).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:?usage: run.sh OUT_DIR [full|smoke]}
MODE=${2:-full}
E=${IDT_ENV:-/workspace/envs/idtrackerai}
GPU_ID=${GPU_ID:-1}
GPU_LOCK=${GPU_LOCK:-/workspace/locks/gpu1b.lock}
VIDEO_DEFAULT=/workspace/data/rec1_0000-0400.mp4
VIDEO=${VIDEO:-$VIDEO_DEFAULT}
V4=${V4:-/workspace/data/v4_detections_window.csv}
case "$MODE" in full|smoke) ;; *) echo "mode must be full or smoke" >&2; exit 2;; esac
case "$OUT" in /*) ;; *) OUT=$PWD/$OUT;; esac
[ -e "$OUT" ] && { echo "refusing: $OUT exists, use a new output dir" >&2; exit 2; }
mkdir -p "$OUT"

# ---- 1. environment ---------------------------------------------------------------------------------------------
if [ ! -x "$E/bin/idtrackerai" ]; then
  echo "environment $E missing: running setup.sh" >&2
  bash "$HERE/setup.sh" "$E" > "$OUT/setup.log" 2>&1 || { echo "setup failed, see $OUT/setup.log" >&2; exit 1; }
fi

# ---- 2. settings (copied into OUT; idtracker.ai loads the copies) -------------------------------------------------
cp "$HERE/settings.toml" "$OUT/settings.toml"
if [ "$VIDEO" != "$VIDEO_DEFAULT" ]; then
  sed -i "s#^video_paths = .*#video_paths = [\"$VIDEO\"]#" "$OUT/settings.toml"
fi
LOADS=("$OUT/settings.toml")
if [ "$MODE" = smoke ]; then
  printf '# smoke test: first 30 s only\ntracking_intervals = [[0, 900]]\n' > "$OUT/settings_smoke.toml"
  LOADS+=("$OUT/settings_smoke.toml")
fi

export QT_QPA_PLATFORM=offscreen          # PyQt6 is installed but the --track path never opens a window
# idtracker.ai's CLI posts a usage report (date, platform, idtrackerai/Python version, sys.argv) to
# analytics.polaviejalab.org on every start unless this is set.  (Its PyPI version check has no switch.)
export IDTRACKERAI_DISABLE_ANALYTICS=1
export YOLO_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1   # project-wide convention; idtracker.ai uses neither library
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16
cd "$OUT"                                 # idtrackerai also reads ./local_settings.toml if present: OUT is new, so none

# ---- 3. tracking (GPU, under the lock) ----------------------------------------------------------------------------
(
  echo "start $(date -Is) mode=$MODE out=$OUT"
  "$E/bin/python" -c "import idtrackerai, torch; print('idtrackerai', idtrackerai.__version__, 'torch', torch.__version__)"
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
  echo "waiting for $GPU_LOCK  $(date -Is)"
  flock "$GPU_LOCK" bash -c '
    echo "got lock $(date -Is)"
    nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 20 > "'"$OUT"'/gpu.log" 2>&1 &
    MON=$!
    CUDA_VISIBLE_DEVICES='"$GPU_ID"' "$@"
    rc=$?
    kill $MON 2>/dev/null
    echo "idtrackerai finished $(date -Is) rc=$rc"
    exit $rc' _ "$E/bin/idtrackerai" --load "${LOADS[@]}" --output_dir "$OUT" --track
  rc=$?
  echo "end $(date -Is) rc=$rc"
  exit $rc
) > "$OUT/run.log" 2>&1
raw=$?
# The idtrackerai console script does sys.exit(main()) and main() returns True on success, so a successful run
# exits with status 1 (and a failed one with 0).  Judge success by the log line and the trajectories file instead.
if grep -q "Success" "$OUT/idtrackerai.log" 2>/dev/null && [ -e "$OUT/session_M01/trajectories/trajectories.npy" ]; then
  rc=0
else
  echo "exit=1 idtrackerai_raw_status=$raw (tracking failed, see $OUT/run.log)" > "$OUT/done"
  exit 1
fi

# ---- 4. conversion to the common result.csv (+ coordinate self-check, no scoring) ----------------------------------
# smoke: --max-frames 900 as in the archived smoke conversion (only the stats' frame range and boxes-per-frame
# histogram depend on it; frames outside tracking_intervals have no positions, so result.csv is the same either way)
CONV_EXTRA=()
[ "$MODE" = smoke ] && CONV_EXTRA=(--max-frames 900)
echo "convert start $(date -Is)" > "$OUT/convert.log"
"$E/bin/python" -I "$HERE/convert.py" --session "$OUT/session_M01" --out "$OUT/result.csv" --v4 "$V4" ${CONV_EXTRA[@]+"${CONV_EXTRA[@]}"} >> "$OUT/convert.log" 2>&1
crc=$?
echo "convert end $(date -Is) rc=$crc" >> "$OUT/convert.log"
[ $crc -eq 0 ] || rc=1
echo "exit=$rc idtrackerai_raw_status=$raw convert_status=$crc" > "$OUT/done"
exit $rc
