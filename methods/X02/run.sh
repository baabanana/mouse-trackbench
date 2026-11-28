#!/usr/bin/env bash
# X02: TRex 2.0.1 tracking (+ visual identification, which fails; README s.7) on the v4 detector boxes
#      (detect_type precomputed).  Same TRex version and tracking parameters as M02 except track_size_filter (README s.3).
# Run INSIDE the container `trackbench` on gpu-server (CPU only for the archived result; no GPU lock needed):
#   bash methods/X02/run.sh OUT_DIR [N_FRAMES=7200]        e.g. bash methods/X02/run.sh /workspace/runs/X02_rerun
# Steps
#   1. env: if /workspace/envs/trex-cu124 or the nss_wrapper files are missing, build them (methods/_shared/trex/setup.sh cu124)
#   2. input: if V4CSV does not exist, make it from /workspace/data/v4_detections_window.csv
#      (methods/_shared/trex/prep.py precomputed: frames 4052512-4059711, score >= 0.35, columns frame,x,y,w,h,
#      frame = frame_id - 4052512, x,y = TOP-LEFT corner).  The archived file is
#      /workspace/runs/trex_prep/v4_precomputed_k0-7199_s035.csv (sha256 d50ed7d6...3bd4).
#   3. TRex: methods/_shared/trex/trex_run.sh x02 OUT N  with SKIP_TRACK=1, i.e. only the `-task convert` call
#      (reads the boxes + tracking + export, CPU, -auto_train false).  This is exactly how the archived result was made:
#      `SKIP_TRACK=1 CPUS=48-63 bash run_x02.sh /workspace/runs/X02_trex_v4det_c` (run_x02.sh = exec trex_run.sh x02 "$@").
#      SKIP_TRACK=0 additionally runs `-task track -auto_train` on GPU1 under gpu1b.lock (the visual-identification
#      attempt; it raises a ValueError at the first epoch evaluation and then hangs until the 15 min timeout).
#   4. convert: methods/_shared/trex/convert.py OUT N convert OUT/result.csv  (frame_id,track_id,cx,cy,w,h + self-check)
# Env overrides (defaults = container layout of the archived run): TREX_ENV, TREX_DIR, VIDEO, V4CSV, PY, CPUS, SKIP_TRACK.
# Writes OUT/{run.log,done,convert.log,trex_params.settings,v4_precomputed.csv,convert/,track/,result.csv,
# selfcheck_convert.json}.  Refuses to reuse OUT (trex_run.sh) and to overwrite result.csv (convert.py).
set -euo pipefail
OUT=${1:?usage: run.sh OUT_DIR [N_FRAMES]}
N=${2:-7200}
D=$(cd "$(dirname "$0")" && pwd)
SH=$D/../_shared/trex
export TREX_ENV=${TREX_ENV:-/workspace/envs/trex-cu124}
export TREX_DIR=${TREX_DIR:-/workspace/methods/trex}
export V4CSV=${V4CSV:-/workspace/runs/trex_prep/v4_precomputed_k0-7199_s035.csv}
PY=${PY:-/workspace/envs/common3/bin/python}          # shared tool env (pandas, scipy), used read-only
export YOLO_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1      # trex_run.sh sets YOLO_OFFLINE=1 itself as well

# 1. environment (every step of setup.sh skips what already exists)
if [ ! -x "$TREX_ENV/bin/trex" ] || [ ! -e /workspace/envs/trex-nss/lib/libnss_wrapper.so ] \
   || [ ! -e "$TREX_DIR/passwd" ] || [ ! -e "$TREX_DIR/group" ]; then
  bash "$SH/setup.sh" cu124
fi

# 2. detector boxes in TRex's precomputed CSV format (prep.py refuses to overwrite)
if [ ! -e "$V4CSV" ]; then
  mkdir -p "$(dirname "$V4CSV")"
  "$PY" -I "$SH/prep.py" precomputed "$V4CSV"
fi

# 3. TRex (parameters: trex_run.sh, written to OUT/trex_params.settings; the CSV is copied to OUT/v4_precomputed.csv)
SKIP_TRACK=${SKIP_TRACK:-1} CPUS=${CPUS:-48-63} bash "$SH/trex_run.sh" x02 "$OUT" "$N"

# 4. TRex per-individual npz (OUT/convert/data) -> OUT/result.csv
"$PY" -I "$SH/convert.py" "$OUT" "$N" convert "$OUT/result.csv" > "$OUT/convert_py.log" 2>&1
echo "result: $OUT/result.csv  (self-check: $OUT/selfcheck_convert.json)"
