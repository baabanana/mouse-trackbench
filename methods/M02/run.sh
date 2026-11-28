#!/usr/bin/env bash
# M02: TRex 2.0.1 official pipeline -- background subtraction + tracking (+ visual identification, which fails; README s.7).
# Run INSIDE the container `trackbench` on gpu-server (CPU only for the archived result; no GPU lock needed):
#   bash methods/M02/run.sh OUT_DIR [N_FRAMES=7200]        e.g. bash methods/M02/run.sh /workspace/runs/M02_rerun
# Steps
#   1. env: if /workspace/envs/trex-cu124 or the nss_wrapper files are missing, build them (methods/_shared/trex/setup.sh cu124)
#   2. TRex: methods/_shared/trex/trex_run.sh m02 OUT N  with SKIP_TRACK=1, i.e. only the `-task convert` call
#      (segmentation + tracking + export, CPU, -auto_train false).  This is exactly how the archived result was made:
#      `SKIP_TRACK=1 CPUS=32-47 bash run_m02.sh /workspace/runs/M02_trex_b` (run_m02.sh = exec trex_run.sh m02 "$@").
#      SKIP_TRACK=0 additionally runs `-task track -auto_train` on GPU1 under gpu1b.lock (the visual-identification
#      attempt; it raises a ValueError at the first epoch evaluation and then hangs until the 15 min timeout).
#   3. convert: methods/_shared/trex/convert.py OUT N convert OUT/result.csv  (frame_id,track_id,cx,cy,w,h + self-check)
# Env overrides (defaults = container layout of the archived run): TREX_ENV, TREX_DIR, VIDEO, PY, CPUS, SKIP_TRACK.
# Writes OUT/{run.log,done,convert.log,trex_params.settings,convert/,track/,result.csv,selfcheck_convert.json}.
# Refuses to reuse OUT (trex_run.sh) and to overwrite result.csv (convert.py).
set -euo pipefail
OUT=${1:?usage: run.sh OUT_DIR [N_FRAMES]}
N=${2:-7200}
D=$(cd "$(dirname "$0")" && pwd)
SH=$D/../_shared/trex
export TREX_ENV=${TREX_ENV:-/workspace/envs/trex-cu124}
export TREX_DIR=${TREX_DIR:-/workspace/methods/trex}
PY=${PY:-/workspace/envs/common3/bin/python}          # shared tool env (pandas, scipy), used read-only
export YOLO_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1      # trex_run.sh sets YOLO_OFFLINE=1 itself as well

# 1. environment (every step of setup.sh skips what already exists)
if [ ! -x "$TREX_ENV/bin/trex" ] || [ ! -e /workspace/envs/trex-nss/lib/libnss_wrapper.so ] \
   || [ ! -e "$TREX_DIR/passwd" ] || [ ! -e "$TREX_DIR/group" ]; then
  bash "$SH/setup.sh" cu124
fi

# 2. TRex (parameters: trex_run.sh, written to OUT/trex_params.settings)
SKIP_TRACK=${SKIP_TRACK:-1} CPUS=${CPUS:-32-47} bash "$SH/trex_run.sh" m02 "$OUT" "$N"

# 3. TRex per-individual npz (OUT/convert/data) -> OUT/result.csv
"$PY" -I "$SH/convert.py" "$OUT" "$N" convert "$OUT/result.csv" > "$OUT/convert_py.log" 2>&1
echo "result: $OUT/result.csv  (self-check: $OUT/selfcheck_convert.json)"
