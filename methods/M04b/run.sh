#!/usr/bin/env bash
# M04b: M04 + deeplabcut.transformer_reID (DLC 3.0.2 defaults, n_tracks=19) on M04's detections and ellipse tracklets;
# result.csv in the common format. Single entry point, run inside container trackbench:
#
#   bash methods/M04b/run.sh <out_dir (must not exist)> --m04-run <dir written by methods/M04/run.sh>
#   bash methods/M04b/run.sh <out_dir (must not exist)> --project-config CONFIG_YAML --m04-analyze DIR
#     archived inputs: --project-config /workspace/runs/M04_dlc/project/M04pose8-tb-2026-11-26/config.yaml
#                      --m04-analyze /workspace/runs/M04_dlc/full_b
#   env: DLC_ENV (default /workspace/envs/dlc-v2; created with methods/M04b/env.txt if missing), GPU (default 1),
#        GPU_LOCK (default /workspace/locks/gpu1.lock), DLC_CACHE (HF/torch cache parent, default <out_dir>)
#   Disk: about 15 GB in <out_dir> for the 4-min video (backbone feature file *_bpt_features.pickle.db, 14.7 GB).
#
# Stages: 1 env (setup.sh only if DLC_ENV is missing) -> 2 run_reid.sh (copies M04's pickles, then
# create_tracking_dataset -> train_tracking_transformer -> stitch_tracklets with the transformer) -> 3 convert.py.
# The M04 inputs are only read.
set -euo pipefail
usage() { sed -n '5,12p' "$0" >&2; exit 2; }
[ $# -ge 1 ] || usage
OUT=$1; shift
CFG=; SRC=
while [ $# -gt 0 ]; do
  case $1 in
    --m04-run) CFG=$(ls "$2"/project/M04pose8-tb-*/config.yaml); SRC=$2/analyze; shift 2 ;;
    --project-config) CFG=$2; shift 2 ;;
    --m04-analyze) SRC=$2; shift 2 ;;
    *) usage ;;
  esac
done
[ -n "$CFG" ] && [ -n "$SRC" ] || usage
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SHARED=$(cd "$HERE/../_shared/dlc" && pwd)
[ -e "$OUT" ] && { echo "exists: $OUT" >&2; exit 1; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export DLC_ENV=${DLC_ENV:-/workspace/envs/dlc-v2} GPU=${GPU:-1} GPU_LOCK=${GPU_LOCK:-/workspace/locks/gpu1.lock}
export DLC_CACHE=${DLC_CACHE:-$OUT}
export MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 YOLO_OFFLINE=1
echo "M04b start $(date -u +%FT%TZ) out=$OUT config=$CFG m04_analyze=$SRC env=$DLC_ENV gpu=$GPU lock=$GPU_LOCK"

# 1 env
if [ ! -x "$DLC_ENV/bin/python" ]; then
  bash "$SHARED/setup.sh" "$DLC_ENV" "$HERE/env.txt" 2>&1 | tee "$OUT/setup.log"
fi

# 2 transformer re-ID + stitching
bash "$SHARED/run_reid.sh" "$CFG" "$SRC" "$OUT/reid" 2 2>&1 | tee "$OUT/reid.log"

# 3 convert to the common CSV (same box rule as M04)
H5=$(ls "$OUT"/reid/*_el_tr.h5)
"$DLC_ENV/bin/python" "$SHARED/convert.py" --h5 "$H5" --config "$CFG" --out "$OUT/result.csv" 2>&1 | tee "$OUT/convert.log"
sha256sum "$OUT/result.csv"
echo "M04b end $(date -u +%FT%TZ)"
