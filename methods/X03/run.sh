#!/usr/bin/env bash
# X03 -- SLEAP tracker only (sleap-nn 0.3.5, track-only mode) on the v4 detector's boxes + 8 keypoints.
# Single entry point.  Run INSIDE the container `trackbench` (container layout: data/README.md), CPU only:
#   docker exec -d trackbench bash -c 'bash <repo>/methods/X03/run.sh <out_dir> [n_frames] > <out_dir>.log 2>&1'
#   bash methods/X03/run.sh <out_dir> [n_frames=7200]
# Steps: env (../_shared/sleap/setup.sh if missing) -> v4 detections (score >= 0.35; keypoints with score < 0.2 = missing)
#        -> untracked .slp (make_x03_input.py) -> sleap-nn predict track-only (tracking_flags.sh, same as M03)
#        -> convert.py.  Writes <out>/{run.log,done,x03_input.slp,tracked.slp,result.csv,convert.json}; refuses to overwrite.
# Variables (defaults = what produced the archived result /workspace/runs/X03_sleap_v4det):
#   THREADS=4 (CPU threads)  SLEAP_ENV=/workspace/envs/sleap  SLEAP_GL=/workspace/envs/sleap-gl
#   DETS=/workspace/data/v4_detections_window.csv  VIDEO=/workspace/data/rec1_0000-0400.mp4
set -uo pipefail
OUT=${1:?usage: run.sh <out_dir> [n_frames]}
N=${2:-7200}
D=$(cd "$(dirname "${BASH_SOURCE[0]}")/../_shared/sleap" && pwd)
E=${SLEAP_ENV:-/workspace/envs/sleap}
G=${SLEAP_GL:-/workspace/envs/sleap-gl}
DETS=${DETS:-/workspace/data/v4_detections_window.csv}
VIDEO=${VIDEO:-/workspace/data/rec1_0000-0400.mp4}
export HF_HUB_DISABLE_TELEMETRY=1 YOLO_OFFLINE=1   # sleap-nn uses neither; set for uniformity
if [ ! -x "$E/bin/sleap-nn" ] || [ ! -e "$G/egl-only/libEGL.so.1" ]; then
  bash "$D/setup.sh" "$E" "$G" || { echo "setup failed" >&2; exit 1; }
fi
# --- from here identical to the archived methods/sleap/run_x03.sh (paths as variables)
export LD_LIBRARY_PATH=$G/egl-only
export CUDA_VISIBLE_DEVICES=""          # track-only needs no GPU
T=${THREADS:-4}                        # CPU threads (cluster rule <= 16 in total); archived run: 4
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T NUMEXPR_NUM_THREADS=$T
source "$D/tracking_flags.sh"
mkdir -p "$OUT"
for f in run.log done x03_input.slp tracked.slp result.csv convert.json; do
  [ -e "$OUT/$f" ] && { echo "refusing: $OUT/$f exists" >&2; exit 2; }
done
(
  echo "start $(date -Is) X03 frames=$N out=$OUT flags=${TRACK_FLAGS[*]} threads=$T code=$D"
  t0=$(date +%s)
  "$E/bin/python" -I "$D/make_x03_input.py" --dets "$DETS" --video "$VIDEO" --out "$OUT/x03_input.slp" --n-frames "$N" \
      --min-score 0.35 --min-kp-score 0.2 || exit 1
  t1=$(date +%s); echo "input built $(date -Is) ($((t1-t0)) s)"
  "$E/bin/sleap-nn" predict -i "$OUT/x03_input.slp" "${TRACK_FLAGS[@]}" --device cpu -o "$OUT/tracked.slp" || exit 1
  t2=$(date +%s); echo "tracking done $(date -Is) ($((t2-t1)) s)"
  "$E/bin/python" -I "$D/convert.py" --slp "$OUT/tracked.slp" --out "$OUT" --n-frames "$N" --dets "$DETS" || exit 1
  t3=$(date +%s); echo "convert done $(date -Is) ($((t3-t2)) s); total $((t3-t0)) s"
) > "$OUT/run.log" 2>&1
rc=$?
echo "exit=$rc" > "$OUT/done"
exit $rc
