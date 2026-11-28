#!/usr/bin/env bash
# M04: DeepLabCut 3.0.2 multi-animal (PyTorch engine), trained on our 8-point dataset, analyze_videos with the default
# auto_track and n_tracks=19; result.csv in the common format. Single entry point, run inside container trackbench:
#
#   bash methods/M04/run.sh <out_dir (must not exist)> [--video MP4] [--data DIR] [--project-config CONFIG_YAML]
#
#   --video           video to analyse (default /workspace/data/rec1_0000-0400.mp4; frame k -> frame_id 4052512 + k)
#   --data            Ultralytics YOLO-pose 8-point dataset (default
#                     <pose8-v4-full>/yolo_pose8_v4)
#   --project-config  skip project creation, training and evaluation and analyse with an already trained AND evaluated
#                     project (read only), e.g. the archived /workspace/runs/M04_dlc/project/M04pose8-tb-2026-11-26/config.yaml
#   env: DLC_ENV (default /workspace/envs/dlc-v2; created with methods/M04/env.txt if missing), GPU (default 1),
#        GPU_LOCK (default /workspace/locks/gpu1.lock), DLC_CACHE (HF/torch cache parent, default <out_dir>)
#
# Stages (what the archived run /workspace/runs/M04_dlc did, in order):
#   1 env      setup.sh (only if DLC_ENV is missing)
#   2 project  make_project.py -> <out>/project/M04pose8-tb-<date>/  (shuffles 1 and 2, same split)
#   3 train    train.sh CFG 2 80 56   (shuffle 2, 80 epochs, `timeout 56m`)
#              [the archived run also ran a 2-epoch timing probe on shuffle 1 (train.sh CFG 1 2 12) before this;
#               it does not touch shuffle 2 and is not repeated here]
#   4 evaluate evaluate.sh CFG 2      (val metrics; also prunes the PAF graph that analyze_videos then uses)
#   5 analyze  analyze.sh CFG VIDEO <out>/analyze 2   (analyze_videos, auto_track=True, n_tracks=19)
#   6 convert  convert.py -> <out>/result.csv (+ result_selfcheck.json)
set -euo pipefail
usage() { sed -n '5,13p' "$0" >&2; exit 2; }
[ $# -ge 1 ] || usage
OUT=$1; shift
VIDEO=/workspace/data/rec1_0000-0400.mp4
DATA=<pose8-v4-full>/yolo_pose8_v4
CFG=
while [ $# -gt 0 ]; do
  case $1 in
    --video) VIDEO=$2; shift 2 ;;
    --data) DATA=$2; shift 2 ;;
    --project-config) CFG=$2; shift 2 ;;
    *) usage ;;
  esac
done
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SHARED=$(cd "$HERE/../_shared/dlc" && pwd)
[ -e "$OUT" ] && { echo "exists: $OUT" >&2; exit 1; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export DLC_ENV=${DLC_ENV:-/workspace/envs/dlc-v2} GPU=${GPU:-1} GPU_LOCK=${GPU_LOCK:-/workspace/locks/gpu1.lock}
export DLC_CACHE=${DLC_CACHE:-$OUT}
export MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen HF_HUB_DISABLE_TELEMETRY=1 YOLO_OFFLINE=1
echo "M04 start $(date -u +%FT%TZ) out=$OUT video=$VIDEO project_config=${CFG:-<new>} env=$DLC_ENV gpu=$GPU lock=$GPU_LOCK"

# 1 env
if [ ! -x "$DLC_ENV/bin/python" ]; then
  bash "$SHARED/setup.sh" "$DLC_ENV" "$HERE/env.txt" 2>&1 | tee "$OUT/setup.log"
fi

if [ -z "$CFG" ]; then
  # 2 project (DLC names the project folder after today's date)
  HF_HUB_OFFLINE=1 "$DLC_ENV/bin/python" "$SHARED/make_project.py" --data "$DATA" --workdir "$OUT/project" --video "$VIDEO" \
    2>&1 | tee "$OUT/make_project.log"
  CFG=$(ls "$OUT"/project/M04pose8-tb-*/config.yaml)
  # 3 train (downloads the ImageNet weights timm/resnet50_gn.a1h_in1k into $DLC_CACHE/hf_home unless cached)
  bash "$SHARED/train.sh" "$CFG" 2 80 56 2>&1 | tee "$OUT/train_main.log"
  # 4 evaluate (+ PAF graph pruning written into the shuffle-2 model config)
  bash "$SHARED/evaluate.sh" "$CFG" 2 2>&1 | tee "$OUT/evaluate.log"
else
  # an existing project is only read: it must already be evaluated (PAF graph pruned), as the archived one is
  PCFG=$(ls "$(dirname "$CFG")"/dlc-models-pytorch/iteration-0/*shuffle2/test/pose_cfg.yaml)
  grep -q '^paf_best:' "$PCFG" || { echo "not evaluated (no paf_best in $PCFG): run evaluate.sh first" >&2; exit 1; }
fi

# 5 analyze (inference + ellipse tracklets + stitching)
bash "$SHARED/analyze.sh" "$CFG" "$VIDEO" "$OUT/analyze" 2 2>&1 | tee "$OUT/analyze.log"

# 6 convert to the common CSV (box = keypoints with likelihood >= project pcutoff 0.6, >= 20 px per side)
H5=$(ls "$OUT"/analyze/*_el.h5)
"$DLC_ENV/bin/python" "$SHARED/convert.py" --h5 "$H5" --config "$CFG" --out "$OUT/result.csv" 2>&1 | tee "$OUT/convert.log"
sha256sum "$OUT/result.csv"
echo "M04 end $(date -u +%FT%TZ)"
