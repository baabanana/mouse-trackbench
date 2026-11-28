#!/usr/bin/env bash
# One command: from the two release packages, verify them, rescore every run, rebuild the final table, and compare
# everything with the results package and with results/final_table.csv in this repository.
#
#   scripts/reproduce.sh --data <rec1-identity-gold-4min-v1 dir> --results <trackbench-results-v1 dir> [--work <new dir>]
#
# --data / --results are the package directories (with SHA256SUMS, MANIFEST.sha256 and the tar). --work defaults to a new
# temporary directory. Takes about 2 minutes on a laptop. Exit 0 only when every number is identical.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DATA= RESULTS= WORK=
while [ $# -gt 0 ]; do
  case $1 in
    --data) DATA=$2; shift 2 ;; --results) RESULTS=$2; shift 2 ;; --work) WORK=$2; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$DATA" ] && [ -n "$RESULTS" ] || { sed -n '2,9p' "$0"; exit 2; }
WORK=${WORK:-$(mktemp -d)/reproduce}
[ -e "$WORK" ] && { echo "exists: $WORK" >&2; exit 1; }
mkdir -p "$WORK"
PY="uv run --frozen python -I"
step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }

step "verify and extract the packages"
$PY scripts/verify_release.py "$DATA" --extract-to "$WORK/data"
$PY scripts/verify_release.py "$RESULTS" --extract-to "$WORK/results"
D=$(ls -d "$WORK"/data/*/); R=$(ls -d "$WORK"/results/*/)
export TRACKBENCH_KIT="${D}eval_kit" TRACKBENCH_SCORED="$WORK/scored" TRACKBENCH_KIT_PY="$ROOT/.venv/bin/python"
IDS="B02 B03 G01 G02 G03 X02 X03 M01 M02 M03 M04 M04b M05"

step "score every run (eval/score.py, eval/retention.py)"
for i in $IDS; do $PY eval/score.py "${R}results/$i.csv" "$WORK/scored/$i" --label $i > /dev/null; echo "  $i"; done
for m in start first_seen start_subset; do $PY eval/retention.py --mode $m $IDS > /dev/null; done

step "final table"
$PY eval/final_table.py "$WORK/final_table"

step "compare with the results package and with results/final_table.csv"
$PY eval/compare_rebuild.py "${R}scored" "$WORK/scored" "${R}final_table.csv" "$WORK/final_table.csv" $IDS > "$WORK/check_vs_package.md"
tail -n 1 "$WORK/check_vs_package.md"
$PY eval/compare_rebuild.py "${R}scored" "$WORK/scored" results/final_table.csv "$WORK/final_table.csv" $IDS > "$WORK/check_vs_repo.md"
tail -n 1 "$WORK/check_vs_repo.md"
printf '\n\033[1;32mreproduced: every number identical\033[0m  (details: %s)\n' "$WORK/check_vs_package.md"
