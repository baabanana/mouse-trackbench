#!/usr/bin/env bash
# M03: train SLEAP top-down models (centroid, then centered_instance) on our 8-point data.
# Called by methods/M03/run.sh (stage "train"); can also be run alone INSIDE the container `trackbench`:
#   MODELS=models bash <repo>/methods/_shared/sleap/train.sh <run> > <run>/train.log 2>&1
# (archived run: MODELS=models_v2 on /workspace/runs/M03_sleap, log train_v2.log; code then at /workspace/methods/sleap/)
# Inputs : <run>/data/{train,val}.slp       (convert_dataset.py)
#          <run>/configs_auto/config_{centroid,centered_instance}.yaml   (sleap-nn config train.slp --auto)
# Outputs: <run>/models/{centroid,centered_instance}/ (best.ckpt, training_config.yaml, logs, eval), <run>/models/{train_*.log,train_times.txt}
# The auto configs are used unchanged except for these overrides (all infrastructure, no model settings):
#   val_labels_path = our val split (instead of a random 10% of train), ckpt_dir/run_name,
#   visualize_preds_during_training=false (saves time; the viz folder would be deleted afterwards anyway),
#   data_pipeline_fw=torch_dataset_cache_img_memory + num_workers=6 (faster loading; sleap-nn allows workers
#   only with caching),
#   preprocessing.ensure_grayscale=true: the generator found the data grayscale (in_channels=1), but some
#   JPEG/PNG frames decode with not-quite-identical channels, are read as 3-channel, and the batch collate
#   failed ("[1,1,512,512] vs [1,3,512,512]", first attempt, models/).
# Time cap: 60 min of wall clock for both stages together (TOTAL_MIN).  Centroid gets CENTROID_MIN of training
# loop; centered_instance gets what is left minus a margin for its setup + evaluation.  See train_capped.py.
set -uo pipefail
R=${1:-/workspace/runs/M03_sleap}
TOTAL_MIN=${TOTAL_MIN:-60}
CENTROID_MIN=${CENTROID_MIN:-30}
MARGIN_MIN=${MARGIN_MIN:-4}
M=${MODELS:-models}            # models dir name under <run> (a failed start -> use a new name, nothing is reused)
E=${SLEAP_ENV:-/workspace/envs/sleap}
G=${SLEAP_GL:-/workspace/envs/sleap-gl}
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # this directory (train_capped.py); was /workspace/methods/sleap
LOCK=${GPU_LOCK:-/workspace/locks/gpu0.lock}
export CUDA_VISIBLE_DEVICES=${GPU_ID:-0}
export LD_LIBRARY_PATH=$G/egl-only
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
[ -e "$R/$M" ] && { echo "refusing: $R/$M exists" >&2; exit 2; }
for f in data/train.slp data/val.slp configs_auto/config_centroid.yaml configs_auto/config_centered_instance.yaml; do
  [ -e "$R/$f" ] || { echo "missing $R/$f" >&2; exit 2; }
done
mkdir "$R/$M"
COMMON=("data_config.val_labels_path=[$R/data/val.slp]" "trainer_config.ckpt_dir=$R/$M"
        "trainer_config.visualize_preds_during_training=false"
        "data_config.preprocessing.ensure_grayscale=true"
        "data_config.data_pipeline_fw=torch_dataset_cache_img_memory"
        "trainer_config.train_data_loader.num_workers=6" "trainer_config.val_data_loader.num_workers=6")
echo "waiting for $LOCK $(date -Is)"
exec 9>>"$LOCK"
flock 9
echo "got lock $(date -Is)"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
T0=$(date +%s)
echo "stage centroid start $(date -Is) cap=${CENTROID_MIN}min"
SLEAP_TRAIN_MAX_MIN=$CENTROID_MIN "$E/bin/python" -I "$D/train_capped.py" "$R/configs_auto/config_centroid.yaml" \
  "${COMMON[@]}" trainer_config.run_name=centroid > "$R/$M/train_centroid.log" 2>&1
rc1=$?
T1=$(date +%s)
echo "stage centroid end $(date -Is) rc=$rc1 wall=$(( (T1-T0) ))s"
[ $rc1 -eq 0 ] || { echo "centroid stage failed, not starting centered_instance"; exit 1; }
LEFT=$(( TOTAL_MIN*60 - (T1-T0) - MARGIN_MIN*60 ))
CI_MIN=$(python3 -c "print(round($LEFT/60, 2))")
echo "stage centered_instance start $(date -Is) cap=${CI_MIN}min"
SLEAP_TRAIN_MAX_MIN=$CI_MIN "$E/bin/python" -I "$D/train_capped.py" "$R/configs_auto/config_centered_instance.yaml" \
  "${COMMON[@]}" trainer_config.run_name=centered_instance > "$R/$M/train_centered_instance.log" 2>&1
rc2=$?
T2=$(date +%s)
echo "stage centered_instance end $(date -Is) rc=$rc2 wall=$(( (T2-T1) ))s"
printf 'centroid_wall_s=%s\ncentered_instance_wall_s=%s\ntotal_wall_s=%s\ncentroid_cap_min=%s\ncentered_instance_cap_min=%s\nrc=%s,%s\n' \
  $((T1-T0)) $((T2-T1)) $((T2-T0)) "$CENTROID_MIN" "$CI_MIN" $rc1 $rc2 > "$R/$M/train_times.txt"
cat "$R/$M/train_times.txt"
[ $rc1 -eq 0 ] && [ $rc2 -eq 0 ]
