#!/usr/bin/env bash
set -euo pipefail

SEEDS=(2027 2028 2029 2030 2031)
DATASETS=("$@")
if [ ${#DATASETS[@]} -eq 0 ]; then
  DATASETS=(SWaT SMD PSM HAI MSL SWAN)
fi

SAVE_PATH="${SAVE_PATH:-./checkpoints}"

for ds in "${DATASETS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo ">>> Running ${ds} | Seed ${seed}"
    bash "scripts/${ds}.sh" "${seed}"
  done
done

python utils/summarize_results.py --save_path "${SAVE_PATH}" --datasets "${DATASETS[@]}" --seeds "${SEEDS[@]}"
