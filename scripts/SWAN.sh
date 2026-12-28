#!/usr/bin/env bash
set -euo pipefail

SEED="${1:-2027}"
DATA_PATH="${DATA_PATH:-./dataset}"
SAVE_PATH="${SAVE_PATH:-./checkpoints}"

python run.py \
  --dataset SWAN \
  --mode both \
  --data_path "${DATA_PATH}" \
  --model_save_path "${SAVE_PATH}" \
  --seed "${SEED}" \
  --batch_size 16 \
  --accumulation_steps 16
