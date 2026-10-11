#!/usr/bin/env bash
#SBATCH --job-name=agent-cd
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${PROJECT_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_DIR"
: "${MODEL:?Set MODEL}"
: "${DATA:?Set DATA to a visit manifest}"
: "${OUT:?Set OUT}"
python -m cdup.training.sft --model "$MODEL" --data "$DATA" --out "$OUT" \
  --epochs "${EPOCHS:-1}" --max-len "${MAX_LENGTH:-8192}" --save-steps "${SAVE_STEPS:-100}"
