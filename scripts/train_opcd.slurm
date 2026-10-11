#!/usr/bin/env bash
#SBATCH --job-name=agent-opcd
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${PROJECT_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_DIR"
exec bash scripts/train_opcd.sh
