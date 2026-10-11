#!/usr/bin/env bash
#SBATCH --job-name=agent-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${PROJECT_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_DIR"
export JAVA_TOOL_OPTIONS="${JAVA_TOOL_OPTIONS:-} -XX:-UsePerfData"
exec bash scripts/with_server.sh bash scripts/evaluate.sh
