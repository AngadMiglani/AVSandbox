#!/bin/bash
# EXPERIMENTS #24: drive through the real places with recorded people, one shard per array task (CPU).
#   NAME=learned ARGS="--condition learned --occ-model models/occ_forecast.pt" sbatch --array=0-15 scripts/slurm/replay_run.sbatch
#SBATCH --job-name=rc-replay
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=3:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=2
.venv/bin/python -u scripts/egowalk_replay.py run ${ARGS:?} --shard "${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}" \
  --out "outputs/replay/${NAME:?}"
