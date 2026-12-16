#!/bin/bash
# EXPERIMENTS #21: the 200 benchmark tasks (seeds 100000-100199, same as #17/#19) with the 360 deg rig, CPU only.
# One array task = 20 benchmark tasks (~5 min).
#   RUN=movers/surround_now COND=surround_now ARGS="--movers 2" sbatch --array=0-9 scripts/slurm/surround_bench.sbatch
#SBATCH --job-name=rc-sur
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=3:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=2
SEED=$(( ${TASK_SEED:-100000} + 20 * SLURM_ARRAY_TASK_ID ))
.venv/bin/python -u scripts/camera_only.py --tasks 20 --task-seed $SEED --detector color --seconds 120 \
  --conditions "${COND:?}" ${ARGS:-} --out "outputs/surround_bench/${RUN:?}/task_$SEED"
