#!/bin/bash
# EXPERIMENTS #22, real people: any step of scripts/egowalk_eval.py on one small GPU.
#   ARGS="cases --root /usr/xtmp/$USER/egowalk" sbatch scripts/slurm/egowalk.sbatch
#   ARGS="predict --name base_h8 --history 8" sbatch --array=0-3 scripts/slurm/egowalk.sbatch     one shard per array task
#   ARGS="score --names base_h0 base_h8" sbatch scripts/slurm/egowalk.sbatch
#SBATCH --job-name=rc-ego
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-/usr/xtmp/$USER/hf}" TORCH_HOME="${TORCH_HOME:-/usr/xtmp/$USER/torch}"
SHARD=""
[ -n "${SLURM_ARRAY_TASK_COUNT:-}" ] && SHARD="--shard ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}"
.venv/bin/python -u scripts/egowalk_eval.py $ARGS $SHARD
