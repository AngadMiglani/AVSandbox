#!/bin/bash
# EXPERIMENTS #20: does seeing past frames let Cosmos predict a ball? One array task = one shard of the clips.
#   NAME=v4m_h8 MODEL=<planner dir> HIST=8 [START=8] [CLIPDIR=...] [CLIPS=40] sbatch --array=0-1 scripts/slurm/history_eval.sbatch
#SBATCH --job-name=rc-hist
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-/usr/xtmp/$USER/hf}"
.venv/bin/python -u scripts/cosmos_zero_shot.py --model "${MODEL:?}" --clip-dir "${CLIPDIR:-outputs/cosmos/clips_movers_heldout}" \
  --clips "${CLIPS:-40}" --start-frame "${START:-8}" --history "${HIST:-0}" --steps "${STEPS:-30}" --save-pred \
  --shard "${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}" --out "${OUTROOT:-outputs/cosmos/eval_history}/${NAME:?}"
