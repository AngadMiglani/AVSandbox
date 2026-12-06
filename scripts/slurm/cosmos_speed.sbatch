#!/bin/bash
# EXPERIMENTS #14: Cosmos imagination speed vs quality (denoising steps, batching, GPU type) on held-out clips.
#   MODEL=<export_iter_*/planner> sbatch scripts/slurm/cosmos_speed.sbatch                         # RTX PRO 6000
#   MODEL=... sbatch --gres=gpu:a5000:1 --job-name=rc-speed-a5000 scripts/slurm/cosmos_speed.sbatch  # A5000
#SBATCH --job-name=rc-cosmos-speed
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-/usr/xtmp/$USER/hf}"
nvidia-smi --query-gpu=name,memory.total --format=csv
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
.venv/bin/python -u scripts/cosmos_speed.py --model "${MODEL:?set MODEL=<planner dir>}" \
  --steps ${STEPS:-30 16 8 4} --batch ${BATCH:-1 6} --clips "${CLIPS:-16}" --out "outputs/cosmos/speed/$GPU" ${ARGS:-}
