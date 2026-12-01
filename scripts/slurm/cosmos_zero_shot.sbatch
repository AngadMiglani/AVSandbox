#!/bin/bash
# Phase 5 step 2: Cosmos3-Edge zero-shot on sandbox clips (one 96 GB RTX PRO 6000).
# One-time setup on the cluster (repo root):
#   ~/.local/bin/uv pip install -e ".[dev,learn,rl,cosmos]"
#   .venv/bin/hf auth login        # Hugging Face token (model access); or export HF_TOKEN
# Usage: sbatch scripts/slurm/cosmos_zero_shot.sbatch
#        CLIPS=4 ARGS="--world-scale 1 --out outputs/cosmos/zero_shot_ws1" sbatch scripts/slurm/cosmos_zero_shot.sbatch
#SBATCH --job-name=rc-cosmos-zs
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # the model download (~10+ GB) goes here
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python scripts/cosmos_zero_shot.py --backend diffusers --clips "${CLIPS:-8}" ${ARGS:-}
