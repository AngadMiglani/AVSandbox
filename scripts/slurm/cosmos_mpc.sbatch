#!/bin/bash
# Phase 5 step 5: MPC planning with Cosmos3-Edge imagined video (stop-and-think-and-go).
# Usage: ROOM=corridor COLLISION=map sbatch scripts/slurm/cosmos_mpc.sbatch
#SBATCH --job-name=rc-cosmos-mpc
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
.venv/bin/python -u scripts/run_cosmos_mpc.py --backend diffusers --room "${ROOM:-corridor}" \
  --collision "${COLLISION:-map}" --no-rerun ${ARGS:-}
