#!/bin/bash
# EXPERIMENTS #10: Cosmos3-Nano policy mode, zero-shot, on a sandbox frame and a NuRec street frame.
# Usage: sbatch scripts/slurm/cosmos_policy_smoke.sbatch        (first run downloads Nano, ~35 GB, to $HF_HOME)
#SBATCH --job-name=rc-cosmos-policy
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-/usr/xtmp/$USER/hf}"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -u scripts/cosmos_policy_smoke.py ${ARGS:-}
