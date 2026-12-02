#!/bin/bash
# EXPERIMENTS #9: camera-only driving with Cosmos imagining each candidate's future (one 96 GB GPU).
# Usage: sbatch scripts/slurm/camera_only.sbatch
#        CONDITIONS="camera_cosmos camera_reactive" ARGS="--rooms corridor doorway" sbatch scripts/slurm/camera_only.sbatch
#SBATCH --job-name=rc-camera-only
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-/usr/xtmp/$USER/hf}"
.venv/bin/python -u scripts/camera_only.py --conditions ${CONDITIONS:-camera_cosmos} \
  --out outputs/camera_only_cluster ${ARGS:-}
