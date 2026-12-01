#!/bin/bash
# Phase 5 step 3: frame-to-clearance probe on one GPU (any type is plenty).
# Usage: FRAMES=60000 EPOCHS=20 sbatch scripts/slurm/train_probe.sbatch
#SBATCH --job-name=rc-probe
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
.venv/bin/python -u -m sandbox.probe --frames "${FRAMES:-60000}" --epochs "${EPOCHS:-20}" --out outputs/probe_cluster
