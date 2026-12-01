#!/bin/bash
# The 50-task comparison table (CPU). Override MODELS to choose agents.
# Usage: MODELS="bicycle mlp ppo:outputs/ppo/lidar_map/final.zip" sbatch scripts/slurm/evaluate.sbatch
#SBATCH --job-name=rc-eval
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
.venv/bin/python scripts/evaluate.py --methods mppi --models ${MODELS:-bicycle mlp} -q
