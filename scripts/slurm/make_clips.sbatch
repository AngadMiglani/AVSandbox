#!/bin/bash
# Fine-tuning data: N driving clips (832x480, 10 fps) on a CPU node.
# Usage: N=2000 sbatch scripts/slurm/make_clips.sbatch
#SBATCH --job-name=rc-clips
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
.venv/bin/python scripts/make_clips.py --n "${N:-2000}" --workers 16 --out outputs/cosmos/train_clips
