#!/bin/bash
# EXPERIMENTS #21: occupancy world model on simulated scans (one A5000).
#   NAME=sim_h9 ARGS="--data outputs/occ/sim_train --val outputs/occ/sim_val" sbatch scripts/slurm/occ_train.sbatch
#SBATCH --job-name=rc-occ
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1
.venv/bin/python -u -m sandbox.worldmodel.train_occ train ${ARGS:?} --workers 15 --out "outputs/occ/${NAME:?}"
