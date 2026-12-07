#!/bin/bash
# Frame-to-clearance probe on one GPU (any type is plenty).
# Usage: FRAMES=60000 EPOCHS=20 sbatch scripts/slurm/train_probe.sbatch
#   Realistic + raycaster mix (EXPERIMENTS #13): FRAMES=30000 EPOCHS=15 OUT=outputs/probe_real \
#     ARGS="--extra <probe_train.npz> --extra-eval <probe_heldout.npz>" PY=<python> sbatch --gres=gpu:a5000:1 ...
#SBATCH --job-name=rc-probe
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=.
"${PY:-.venv/bin/python}" -u -m sandbox.probe --frames "${FRAMES:-60000}" --epochs "${EPOCHS:-20}" \
  --out "${OUT:-outputs/probe_cluster}" ${ARGS:-}
