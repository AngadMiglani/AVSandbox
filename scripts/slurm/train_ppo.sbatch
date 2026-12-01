#!/bin/bash
# Train + evaluate one PPO variant on a CPU node (PPO here is CPU-bound; no GPU needed).
# Usage: NAME=lidar_stuck ARGS="--stuck" sbatch scripts/slurm/train_ppo.sbatch
#        NAME=lidar_exp_prox ARGS="--reward exp_prox" sbatch scripts/slurm/train_ppo.sbatch
#SBATCH --job-name=rc-ppo
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=10
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
.venv/bin/python -m sandbox.rl.train_ppo --name "${NAME:-lidar}" --envs 8 --steps "${STEPS:-2000000}" ${ARGS:-}
