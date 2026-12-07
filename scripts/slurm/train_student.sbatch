#!/bin/bash
# EXPERIMENTS #15: train the distilled student on teacher shards (TARGET=teacher: learn from Cosmos; gt: control).
#   TAG=v2 TARGET=teacher sbatch --dependency=afterok:<teacher array> scripts/slurm/train_student.sbatch
#SBATCH --job-name=rc-train-student
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
.venv/bin/python -u scripts/train_student.py --data "outputs/distill/teacher_${TAG:-v2}" --target "${TARGET:-teacher}" \
  --epochs "${EPOCHS:-40}" --out "models/student_${TAG:-v2}_${TARGET:-teacher}${SUFFIX:-}.pt" ${ARGS:-}
