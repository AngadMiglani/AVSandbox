#!/bin/bash
# EXPERIMENTS #15: Cosmos teacher data for distillation, one shard per array task (125 start views x 12 plans).
#   MODEL=<export_iter_*/planner> sbatch --array=0-7 scripts/slurm/distill_teacher.sbatch     -> outputs/distill/teacher_<TAG>
#   realistic rooms: ARGS="--views-root <blender v3 dir> --keep-imagined" TAG=v3 ...
#SBATCH --job-name=rc-distill-teacher
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-/usr/xtmp/$USER/hf}"
.venv/bin/python -u scripts/distill_teacher.py --teacher cosmos --cosmos-model "${MODEL:?set MODEL}" \
  --cosmos-steps "${STEPS:-4}" --starts "${STARTS:-125}" --shard "${SLURM_ARRAY_TASK_ID:-0}" \
  --out "outputs/distill/teacher_${TAG:-v2}" ${ARGS:-}
