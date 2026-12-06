#!/bin/bash
# Dataset v3 (EXPERIMENTS #13): pack + contact sheets + prep for one training room per array task (CPU nodes).
#   FT=/usr/xtmp/$USER/outputs_cosmos/ft_data_v3 sbatch --array=0-9 scripts/slurm/v3_finish.sbatch
#   then: bash scripts/render/v3_finish.sh outputs/blender_rooms/v3 $FT <python> verify
#SBATCH --job-name=rc-v3-finish
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=.
bash scripts/render/v3_finish.sh "${ROOT:-outputs/blender_rooms/v3}" "${FT:?}" \
  "${PY:-/usr/xtmp/$USER/avs-blender-venv/bin/python}" "room:${SLURM_ARRAY_TASK_ID:-0}"
