#!/bin/bash
# EXPERIMENTS #9: camera-only driving with Cosmos imagining each candidate's future (one 96 GB GPU).
# Usage: sbatch scripts/slurm/camera_only.sbatch                      all rooms in one job
#        sbatch --array=0-5 scripts/slurm/camera_only.sbatch         one room per GPU, in parallel (~6x faster)
#        sbatch --array=0-5 --gres=gpu:a5000:1 scripts/slurm/camera_only.sbatch   on 24 GB A5000s (Edge needs ~12 GB;
#        not "any GPU": some nodes mix in P100s, which lack bf16)
#        CONDITIONS="camera_cosmos camera_reactive" ARGS="--rooms corridor doorway" sbatch scripts/slurm/camera_only.sbatch
#        No GPU needed (camera_reactive, camera_imagine_sim): sbatch -p compsci --gres=none --array=0-5 ...
#        OUT_ROOT=outputs/explore_cluster/<name> keeps a run's results apart (default outputs/camera_only_cluster)
#SBATCH --job-name=rc-camera-only
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-/usr/xtmp/$USER/hf}"
ROOMS=(corner corridor dead_end doorway hallway_rooms living_room)
OUT=${OUT_ROOT:-outputs/camera_only_cluster}
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then   # array job: this task drives one room
  ROOM_ARGS="--rooms ${ROOMS[$SLURM_ARRAY_TASK_ID]}"
  OUT="$OUT/${ROOMS[$SLURM_ARRAY_TASK_ID]}"
fi
.venv/bin/python -u scripts/camera_only.py --conditions ${CONDITIONS:-camera_cosmos} --out "$OUT" ${ROOM_ARGS:-} ${ARGS:-}
