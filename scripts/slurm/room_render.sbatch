#!/bin/bash
# Prerender car-camera frames in a realistic room (EXPERIMENTS #13 step 2a): one array task = one chunk of the pose file.
#   R=outputs/blender_rooms/room_livingroom_rand_0
#   BLEND=$R/infinigen/scene.blend POSES=$R/v3_pilot/poses.npz FRAMES=$R/v3_pilot/frames \
#     sbatch --array=0-3 scripts/slurm/room_render.sbatch                  # 4 chunks on A5000s (CHUNKS = array size)
#   ... DEVICE=cpu sbatch -p compsci --gres=none -c 16 --array=0-3 scripts/slurm/room_render.sbatch   # CPU nodes
#   ... SAMPLES=32 EXTRA="--limit 40" sbatch scripts/slurm/room_render.sbatch                          # benchmark
# Re-running is safe: frames already on disk are skipped.
#SBATCH --job-name=rc-room-render
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=8:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
BLENDER="${BLENDER:-/usr/xtmp/$USER/blender/blender-4.5.17-linux-x64/blender}"
K="${SLURM_ARRAY_TASK_ID:-0}"
N="${CHUNKS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "no GPU"
export TMPDIR="/tmp/$USER-blender-${SLURM_JOB_ID}-$K" XDG_CACHE_HOME="/tmp/$USER-blender-${SLURM_JOB_ID}-$K/cache"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
"$BLENDER" -b --factory-startup -noaudio -P scripts/render/room_batch_render.py -- \
  --blend "${BLEND:?}" --poses "${POSES:?}" --frames "${FRAMES:?}" --chunk "$K" --chunks "$N" \
  --samples "${SAMPLES:-16}" --device "${DEVICE:-gpu}" ${EXTRA:-}
