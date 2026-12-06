#!/bin/bash
# Prerender several realistic rooms in one Slurm array (dataset v3, EXPERIMENTS #13): task id -> (room, chunk).
# LIST = a text file with one room per line: "<scene.blend> <poses.npz> <frames dir>"; CHUNKS = chunks per room.
#   LIST=outputs/blender_rooms/v3/render_list.txt CHUNKS=4 sbatch --array=0-39%4 scripts/slurm/room_render_multi.sbatch
# (%4 keeps at most 4 A5000s busy.) Re-running is safe: frames on disk are skipped.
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
C="${CHUNKS:-4}"
T="${SLURM_ARRAY_TASK_ID:-0}"
read -r BLEND POSES FRAMES < <(sed -n "$(( T / C + 1 ))p" "${LIST:?}")
echo "task $T: room line $(( T / C + 1 )), chunk $(( T % C ))/$C: $BLEND"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "no GPU"
export TMPDIR="/tmp/$USER-blender-${SLURM_JOB_ID}-$T" XDG_CACHE_HOME="/tmp/$USER-blender-${SLURM_JOB_ID}-$T/cache"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
"$BLENDER" -b --factory-startup -noaudio -P scripts/render/room_batch_render.py -- \
  --blend "$BLEND" --poses "$POSES" --frames "$FRAMES" --chunk $(( T % C )) --chunks "$C" \
  --samples "${SAMPLES:-16}" --device gpu
