#!/bin/bash
# EXPERIMENTS #13: generate realistic indoor rooms with Infinigen (CPU nodes) and slice each one's referee floor plan.
# Install first: scripts/render/install_infinigen.sh. One array task = one room.
#   sbatch scripts/slurm/infinigen_room.sbatch                                   one living room, seed 0
#   ROOMS="room_livingroom_rand:1 room_bedroom_rand:1 room_kitchen_rand:2" OUT_ROOT=outputs/blender_rooms/v3 \
#     sbatch --array=0-2 scripts/slurm/infinigen_room.sbatch                     several rooms in parallel
#   OVERVIEW=1 ...   also Infinigen's own 960x540 Cycles overview render (6-7 min of CPU; off by default)
# Output: <OUT_ROOT>/<type>_<seed>/scene.blend, time_v.txt (wall clock, peak memory) and camera/floorplan.npz +
# camera/timings.json (floor height, room / free area, poses), from scripts/render/room_camera.py --floorplan-only.
#SBATCH --job-name=rc-infinigen-room
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
read -r -a LIST <<< "${ROOMS:-room_livingroom_rand:0}"
ITEM="${LIST[${SLURM_ARRAY_TASK_ID:-0}]}"
ROOM="${ITEM%%:*}"
SEED="${ITEM##*:}"
OUT="$PWD/${OUT_ROOT:-outputs/blender_rooms}/${ROOM#room_}_${SEED}"   # absolute: Infinigen changes directory
mkdir -p "$OUT"
IG=/usr/xtmp/$USER/infinigen/venv/bin/infinigen
BLENDER="${BLENDER:-/usr/xtmp/$USER/blender/blender-4.5.17-linux-x64/blender}"
RENDER=()
[ -n "${OVERVIEW:-}" ] && RENDER=(render_cycles -r 960 540 -s 32)   # Infinigen's camera needs a 16:9-ish size
/usr/bin/time -v -o "$OUT/time_v.txt" "$IG" "$ROOM" "${RENDER[@]}" --seed "$SEED" --output "$OUT" --save_blend \
  --cpu_threads "${SLURM_CPUS_PER_TASK:-4}"
grep -E "Elapsed|Maximum resident" "$OUT/time_v.txt"
export TMPDIR="/tmp/$USER-blender-${SLURM_JOB_ID}" XDG_CACHE_HOME="/tmp/$USER-blender-${SLURM_JOB_ID}/cache"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
"$BLENDER" -b --factory-startup -noaudio -P scripts/render/room_camera.py -- --blend "$OUT/scene.blend" \
  --out "$OUT/camera" --floorplan-only
echo "ROOM OK: $OUT"
