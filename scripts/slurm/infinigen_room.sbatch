#!/bin/bash
# EXPERIMENTS #13: generate one realistic indoor room with Infinigen (CPU node) and save it as a .blend, plus a quick
# low-sample overview render from Infinigen's own camera. Install first: scripts/render/install_infinigen.sh.
#   sbatch scripts/slurm/infinigen_room.sbatch                         living room, seed 0
#   ROOM=room_bedroom_rand SEED=3 sbatch scripts/slurm/infinigen_room.sbatch
# Output: outputs/blender_rooms/<room>_<seed>/ (scene .blend, overview image, time_v.txt with wall clock + peak memory)
#SBATCH --job-name=rc-infinigen-room
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
ROOM="${ROOM:-room_livingroom_rand}"
SEED="${SEED:-0}"
OUT="$PWD/outputs/blender_rooms/${ROOM}_${SEED}"
mkdir -p "$OUT"
IG=/usr/xtmp/$USER/infinigen/venv/bin/infinigen
/usr/bin/time -v -o "$OUT/time_v.txt" "$IG" "$ROOM" render_cycles --seed "$SEED" --output "$OUT/infinigen" \
  --save_blend -r 960 540 -s 32 --cpu_threads "${SLURM_CPUS_PER_TASK:-8}"
# (Infinigen's own camera needs an integer sensor width for the aspect ratio: 832x480 fails, 16:9 works. The car's
#  832x480 camera is set up separately by scripts/render/room_camera.py.)
grep -E "Elapsed|Maximum resident" "$OUT/time_v.txt"
find "$OUT" -name "*.blend" -o -name "*.png" -o -name "*.exr" -o -name "*.webp" | head -20
echo "ROOM OK: $OUT"
