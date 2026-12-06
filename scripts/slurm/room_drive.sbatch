#!/bin/bash
# Closed-loop drive in a held-out realistic room (EXPERIMENTS #13): camera_only.py --room-dir on one A5000 (OWLv2 and
# the probe on the GPU; frames from the prerendered grid). Defaults: the living room, sofa goal, coarse 20 cm grid.
#   sbatch scripts/slurm/room_drive.sbatch
#   ROOM=outputs/blender_rooms/v3/bedroom_rand_2 GRID=grid CONDITIONS="camera_reactive camera_imagine_sim" sbatch ...
#SBATCH --job-name=rc-room-drive
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=. HF_HOME="/usr/xtmp/$USER/hf" HF_HUB_OFFLINE=1
PY="${PY:-/usr/xtmp/$USER/avs-blender-venv/bin/python}"
ROOM="${ROOM:-outputs/blender_rooms/v3/livingroom_rand_3}"
nvidia-smi --query-gpu=name --format=csv,noheader
"$PY" -u scripts/camera_only.py --room-dir "$ROOM" --grid "${GRID:-grid20}" \
  --conditions ${CONDITIONS:-camera_reactive} --goal "${GOAL:-object}" --detector owl \
  --seconds "${SECONDS_:-120}" --video --probe "${PROBE:-models/probe.pt}" \
  --out "${OUT:-outputs/blender_rooms/v3/drives/$(basename "$ROOM")_${GRID:-grid20}}" ${ARGS:-}
