#!/bin/bash
# Headless Blender render job (docs/RENDER.md). Blender from scripts/render/install_blender.sh.
# Usage (repo root):
#   sbatch scripts/slurm/render.sbatch                                       # R1 smoke test, Cycles on the GPU
#   SCRIPT=scripts/render/smoke_test.py ARGS="--engine eevee --out outputs/render/smoke_eevee.png" sbatch scripts/slurm/render.sbatch
#SBATCH --job-name=rc-render
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
BLENDER="${BLENDER:-/usr/xtmp/$USER/blender/blender-4.5.17-linux-x64/blender}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
# /tmp is a RAM disk on these nodes (BUGS #12): keep Blender's temp files on node-local /tmp only (small),
# its caches out of NFS home.
export TMPDIR="/tmp/$USER-blender-$SLURM_JOB_ID" XDG_CACHE_HOME="/tmp/$USER-blender-$SLURM_JOB_ID/cache"
mkdir -p "$TMPDIR" outputs/render
trap 'rm -rf "$TMPDIR"' EXIT
"$BLENDER" -b --factory-startup -noaudio -P "${SCRIPT:-scripts/render/smoke_test.py}" -- ${ARGS:-}
