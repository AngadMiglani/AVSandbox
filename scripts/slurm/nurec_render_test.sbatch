#!/bin/bash
# EXPERIMENTS #7: start NVIDIA's NuRec renderer (NRE, Apptainer) on one GPU and run the render test.
# Needs: scripts/slurm/nre_pull.sbatch done, a scene in /usr/xtmp/$USER/nurec/scenes (docs/NUREC.md).
# Usage: sbatch scripts/slurm/nurec_render_test.sbatch      -> outputs/nurec/render_test/grid.png
#        ARGS="--at 0.6" sbatch scripts/slurm/nurec_render_test.sbatch
#        SCRIPT=scripts/nurec_drive_video.py sbatch scripts/slurm/nurec_render_test.sbatch   (drive video)
#SBATCH --job-name=rc-nurec-test
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
NUREC="/usr/xtmp/$USER/nurec"
SIF="$NUREC/nre-ga_26.04.01.sif"
PORT=$(( 50300 + SLURM_JOB_ID % 200 ))
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
mkdir -p "/tmp/$USER-nre" "$NUREC/ptx_cache"
# serve-grpc flags as in AlpaSim's base_config.yaml (no ego-hood masks; one scene, one worker).
# The image is read-only under Apptainer: NRE writes a CUDA ptx cache inside /app, so bind a writable
# folder there, and --writable-tmpfs catches any other small writes.
apptainer exec --nv --cleanenv --writable-tmpfs --home "/tmp/$USER-nre" \
  --bind "$NUREC/scenes:/mnt/nre-data" --bind "$NUREC/ptx_cache:/app/run.runfiles/_main/libs/nrend/ptx_cache" \
  --env XDG_CACHE_HOME=/tmp/$USER-nre/.cache,OMP_NUM_THREADS=1 \
  "$SIF" /app/run serve-grpc --port="$PORT" --host=127.0.0.1 \
  --artifact-glob="/mnt/nre-data/**/*.usdz" --no-enable-nrend --cache-size=2 --max-workers=1 \
  > "slurm-nre-server-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
sleep 5
kill -0 $SERVER || { echo "NRE server exited:"; tail -50 "slurm-nre-server-$SLURM_JOB_ID.log"; exit 1; }
VIDEO=$(ls "$NUREC"/scenes/sample_set/*/*/camera_front_wide_120fov.mp4 2>/dev/null | head -1 || true)
.venv/bin/python -u "${SCRIPT:-scripts/nurec_render_test.py}" --address "127.0.0.1:$PORT" ${VIDEO:+--video "$VIDEO"} ${ARGS:-} \
  || { echo "--- server log"; tail -60 "slurm-nre-server-$SLURM_JOB_ID.log"; exit 1; }
echo "--- server log (tail)"; tail -15 "slurm-nre-server-$SLURM_JOB_ID.log"
