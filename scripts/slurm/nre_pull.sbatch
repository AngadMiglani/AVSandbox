#!/bin/bash
# EXPERIMENTS #7: fetch NVIDIA's NuRec renderer (NRE) container as an Apptainer image (no login needed).
# Usage: sbatch scripts/slurm/nre_pull.sbatch       -> /usr/xtmp/$USER/nurec/nre-ga_26.04.01.sif
#SBATCH --job-name=rc-nre-pull
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
OUT="/usr/xtmp/$USER/nurec"
mkdir -p "$OUT"
export APPTAINER_CACHEDIR="$OUT/apptainer-cache"
# not /tmp: it's a RAM disk (tmpfs) on these nodes, and unpacking the 14 GB image there OOM-killed the job (BUGS #12)
export APPTAINER_TMPDIR="$OUT/apptainer-tmp"
mkdir -p "$APPTAINER_TMPDIR"
trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT
df -h "$APPTAINER_TMPDIR" | tail -1
[ -f "$OUT/nre-ga_26.04.01.sif" ] || apptainer pull "$OUT/nre-ga_26.04.01.sif" docker://nvcr.io/nvidia/nre/nre-ga:26.04.01
ls -lh "$OUT"
apptainer exec "$OUT/nre-ga_26.04.01.sif" ls /app | head -20
