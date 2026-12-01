#!/bin/bash
# Queue all of tonight's Phase 5 cluster work (run on the login node from the repo root).
#   bash scripts/slurm/night.sh
set -euo pipefail
git pull --ff-only
~/.local/bin/uv pip install -q -e ".[dev,learn,rl,cosmos]"
mkdir -p logs
zs=$(sbatch --parsable scripts/slurm/cosmos_zero_shot.sbatch)                       # downloads the model first
zs1=$(sbatch --parsable --dependency=afterany:$zs \
      --export=ALL,CLIPS=8,ARGS="--world-scale 1 --out outputs/cosmos/zero_shot_ws1" scripts/slurm/cosmos_zero_shot.sbatch)
clips=$(sbatch --parsable --export=ALL,N=2000 scripts/slurm/make_clips.sbatch)       # fine-tuning data (CPU)
probe=$(sbatch --parsable scripts/slurm/train_probe.sbatch)
mpc=$(sbatch --parsable --dependency=afterok:$zs --export=ALL,ROOM=corridor,COLLISION=map scripts/slurm/cosmos_mpc.sbatch)
echo "queued: zero-shot $zs, zero-shot ws1 $zs1, clips $clips, probe $probe, cosmos MPC $mpc"
squeue -u "$USER"
