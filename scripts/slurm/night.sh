#!/bin/bash
# Queue all of tonight's Phase 5 cluster work (run on the login node from the repo root).
#   bash scripts/slurm/night.sh
set -euo pipefail
git pull --ff-only
# Big data files go to the shared scratch disk (/usr/xtmp, ~186 TB free): home has a 100 GB quota and one
# fine-tune checkpoint with optimizer state is ~50 GB. Every job inherits HF_HOME (sbatch --export=ALL).
# Python envs + the uv cache stay in home: uv's build cleanup fails on xtmp ("Device or resource busy").
SCRATCH="/usr/xtmp/$USER"
mkdir -p "$SCRATCH/hf" "$SCRATCH/outputs_cosmos" outputs
export HF_HOME="$SCRATCH/hf"
[ -e outputs/cosmos ] || ln -s "$SCRATCH/outputs_cosmos" outputs/cosmos   # clips, ft data, ft checkpoints
UV_CACHE_DIR="/tmp/$USER-uv" UV_LINK_MODE=copy ~/.local/bin/uv pip install -q -e ".[dev,learn,rl,cosmos,nurec]"  # local cache: NFS breaks uv builds
mkdir -p logs
zs=$(sbatch --parsable scripts/slurm/cosmos_zero_shot.sbatch)                       # downloads the model first
zs1=$(sbatch --parsable --dependency=afterany:$zs \
      --export=ALL,CLIPS=8,ARGS="--world-scale 1 --out outputs/cosmos/zero_shot_ws1" scripts/slurm/cosmos_zero_shot.sbatch)
clips=$(sbatch --parsable --export=ALL,N=2000 scripts/slurm/make_clips.sbatch)       # fine-tuning data (CPU)
probe=$(sbatch --parsable scripts/slurm/train_probe.sbatch)
mpc=$(sbatch --parsable --dependency=afterok:$zs --export=ALL,ROOM=corridor,COLLISION=map scripts/slurm/cosmos_mpc.sbatch)
# fine-tuning chain: framework setup after the clips, a 10-step smoke test, then the 1000-step pilot
setup=$(sbatch --parsable --dependency=afterok:$clips scripts/slurm/cosmos_ft_setup.sbatch)
smoke=$(sbatch --parsable --dependency=afterok:$setup --export=ALL,ITERS=10 scripts/slurm/cosmos_ft.sbatch)
pilot=$(sbatch --parsable --dependency=afterok:$smoke --export=ALL,ITERS=1000 scripts/slurm/cosmos_ft.sbatch)
echo "queued: zero-shot $zs, zero-shot ws1 $zs1, clips $clips, probe $probe, cosmos MPC $mpc"
echo "        fine-tune: setup $setup -> smoke $smoke -> pilot $pilot"
squeue -u "$USER"
