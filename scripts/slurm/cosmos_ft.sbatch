#!/bin/bash
# Fine-tune Cosmos3-Edge (AV forward dynamics) on sandbox clips, one 96 GB GPU. Run cosmos_ft_setup first.
#   ITERS=10 sbatch scripts/slurm/cosmos_ft.sbatch      smoke test: memory + seconds/step in the log
#   ITERS=1000 sbatch scripts/slurm/cosmos_ft.sbatch    pilot (checkpoints every 250 steps; ~13 min)
#   ITERS=10000 SAVE=2500 sbatch scripts/slurm/cosmos_ft.sbatch   ~1 pass over 2,000 clips (~2 h at 0.61 s/step)
#SBATCH --job-name=rc-cosmos-ft
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR}"
FW="${COSMOS_FW:-$HOME/cosmos-framework}"
ITERS="${ITERS:-10}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PATH="$HOME/.local/uv-0.11.29:$PATH"   # the framework runs `uv run ... hf download` (tokenizers etc.)
# NCCL's network plugin segfaults on the CS GPU nodes (BUGS.md #10); one GPU needs no network transport
export NCCL_NET_PLUGIN=none NCCL_IB_DISABLE=1
export DATASET_PATH="$REPO/outputs/cosmos/ft_data"
export BASE_CHECKPOINT_PATH="$FW/examples/checkpoints/Cosmos3-Edge"
export WAN_VAE_PATH="$FW/examples/checkpoints/wan22_vae/Wan2.2_VAE.pth"
export IMAGINAIRE_OUTPUT_ROOT="$REPO/outputs/cosmos/ft_runs/iters_$ITERS"
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "$FW"
PYTHONPATH=. .venv/bin/python -m cosmos_framework.scripts.train \
  --sft-toml examples/toml/sft_config/action_fd_av_edge.toml --dryrun
PYTHONPATH=. .venv/bin/torchrun --nproc_per_node=1 --master_port=50112 -m cosmos_framework.scripts.train \
  --sft-toml examples/toml/sft_config/action_fd_av_edge.toml -- \
  trainer.max_iter="$ITERS" "scheduler.cycle_lengths=[$ITERS]" checkpoint.save_iter="${SAVE:-$(( ITERS < 250 ? ITERS : 250 ))}"   # 24 GB per checkpoint
