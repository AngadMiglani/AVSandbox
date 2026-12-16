#!/bin/bash
# Fine-tune Cosmos3-Edge (AV forward dynamics) on sandbox clips, one 96 GB GPU. Run cosmos_ft_setup first.
#   ITERS=10 sbatch scripts/slurm/cosmos_ft.sbatch      smoke test: memory + seconds/step in the log
#   ITERS=1000 sbatch scripts/slurm/cosmos_ft.sbatch    pilot (checkpoints every 250 steps; ~13 min)
#   ITERS=10000 SAVE=2500 sbatch scripts/slurm/cosmos_ft.sbatch   ~1 pass over 2,000 clips (~2 h at 0.61 s/step)
#   GPUS=4 ITERS=2500 SAVE=1250 sbatch --gres=gpu:rtx_pro_6000:4 scripts/slurm/cosmos_ft.sbatch
#       4 GPUs on one node, FSDP data-parallel: 4 clips per step, so 2,500 steps ~ the same data as 10,000 on 1 GPU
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
GPUS="${GPUS:-1}"   # must match --gres=gpu:<type>:<n>
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PATH="$HOME/.local/uv-0.11.29:$PATH"   # the framework runs `uv run ... hf download` (tokenizers etc.)
# NCCL's network plugin segfaults on the CS GPU nodes (BUGS.md #10); one GPU needs no network transport
export NCCL_NET_PLUGIN=none NCCL_IB_DISABLE=1
export DATASET_PATH="${DATASET_PATH:-$REPO/outputs/cosmos/ft_data}"   # dataset v2: DATASET_PATH=$REPO/outputs/cosmos/ft_data_v2
export BASE_CHECKPOINT_PATH="${BASE_CHECKPOINT_PATH:-$FW/examples/checkpoints/Cosmos3-Edge}"   # or an earlier run's iter_* folder
export WAN_VAE_PATH="$FW/examples/checkpoints/wan22_vae/Wan2.2_VAE.pth"
export IMAGINAIRE_OUTPUT_ROOT="$REPO/outputs/cosmos/ft_runs/iters_${ITERS}_gpus_$GPUS${RUN_TAG:+_$RUN_TAG}"   # RUN_TAG=data_v2 etc.
# Submitted twice for different GPU types? The first copy to start cancels the other (CANCEL_ON_START=<job id>).
[ -n "${CANCEL_ON_START:-}" ] && scancel "$CANCEL_ON_START" 2>/dev/null || true
# Or several copies on different GPU types listed in a file (one job id per line): the first to start cancels the rest.
if [ -n "${CANCEL_FILE:-}" ] && [ -f "$CANCEL_FILE" ]; then
  grep -vx "$SLURM_JOB_ID" "$CANCEL_FILE" | xargs -r scancel 2>/dev/null || true
fi
export CHUNK="${CHUNK:-20}" WINDOWS="${WINDOWS:-}" HISTORY="${HISTORY:-}"   # past frames: see cosmos_ft/av_clip_dataset.py
cp "$REPO/cosmos_ft/av_clip_dataset.py" "$FW/cosmos_framework/data/generator/action/datasets/av_clip_dataset.py"
cp "$REPO/cosmos_ft/action_fd_av_edge.py" "$FW/cosmos_framework/configs/base/experiment/action/posttrain_config/action_fd_av_edge.py"
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "$FW"
PYTHONPATH=. .venv/bin/python -m cosmos_framework.scripts.train \
  --sft-toml examples/toml/sft_config/action_fd_av_edge.toml --dryrun
PYTHONPATH=. .venv/bin/torchrun --nproc_per_node="$GPUS" --master_port=$(( 50112 + SLURM_JOB_ID % 500 )) \
  -m cosmos_framework.scripts.train --sft-toml examples/toml/sft_config/action_fd_av_edge.toml -- \
  model.config.parallelism.data_parallel_shard_degree="$GPUS" \
  trainer.max_iter="$ITERS" "scheduler.cycle_lengths=[$ITERS]" checkpoint.save_iter="${SAVE:-$(( ITERS < 250 ? ITERS : 250 ))}"   # 24 GB per checkpoint
