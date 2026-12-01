#!/bin/bash
# Which GPU did Slurm give me, and can PyTorch use it?
# Usage (Duke CS cluster): sbatch scripts/slurm/gpu_check.sbatch            (any free GPU)
#   a specific type:        sbatch --gres=gpu:rtx_pro_6000:1 scripts/slurm/gpu_check.sbatch
#   CS GPU types (sinfo 2026-12-01): rtx_pro_6000 (96 GB), a6000 (48 GB), rtx_5000, a5000, v100, p100, rtx_2080
# On the DCC use --partition=gpu-common instead.
#SBATCH --job-name=rc-gpu-check
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
hostname
nvidia-smi
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
