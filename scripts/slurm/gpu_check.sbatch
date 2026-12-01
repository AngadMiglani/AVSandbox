#!/bin/bash
# Which GPU did Slurm give me, and can PyTorch use it?
# Usage (Duke CS cluster): sbatch scripts/slurm/gpu_check.sbatch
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
