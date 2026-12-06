#!/bin/bash
# Dataset v2 (EXPERIMENTS #12): N mixed-source clips (crashes, near-misses, recovery, looking around, ...) on a CPU
# node, then the unchanged prep into Cosmos fine-tuning samples. ~2.4 CPU-s per clip, ~0.43 MB per clip per stage.
#   N=4000 sbatch scripts/slurm/make_clips_v2.sbatch                  ~10 min on 16 CPUs, ~1.7 GB + ~1.7 GB
#   N=4000 MIX="crash=0.3,expert=0.7" sbatch scripts/slurm/make_clips_v2.sbatch
# Output: outputs/cosmos/train_clips_v2/ (+ summary.json) and outputs/cosmos/ft_data_v2/ (train on it by pointing
# the fine-tune's DATASET_PATH there).
#SBATCH --job-name=rc-clips-v2
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
.venv/bin/python scripts/make_clips.py --v2 --n "${N:-4000}" --workers 16 --out outputs/cosmos/train_clips_v2 \
  ${MIX:+--mix "$MIX"}
.venv/bin/python scripts/cosmos_ft_prepare.py --clips outputs/cosmos/train_clips_v2 --out outputs/cosmos/ft_data_v2
