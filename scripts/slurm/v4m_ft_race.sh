#!/bin/bash
# EXPERIMENTS #17: the v4m fine-tune on whichever GPUs free up first (submit from the repo root on the login node):
# one RTX PRO 6000 (40k steps, like v3, ~7 h) or 4 A6000s (10k steps x 4 clips = the same data, like v2, ~5.3 h).
# The first copy to start cancels the other (CANCEL_FILE); the export and the v4m video evals follow either.
set -euo pipefail
OC=outputs/cosmos
EXP=cosmos3_action_fd/action_sft/action_fd_av_edge
F=$PWD/$OC/ft_v4m_copies.txt
common="DATASET_PATH=$PWD/$OC/ft_data_v2v3m,RUN_TAG=data_v2v3m,CANCEL_FILE=$F"
P=$(sbatch --parsable --export=ALL,ITERS=40000,SAVE=10000,$common --gres=gpu:rtx_pro_6000:1 --time=1-00:00:00 \
  --job-name=rc-cosmos-ft-v4m scripts/slurm/cosmos_ft.sbatch)
A=$(sbatch --parsable --export=ALL,ITERS=10000,SAVE=2500,GPUS=4,$common --gres=gpu:a6000:4 --time=1-00:00:00 \
  --job-name=rc-cosmos-ft-v4m scripts/slurm/cosmos_ft.sbatch)
printf "%s\n%s\n" "$P" "$A" > "$F"
echo "fine-tune copies: $P (RTX PRO 6000) $A (4x A6000)"
RUN='$(ls -d '$OC'/ft_runs/*_data_v2v3m | head -1)'
EX=$(sbatch --parsable --dependency="afterok:$P?afterok:$A" --gres=gpu:a5000:1 --cpus-per-task=8 --mem=96G -t 3:00:00 \
  -p compsci-gpu --job-name=rc-export-v4m --output=slurm-%x-%j.out \
  --wrap "RUN=$RUN bash scripts/slurm/cosmos_export.sbatch")
V4='$(ls -d '$OC'/ft_runs/*_data_v2v3m/'$EXP'/export_*/planner | tail -1)'
for t in "v4m $OC/clips_movers_heldout" "v4m_realistic $OC/clips_realistic_heldout"; do
  set -- $t
  sbatch --parsable --dependency=afterok:$EX --gres=gpu:a5000:1 --cpus-per-task=8 --mem=64G -t 2:00:00 -p compsci-gpu \
    --job-name=rc-mv-eval-$1 --output=slurm-%x-%j.out \
    --wrap "ARGS=\"--clip-dir $2 --clips 40 --save-pred --model $V4 --out $OC/eval_movers/$1\" bash scripts/slurm/cosmos_zero_shot.sbatch"
done
echo "export: $EX"
