#!/bin/bash
# EXPERIMENTS #17 overnight chain (submit from the repo root on the login node; every step is a Slurm job that waits
# for the one before it, so nothing needs the laptop):
#   1. dataset v4m: 4,000 v2-mix clips with 2 balls rolling across each route (CPU) + 40 held-out ones (seeds 97000+),
#      prepped; ft_data_v2v3m = ft_data_v2v3 (v2 + realistic v3 x2) + the v4m clips
#   2. fine-tune Cosmos3-Edge on it, 40k steps on one RTX PRO 6000 (~7 h, as v3), export to diffusers
#   3. video evals on the held-out ball clips: zero-shot / v2 / v3 now, v4m after the export; v4m also on the realistic
#      held-out rooms (did adding motion cost realism?)
#   4. merge + compare the moving-obstacle benchmark when all its arrays are done (BENCH_JOBS)
#   BENCH_JOBS=14127164:14127165:... bash scripts/slurm/v4_movers_chain.sh
set -euo pipefail
OC=outputs/cosmos
EXP=cosmos3_action_fd/action_sft/action_fd_av_edge
V2=$OC/ft_runs/iters_10000_gpus_4_data_v2/$EXP/export_iter_000010000/planner
V3=$OC/ft_runs/iters_40000_gpus_1_data_v2v3/$EXP/export_iter_000040000/planner
V4=$OC/ft_runs/iters_40000_gpus_1_data_v2v3m/$EXP/export_iter_000040000/planner

C=$(sbatch --parsable --job-name=rc-clips-v4m -p compsci -c 16 --mem=32G -t 8:00:00 --output=slurm-%x-%j.out --wrap "
set -euo pipefail
.venv/bin/python -u scripts/make_clips.py --v2 --movers 2 --n ${N:-4000} --base-seed 50000 --workers 16 --out $OC/train_clips_v4m
.venv/bin/python -u scripts/make_clips.py --v2 --movers 2 --n 40 --base-seed 97000 --workers 16 --out $OC/clips_movers_heldout
.venv/bin/python -u scripts/cosmos_ft_prepare.py --clips $OC/train_clips_v4m --out $OC/ft_data_v4m
mkdir -p $OC/ft_data_v2v3m
cp -P $OC/ft_data_v2v3/clip_* $OC/ft_data_v2v3m/
for f in $OC/ft_data_v4m/clip_*.npz; do ln -sf \"\$(readlink -f \$f)\" $OC/ft_data_v2v3m/clip_v4m_\$(basename \$f | sed s/^clip_//); done
ls $OC/ft_data_v2v3m | sed 's/_[0-9]*.npz//' | sort | uniq -c")
echo "clips: $C"

FT=$(ITERS=40000 SAVE=10000 DATASET_PATH=$PWD/$OC/ft_data_v2v3m RUN_TAG=data_v2v3m sbatch --parsable \
  --dependency=afterok:$C --gres=gpu:rtx_pro_6000:1 --time=1-00:00:00 --job-name=rc-cosmos-ft-v4m scripts/slurm/cosmos_ft.sbatch)
EX=$(RUN=$OC/ft_runs/iters_40000_gpus_1_data_v2v3m sbatch --parsable --dependency=afterok:$FT --job-name=rc-export-v4m \
  scripts/slurm/cosmos_export.sbatch)
echo "fine-tune: $FT  export: $EX"

ev() {  # <tag> <model> <clip dir> <dependency>
  ARGS="--clip-dir $3 --clips 40 --model $2 --out $OC/eval_movers/$1" sbatch --parsable --gres=gpu:a5000:1 \
    --dependency=afterok:$4 --job-name=rc-mv-eval-$1 scripts/slurm/cosmos_zero_shot.sbatch
}
echo "evals: $(ev zero_shot nvidia/Cosmos3-Edge $OC/clips_movers_heldout $C) $(ev v2 $V2 $OC/clips_movers_heldout $C)" \
  "$(ev v3 $V3 $OC/clips_movers_heldout $C) $(ev v4m $V4 $OC/clips_movers_heldout $EX)" \
  "$(ev v4m_realistic $V4 $OC/clips_realistic_heldout $EX)"

if [ -n "${BENCH_JOBS:-}" ]; then
  M=$(sbatch --parsable --dependency=afterany:$BENCH_JOBS --job-name=rc-mv-merge -p compsci -c 1 --mem=4G -t 0:30:00 \
    --output=slurm-%x-%j.out --wrap "
.venv/bin/python scripts/merge_runs.py outputs/movers_bench
for g in movers static; do .venv/bin/python scripts/compare_runs.py outputs/movers_bench/\$g/* --baseline reactive \
  --out outputs/movers_bench/\$g/compare.md; done")
  echo "benchmark merge: $M"
fi
