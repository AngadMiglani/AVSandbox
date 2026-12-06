#!/bin/bash
# Fine-tuned Cosmos checkpoint (DCP shards) -> Hugging Face safetensors -> diffusers, so the planner can load it
# (NVIDIA's recipe: cosmos-framework .agents/skills/cookbooks/cosmos3/generator/action/finetune/README.md).
#   RUN=outputs/cosmos/ft_runs/iters_7500_gpus_4 sbatch scripts/slurm/cosmos_export.sbatch          # latest checkpoint
#   RUN=... ITER=iter_000005000 sbatch scripts/slurm/cosmos_export.sbatch                           # a specific one
#   RUN=... ITER=... CONVERT_ONLY=1 sbatch ...       already exported: just the diffusers conversion
# Writes $RUN/.../export_<iter>/{model,diffusers,planner}; use planner/ as camera_only.py --cosmos-model.
#SBATCH --job-name=rc-cosmos-export
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR}"
FW="${COSMOS_FW:-$HOME/cosmos-framework}"
export HF_HOME="${HF_HOME:-/usr/xtmp/$USER/hf}"
export PATH="$HOME/.local/uv-0.11.29:$PATH"
CFG=$(find -L "$REPO/${RUN:?set RUN=outputs/cosmos/ft_runs/<run>}" -name config.yaml -path '*action_fd_av_edge*' | head -1)
RUN_DIR=$(dirname "$CFG")   # .../cosmos3_action_fd/action_sft/action_fd_av_edge
CK="$RUN_DIR/checkpoints"
ITER="${ITER:-$(cat "$CK/latest_checkpoint.txt" 2>/dev/null || ls "$CK" | grep '^iter_' | sort | tail -1)}"
OUT="$RUN_DIR/export_$ITER"
echo "run $RUN_DIR  checkpoint $ITER  -> $OUT"
mkdir -p "$OUT"
cd "$FW"
# config.yaml from SFT-TOML runs lacks the root _type the exporter needs (BUGS #14): load config.pkl instead
if [ -z "${CONVERT_ONLY:-}" ]; then
  time PYTHONPATH=. .venv/bin/python "$REPO/cosmos_ft/export_with_pkl.py" "$RUN_DIR/config.pkl" -- \
    --checkpoint-path "$CK/$ITER" --config-file "$RUN_DIR/config.yaml" -o "$OUT/model"
fi
# the framework's diffusers 0.39 can't build Cosmos3-Edge (BUGS #15): overlay the newer libraries for this step only
OVERLAY="/usr/xtmp/$USER/diffusers_overlay"
python3 "$REPO/cosmos_ft/diffusers_overlay.py" "$OVERLAY" | grep -q "IMPORT OK"
# The converter downloads the Wan2.2 VAE and a pinned Cosmos3-Edge revision; from compute nodes that failed ("couldn't
# connect to huggingface.co"), so they are cached once from the login node and the conversion runs offline:
#   HF_HOME=/usr/xtmp/$USER/hf .venv/bin/hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
#     --revision b8fff7315c768468a5333511427288870b2e9635 --include "vae/*"
#   HF_HOME=/usr/xtmp/$USER/hf .venv/bin/hf download nvidia/Cosmos3-Edge --revision be935d6931e4e176d7353abad41ca529d7b33b12
time HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= PYTHONPATH="$OVERLAY:." .venv/bin/python -m cosmos_framework.scripts.convert_model_to_diffusers \
  --checkpoint-path "$OUT/model" -o "$OUT/diffusers"
# The converter's transformer config builds the wrong backbone (BUGS #16): the planner loads the official Edge release
# with our fine-tuned transformer weights swapped in (symlinks; the release revision the zero-shot runs used)
EDGE="$HF_HOME/hub/models--nvidia--Cosmos3-Edge/snapshots/${EDGE_REV:-6afc1256321c3a8e623d89be3bc5117a1e90f96b}"
"$REPO/.venv/bin/python" "$REPO/cosmos_ft/assemble_diffusers.py" "$EDGE" "$OUT/diffusers" "$OUT/planner"
du -sh "$OUT"/*
echo "EXPORT OK: $OUT/planner   (camera_only.py --cosmos-model $OUT/planner)"
