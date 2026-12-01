#!/bin/bash
# One-time setup for fine-tuning Cosmos3-Edge with NVIDIA's cosmos-framework (CPU node, needs internet).
# Installs the framework next to this repo, adds our AV dataset + experiment (cosmos_ft/), converts the
# Edge checkpoint to DCP, downloads the Wan2.2 VAE, and turns our clips into training samples.
# Usage (repo root): sbatch scripts/slurm/cosmos_ft_setup.sbatch      then check slurm-rc-ft-setup-*.out
#SBATCH --job-name=rc-ft-setup
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR}"
FW="${COSMOS_FW:-$HOME/cosmos-framework}"
COMMIT=5e7344e2eb583d965bcb8d58acdf3489c12c4819   # the version cosmos_ft/ was written against
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
echo "glibc: $(ldd --version | head -1)   (framework needs >= 2.35)"
df -h "$HOME" | tail -1

# 1. framework checkout + its pinned uv (0.11.29, kept separate from ~/.local/bin/uv)
[ -d "$FW/.git" ] || git clone https://github.com/NVIDIA/cosmos-framework.git "$FW"
git -C "$FW" fetch -q origin && git -C "$FW" checkout -q "$COMMIT"
UVDIR="$HOME/.local/uv-0.11.29"
export PATH="$UVDIR:$PATH"   # the framework itself runs `uv run ... hf download` for checkpoints
[ -x "$UVDIR/uv" ] || curl -LsSf https://astral.sh/uv/0.11.29/install.sh | env UV_INSTALL_DIR="$UVDIR" UV_NO_MODIFY_PATH=1 sh
cd "$FW"
GIT_LFS_SKIP_SMUDGE=1 "$UVDIR/uv" sync --all-extras --group=cu130-train

# 2. our dataset + experiment, registered next to NVIDIA's DROID FD experiment
cp "$REPO/cosmos_ft/av_clip_dataset.py" cosmos_framework/data/generator/action/datasets/av_clip_dataset.py
cp "$REPO/cosmos_ft/action_fd_av_edge.py" cosmos_framework/configs/base/experiment/action/posttrain_config/action_fd_av_edge.py
cp "$REPO/cosmos_ft/action_fd_av_edge.toml" examples/toml/sft_config/action_fd_av_edge.toml
grep -q action_fd_av_edge cosmos_framework/configs/base/config.py || sed -i \
  '/posttrain_config.action_fd_droid_posttrain  # noqa: F401/a\    import cosmos_framework.configs.base.experiment.action.posttrain_config.action_fd_av_edge  # noqa: F401' \
  cosmos_framework/configs/base/config.py
grep -n action_fd_av_edge cosmos_framework/configs/base/config.py

# 3. Edge -> DCP checkpoint, Wan2.2 VAE
[ -d examples/checkpoints/Cosmos3-Edge/model ] || .venv/bin/python -m cosmos_framework.scripts.convert_model_to_dcp \
  -o examples/checkpoints/Cosmos3-Edge --checkpoint-path Cosmos3-Edge
[ -f examples/checkpoints/wan22_vae/Wan2.2_VAE.pth ] || .venv/bin/hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
  --local-dir examples/checkpoints/wan22_vae
du -sh examples/checkpoints/*

# 4. our clips -> training samples (needs the clips job to have finished)
cd "$REPO"
.venv/bin/python scripts/cosmos_ft_prepare.py --clips outputs/cosmos/train_clips --out outputs/cosmos/ft_data
echo "setup done: framework at $FW"
