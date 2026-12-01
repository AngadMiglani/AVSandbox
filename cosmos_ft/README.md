# Fine-tuning Cosmos3-Edge on sandbox clips

Files here are copied into NVIDIA's [cosmos-framework](https://github.com/NVIDIA/cosmos-framework)
(commit `5e7344e`) by `scripts/slurm/cosmos_ft_setup.sbatch`:

| file | goes to | what |
|---|---|---|
| `av_clip_dataset.py` | `cosmos_framework/data/generator/action/datasets/` | our clips as AV forward-dynamics samples (21-frame windows, 20 actions) |
| `action_fd_av_edge.py` | `.../experiment/action/posttrain_config/` (+ registered in `configs/base/config.py`) | Edge + our dataset, adapted from NVIDIA's `action_fd_droid_posttrain` |
| `action_fd_av_edge.toml` | `examples/toml/sft_config/` | one-GPU settings: FSDP degree 1, EMA off, compile off, full activation checkpointing |

Order on the cluster:
1. `N=2000 sbatch scripts/slurm/make_clips.sbatch` (CPU) -> `outputs/cosmos/train_clips/`
2. `sbatch --dependency=afterok:<clips job> scripts/slurm/cosmos_ft_setup.sbatch` (CPU): framework install,
   Edge -> DCP checkpoint, Wan2.2 VAE, clips -> `outputs/cosmos/ft_data/`
3. `ITERS=10 sbatch scripts/slurm/cosmos_ft.sbatch`: smoke test (memory, seconds/step)
4. `ITERS=1000 sbatch scripts/slurm/cosmos_ft.sbatch`: pilot

Choices and why (details in the helper-agent notes summarized in docs/COSMOS.md):
- **Full fine-tune of the generation pathway** (DROID recipe's `keys_to_select`), not LoRA: LoRA is untested for
  Edge/action models in the framework and its export to diffusers doesn't merge adapters.
- **No action normalization**: NVIDIA's AV inference feeds raw rows, so training does too.
- **20-action chunks**: matches the planner's 2 s horizon (the AV preset uses 60; inference with 20 is our case).

Known risks: untested on RTX PRO 6000 (sm_120) for training; the framework wants FFmpeg system libs
(no root; PyAV's bundled libs are the documented workaround); compute nodes need internet for the
Edge tokenizer download (pre-fetched by the setup job's checkpoint conversion).
