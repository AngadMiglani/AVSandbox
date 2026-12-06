"""Checks on the cluster job scripts (BUGS.md #9-#12): things that only fail hours in, on the cluster."""

from pathlib import Path

SLURM = Path(__file__).resolve().parents[1] / "scripts" / "slurm"


def test_finetune_jobs_put_the_pinned_uv_on_path():
    # cosmos-framework downloads checkpoints with a `uv run ... hf download` subprocess
    for name in ["cosmos_ft_setup.sbatch", "cosmos_ft.sbatch"]:
        text = (SLURM / name).read_text().replace('$UVDIR', '$HOME/.local/uv-0.11.29')
        path_lines = [line for line in text.splitlines() if line.startswith('export PATH="')]
        assert any("$HOME/.local/uv-0.11.29" in line for line in path_lines), name
    assert 'UVDIR="$HOME/.local/uv-0.11.29"' in (SLURM / "cosmos_ft_setup.sbatch").read_text()


def test_finetune_job_disables_the_nccl_net_plugin():
    # the plugin segfaults in ncclNetPluginInit on the CS cluster GPU nodes, before training starts
    text = (SLURM / "cosmos_ft.sbatch").read_text()
    assert "NCCL_NET_PLUGIN=none" in text and "NCCL_IB_DISABLE=1" in text


def test_finetune_job_stretches_the_lr_schedule_to_the_run_length():
    # the experiment's LR cycle is 1000 steps; past it the scheduler indexes cycle None and crashes
    text = (SLURM / "cosmos_ft.sbatch").read_text()
    assert '"scheduler.cycle_lengths=[$ITERS]"' in text and 'trainer.max_iter="$ITERS"' in text


def test_apptainer_build_does_not_use_the_tmpfs_tmp():
    # /tmp on the cluster nodes is a RAM disk; building the 14 GB NRE image there OOM-killed the job
    text = (SLURM / "nre_pull.sbatch").read_text()
    line = next(x for x in text.splitlines() if x.startswith("export APPTAINER_TMPDIR="))
    assert "/tmp" not in line.split("=", 1)[1].replace("-tmp", "")


def test_export_loads_the_pickled_training_config():
    # BUGS #14: SFT-TOML runs' config.yaml lacks the root _type the exporter needs; config.pkl has the full config
    s = (SLURM / "cosmos_export.sbatch").read_text()
    assert "export_with_pkl.py" in s and "config.pkl" in s
    assert "pickle.load" in (SLURM.parents[1] / "cosmos_ft/export_with_pkl.py").read_text()


def test_conversion_uses_the_newer_diffusers_overlay():
    # BUGS #15: the framework venv's diffusers 0.39 can't build Cosmos3-Edge; the conversion step overlays newer libs
    s = (SLURM / "cosmos_export.sbatch").read_text()
    conv = [line for line in s.splitlines() if "convert_model_to_diffusers" in line and "python" in line]
    assert conv and all('PYTHONPATH="$OVERLAY:."' in line for line in conv)
    assert "diffusers_overlay.py" in s
