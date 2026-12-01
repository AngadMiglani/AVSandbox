"""Checks on the cluster job scripts (BUGS.md #9, #10): things that only fail hours in, on the cluster."""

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
