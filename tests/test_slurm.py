"""Checks on the cluster job scripts (BUGS.md #9): things that only fail hours in, on the cluster."""

from pathlib import Path

SLURM = Path(__file__).resolve().parents[1] / "scripts" / "slurm"


def test_finetune_jobs_put_the_pinned_uv_on_path():
    # cosmos-framework downloads checkpoints with a `uv run ... hf download` subprocess
    for name in ["cosmos_ft_setup.sbatch", "cosmos_ft.sbatch"]:
        text = (SLURM / name).read_text()
        assert 'export PATH="' in text and "uv-0.11.29" in text.split('export PATH="', 1)[1].split("\n")[0], name
