"""Build a loadable diffusers folder: the official Cosmos3-Edge release + our fine-tuned transformer weights (BUGS #16).

NVIDIA's converter writes a transformer config without `backbone_type: cosmos3_edge_nemotron_dense`,
`temporal_compression_factor` and the M-RoPE `rope_scaling`, so diffusers builds a different backbone around the
Edge weights and generation dies on the first step (CUDA "index out of bounds" in `hidden_states[text_indexes] = ...`).
The weights themselves match the release exactly (549 tensors, same names / shapes / dtypes; the fine-tune changed the
generation pathway only), so: every file comes from the official snapshot (symlinked) except the transformer's weight
shards and their index, which come from the converted fine-tune. Nothing is copied.

    python cosmos_ft/assemble_diffusers.py <official Edge snapshot> <converted diffusers dir> <out dir>
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path


def tensor_specs(transformer_dir: Path) -> dict[str, tuple]:
    """{name: (shape, dtype)} from the safetensors headers (no weights are read)."""
    out = {}
    for f in sorted(transformer_dir.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        out.update({k: (tuple(v["shape"]), v["dtype"]) for k, v in header.items() if k != "__metadata__"})
    return out


def assemble(official: Path, converted: Path, out: Path) -> Path:
    official, converted, out = Path(official), Path(converted), Path(out)
    a, b = tensor_specs(official / "transformer"), tensor_specs(converted / "transformer")
    if a != b:
        bad = sorted(set(a) ^ set(b))[:5] or [k for k in a if a[k] != b.get(k)][:5]
        raise ValueError(f"fine-tuned transformer doesn't match the release layout: {bad}")
    out.mkdir(parents=True, exist_ok=True)
    for entry in official.iterdir():
        if entry.name != "transformer":
            _link(entry.resolve(), out / entry.name)
    t = out / "transformer"
    t.mkdir(exist_ok=True)
    _link((official / "transformer" / "config.json").resolve(), t / "config.json")
    for f in converted.joinpath("transformer").iterdir():
        if f.suffix == ".safetensors" or f.name.endswith(".safetensors.index.json"):
            _link(f.resolve(), t / f.name)
    return out


def _link(src: Path, dst: Path):
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)


if __name__ == "__main__":
    print(assemble(*sys.argv[1:4]))
