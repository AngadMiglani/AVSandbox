"""BUGS #16: the fine-tuned Cosmos folder = the official release + our transformer weights only."""

import importlib.util
import json
import struct
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "assemble", Path(__file__).resolve().parents[1] / "cosmos_ft" / "assemble_diffusers.py")
asm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(asm)


def fake_shard(path: Path, tensors: dict):
    header = {k: {"dtype": "BF16", "shape": list(s), "data_offsets": [0, 0]} for k, s in tensors.items()}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def make_repo(root: Path, config: dict, tensors: dict, extra=()):
    (root / "transformer").mkdir(parents=True)
    (root / "transformer" / "config.json").write_text(json.dumps(config))
    fake_shard(root / "transformer" / "diffusion_pytorch_model.safetensors", tensors)
    for name in extra:
        (root / name).mkdir()
    return root


def test_takes_the_official_config_and_the_fine_tuned_weights(tmp_path):
    official = make_repo(tmp_path / "official", {"backbone_type": "cosmos3_edge_nemotron_dense"},
                         {"a": (2, 3)}, extra=["vae", "text_tokenizer", "scheduler"])
    tuned = make_repo(tmp_path / "tuned", {"rope_type": "default"}, {"a": (2, 3)})
    out = asm.assemble(official, tuned, tmp_path / "out")
    cfg = json.loads((out / "transformer" / "config.json").read_text())
    assert cfg["backbone_type"] == "cosmos3_edge_nemotron_dense"
    w = (out / "transformer" / "diffusion_pytorch_model.safetensors").resolve()
    assert w == (tuned / "transformer" / "diffusion_pytorch_model.safetensors").resolve()
    assert all((out / d).resolve() == (official / d).resolve() for d in ["vae", "text_tokenizer", "scheduler"])


def test_refuses_weights_with_a_different_layout(tmp_path):
    official = make_repo(tmp_path / "official", {}, {"a": (2, 3)})
    tuned = make_repo(tmp_path / "tuned", {}, {"a": (2, 4)})
    with pytest.raises(ValueError):
        asm.assemble(official, tuned, tmp_path / "out")
