# Copied into NVIDIA cosmos-framework at cosmos_framework/data/generator/action/datasets/av_clip_dataset.py
# by scripts/slurm/cosmos_ft_setup.sbatch. Runs in the *framework's* venv (numpy + torch only).
"""Sandbox driving clips as Cosmos3 AV forward-dynamics training samples.

Each file <root>/clip_*.npz (made by scripts/cosmos_ft_prepare.py) holds
  video  (61, 480, 832, 3) uint8 at 10 fps
  action (60, 9) float32   AV rows: framewise relative camera pose, translation x1.35 + rot6d
Samples are windows of `chunk_length` actions (+1 frames), the same layout NVIDIA's datasets emit
(see base_dataset._build_result).
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
    ActionIterableShuffleDataset,
    ActionSFTDataset,
)
from cosmos_framework.data.generator.action.utils.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.utils.transforms import ActionTransformPipeline

AV_PROMPT = "You are an autonomous vehicle planning system."


class AVClipDataset(Dataset):
    def __init__(self, root: str, chunk_length: int = 20, stride: int = 10):
        self.files = sorted(Path(root).glob("clip_*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no clip_*.npz under {root}")
        self.L = chunk_length
        n_actions = 60
        self.starts = list(range(0, n_actions - chunk_length + 1, stride))
        self.index = [(f, s) for f in range(len(self.files)) for s in self.starts]

    def __len__(self):
        return len(self.index)

    def get_shuffle_blocks(self):
        # one block per clip: its windows stream together (sequential reads), clips are shuffled
        n = len(self.starts)
        return [(i * n, n) for i in range(len(self.files))]

    def __getitem__(self, i):
        f, s = self.index[i]
        d = np.load(self.files[f])
        video = torch.from_numpy(np.ascontiguousarray(d["video"][s:s + self.L + 1])).permute(3, 0, 1, 2)  # C,T,H,W
        action = torch.from_numpy(d["action"][s:s + self.L].astype(np.float32))
        return {"ai_caption": AV_PROMPT, "video": video.contiguous(), "action": action,
                "conditioning_fps": torch.tensor(10, dtype=torch.long), "mode": "forward_dynamics",
                "domain_id": torch.tensor(get_domain_id("av"), dtype=torch.long), "viewpoint": "ego_view",
                "idle_frames": torch.tensor(0, dtype=torch.long)}


def get_action_av_clip_sft_dataset(*, root: str, chunk_length: int = 20, stride: int = 10,
                                   resolution: str | int = "480", max_action_dim: int = 64,
                                   tokenizer_config: dict | None = None, cfg_dropout_rate: float = 0.1,
                                   seed: int = 42):
    transform = ActionTransformPipeline(tokenizer_config=tokenizer_config, cfg_dropout_rate=cfg_dropout_rate,
                                        max_action_dim=max_action_dim, append_idle_frames=False,
                                        format_prompt_as_json=True)
    return ActionIterableShuffleDataset(ActionSFTDataset(AVClipDataset(root, chunk_length, stride), transform,
                                                         resolution), seed=seed)
