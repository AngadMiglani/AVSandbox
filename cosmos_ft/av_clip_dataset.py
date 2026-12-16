# Copied into NVIDIA cosmos-framework at cosmos_framework/data/generator/action/datasets/av_clip_dataset.py
# by scripts/slurm/cosmos_ft_setup.sbatch. Runs in the *framework's* venv (numpy + torch only).
"""Sandbox driving clips as Cosmos3 AV forward-dynamics training samples.

Each file <root>/clip_*.npz (made by scripts/cosmos_ft_prepare.py) holds
  video  (61, 480, 832, 3) uint8 at 10 fps
  action (60, 9) float32   AV rows: framewise relative camera pose, translation x1.35 + rot6d
Samples are windows of `chunk_length` actions (+1 frames), the same layout NVIDIA's datasets emit
(see base_dataset._build_result).

Options for moving things (EXPERIMENTS #20, #22), all off by default:
  files may hold `jpg` + `size` (JPEG frames back to back) instead of `video`, and their own `fps`
  WINDOWS   a JSON file {clip file name: [first frames]} of the windows worth training on (scripts/mover_windows.py)
  HISTORY   how often to show 1, 2, 3, ... clean video latents (1, 5, 9 ... frames), e.g. "0.15,0.25,0.6". NVIDIA's recipe
            always shows one frame, and one still frame cannot say how fast anything moves (BUGS #22).
"""

import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
    ActionIterableShuffleDataset,
    ActionSFTDataset,
)
from cosmos_framework.data.generator.action.utils.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.utils.transforms import ActionTransformPipeline

AV_PROMPT = "You are an autonomous vehicle planning system."


class AVClipDataset(Dataset):
    def __init__(self, root: str, chunk_length: int = 20, stride: int = 10, windows: str = ""):
        self.files = sorted(Path(root).glob("clip_*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no clip_*.npz under {root}")
        self.L = chunk_length
        with np.load(self.files[0]) as d:
            n_actions = len(d["action"])
        starts = list(range(0, n_actions - chunk_length + 1, stride))
        chosen = json.loads(Path(windows).read_text()) if windows else {}
        self.index, self.blocks = [], []
        for f, path in enumerate(self.files):
            s = chosen.get(path.name, []) if windows else starts
            if s:
                self.blocks.append((len(self.index), len(s)))
                self.index += [(f, k) for k in s]

    def __len__(self):
        return len(self.index)

    def get_shuffle_blocks(self):
        # one block per clip: its windows stream together (sequential reads), clips are shuffled
        return list(self.blocks)

    def __getitem__(self, i):
        f, s = self.index[i]
        d = np.load(self.files[f])
        if "jpg" in d:
            ends = np.cumsum(d["size"])
            jpg = d["jpg"]
            frames = np.stack([np.asarray(Image.open(io.BytesIO(jpg[ends[k] - d["size"][k]:ends[k]].tobytes())))
                               for k in range(s, s + self.L + 1)])
        else:
            frames = d["video"][s:s + self.L + 1]
        fps = int(d["fps"]) if "fps" in d else 10
        video = torch.from_numpy(np.ascontiguousarray(frames)).permute(3, 0, 1, 2)  # C,T,H,W
        action = torch.from_numpy(d["action"][s:s + self.L].astype(np.float32))
        return {"ai_caption": AV_PROMPT, "video": video.contiguous(), "action": action,
                "conditioning_fps": torch.tensor(fps, dtype=torch.long), "mode": "forward_dynamics",
                "domain_id": torch.tensor(get_domain_id("av"), dtype=torch.long), "viewpoint": "ego_view",
                "idle_frames": torch.tensor(0, dtype=torch.long)}


class HistorySFTDataset(ActionSFTDataset):
    """Shows the model a random number of past frames, not only the first one."""

    def __init__(self, dataset, transform, resolution, weights: list[float]):
        super().__init__(dataset, transform, resolution)
        self.weights = torch.tensor(weights)

    def __getitem__(self, i):
        out = super().__getitem__(i)
        n = int(torch.multinomial(self.weights, 1)) + 1
        out["sequence_plan"].condition_frame_indexes_vision = list(range(n))
        return out


def get_action_av_clip_sft_dataset(*, root: str, chunk_length: int = 20, stride: int = 10, windows: str = "",
                                   history: str = "",
                                   resolution: str | int = "480", max_action_dim: int = 64,
                                   tokenizer_config: dict | None = None, cfg_dropout_rate: float = 0.1,
                                   seed: int = 42):
    transform = ActionTransformPipeline(tokenizer_config=tokenizer_config, cfg_dropout_rate=cfg_dropout_rate,
                                        max_action_dim=max_action_dim, append_idle_frames=False,
                                        format_prompt_as_json=True)
    data = AVClipDataset(root, chunk_length, stride, windows)
    if history:
        sft = HistorySFTDataset(data, transform, resolution, [float(w) for w in history.split(",")])
    else:
        sft = ActionSFTDataset(data, transform, resolution)
    return ActionIterableShuffleDataset(sft, seed=seed)
