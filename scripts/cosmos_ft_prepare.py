"""Turn driving clips (frames + 20 Hz states) into Cosmos fine-tuning samples (video + AV action rows).

  python scripts/cosmos_ft_prepare.py --clips outputs/cosmos/train_clips --out outputs/cosmos/ft_data
Each output clip_*.npz: video (61, 480, 832, 3) uint8, action (60, 9) float32 (docs/COSMOS.md format).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sandbox.data.clips import Clip
from sandbox.dynamics.cosmos_actions import states_to_av_actions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", default="outputs/cosmos/train_clips")
    ap.add_argument("--out", default="outputs/cosmos/ft_data")
    ap.add_argument("--world-scale", type=float, default=10.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.clips).glob("clip_*.npz"))
    for i, f in enumerate(files):
        target = out / f.name
        if target.exists():
            continue
        clip = Clip.load(f)
        action = states_to_av_actions(clip.states[0], clip.states[1:], world_scale=args.world_scale).astype(np.float32)
        assert action.shape == (len(clip.frames) - 1, 9), action.shape
        np.savez_compressed(target, video=clip.frames, action=action)  # ~0.5 MB each (73 MB raw)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(files)}", flush=True)
    print(f"{len(files)} clips -> {out}")


if __name__ == "__main__":
    main()
