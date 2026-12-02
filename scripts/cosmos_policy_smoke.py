"""EXPERIMENTS #10 step 1: does Cosmos policy mode (frame + language goal -> motion + video) do anything sensible
on our frames? Zero-shot, no driving loop yet.

For each input frame and each prompt, several seeds: decode the predicted AV action rows into the camera's path
(top-down, meters / world_scale, the RC car's scale) and save the predicted video.

    python scripts/cosmos_policy_smoke.py --model nvidia/Cosmos3-Nano      # cluster GPU (scripts/slurm/cosmos_policy_smoke.sbatch)
Inputs: a sandbox clip's first frame (corridor) and, if present, a NuRec render at the RC-car mount
(outputs/nurec/render_test/ours_on_the_recorded_path.png; NVIDIA dataset license: keep outputs out of git).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sandbox.data.clips import load_or_make_clips
from sandbox.dynamics.cosmos import AV_PROMPT, DiffusersBackend
from sandbox.dynamics.cosmos_actions import AV_TRANSLATION_SCALE, av_actions_to_poses

PROMPTS = {
    "straight": f"{AV_PROMPT} Continue straight ahead in the current lane.",
    "left": f"{AV_PROMPT} Turn left at the next opportunity and continue driving.",
    "right": f"{AV_PROMPT} Turn right at the next opportunity and continue driving.",
}


def path_xy(actions: np.ndarray) -> np.ndarray:
    """AV rows -> camera positions on the ground, in the first frame's frame: x forward, y left (meters as given)."""
    poses = av_actions_to_poses(actions)  # OpenCV camera axes: x right, z forward
    return np.stack([poses[:, 2, 3], -poses[:, 0, 3]], 1)


def plot_paths(paths: dict, size=360, title="") -> Image.Image:
    img = Image.new("RGB", (size, size + 20), "white")
    d = ImageDraw.Draw(img)
    d.text((4, 2), title, fill=(20, 20, 20))
    span = max(5.0, max((np.abs(p).max() for p in paths.values()), default=5.0)) * 1.1
    to_px = lambda x, y: (size / 2 - y / span * size / 2, 20 + size - x / span * size)  # noqa: E731 (up = forward)
    colors = {"straight": (90, 90, 90), "left": (30, 110, 220), "right": (220, 90, 30)}
    for key, p in paths.items():
        prompt = key.split("#")[0]
        d.line([to_px(*q) for q in p], fill=colors[prompt], width=2)
    d.text((4, size + 4), f"up = forward, {span:.0f} m to the top edge; blue left, orange right, grey straight",
           fill=(90, 90, 90))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="nvidia/Cosmos3-Nano")
    ap.add_argument("--chunk", type=int, default=40, help="action rows (10 fps): 40 = 4 s")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--nurec", default="outputs/nurec/render_test/ours_on_the_recorded_path.png")
    ap.add_argument("--out", default="outputs/cosmos/policy_smoke")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    inputs = {"sandbox_corridor": load_or_make_clips(Path("outputs/cosmos/clips"), 7)[6].frames[0]}
    if Path(args.nurec).exists():
        inputs["nurec_street"] = np.asarray(Image.open(args.nurec).convert("RGB"))
    backend = DiffusersBackend(args.model, steps=args.steps)
    results = []
    for name, frame in inputs.items():
        paths = {}
        for prompt, text in PROMPTS.items():
            for seed in range(args.seeds):
                actions, video = backend.policy(frame, text, chunk=args.chunk, seed=seed)
                p = path_xy(actions)
                paths[f"{prompt}#{seed}"] = p
                end = p[-1]
                results.append(dict(input=name, prompt=prompt, seed=seed, seconds=backend.last_seconds,
                                    end_forward_m=float(end[0]), end_left_m=float(end[1]),
                                    actions=actions.round(4).tolist()))
                frames = [Image.fromarray(f).resize((416, 240)) for f in video]
                frames[0].save(out / f"{name}_{prompt}_{seed}.gif", save_all=True, append_images=frames[1:],
                               duration=100, loop=0)
                print(f"{name:16s} {prompt:8s} seed {seed}: {backend.last_seconds:5.1f}s  ends {end[0]:6.2f} m forward, "
                      f"{end[1]:6.2f} m left (AV meters; /10 for the RC car)", flush=True)
        plot_paths(paths, title=f"{name}: predicted paths").save(out / f"{name}_paths.png")
    import torch

    summary = dict(model=args.model, chunk=args.chunk, translation_scale=AV_TRANSLATION_SCALE, results=results,
                   peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30)
    (out / "results.json").write_text(json.dumps(summary, indent=1))
    print(f"peak GPU {summary['peak_gpu_gib']:.1f} GiB; wrote {out}")


if __name__ == "__main__":
    main()
