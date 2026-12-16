"""Cosmos zero-shot test. Can Cosmos3 predict the sandbox camera from a first frame + the motion?

For each clip: give the model frame 0 and the AV actions of the car's *actual* motion (so only the video
model is being tested), then compare its 60 predicted frames with the real ones.

Metrics per predicted frame, vs the real frame:
  PSNR (dB, higher = closer) at full 832x480 and at 104x60 (coarse layout: walls, objects, floor)
  baseline "frozen": just repeating frame 0. A model that's useful must beat it as the car moves.

Examples:
  python scripts/cosmos_zero_shot.py --backend sim --clips 2            # laptop: checks the plumbing
  python scripts/cosmos_zero_shot.py --backend diffusers --clips 8      # cluster GPU (scripts/slurm/cosmos_zero_shot.sbatch)
  python scripts/cosmos_zero_shot.py --backend diffusers --world-scale 1 --out outputs/cosmos/zero_shot_ws1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sandbox.data.clips import clip_task, held_out_random_seeds, load_or_make_clips
from sandbox.dynamics.cosmos import DiffusersBackend, SimRenderBackend
from sandbox.dynamics.cosmos_actions import AV_FPS, pad_chunk, states_to_av_actions


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def small(frame: np.ndarray, size=(104, 60)) -> np.ndarray:
    return np.asarray(Image.fromarray(frame).resize(size, Image.BILINEAR))


def side_by_side_gif(real: np.ndarray, pred: np.ndarray, path: Path, caption: str, width: int = 416):
    h = int(round(real.shape[1] * width / real.shape[2]))
    frames = []
    for k in range(len(pred)):
        canvas = Image.new("RGB", (2 * width, h + 16), (255, 255, 255))
        canvas.paste(Image.fromarray(real[k]).resize((width, h)), (0, 16))
        canvas.paste(Image.fromarray(pred[k]).resize((width, h)), (width, 16))
        ImageDraw.Draw(canvas).text((4, 2), f"real | predicted   {caption}   t={k / AV_FPS:.1f}s", fill=(20, 20, 20))
        frames.append(canvas)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "diffusers"], default="diffusers")
    ap.add_argument("--model", default="nvidia/Cosmos3-Edge")
    ap.add_argument("--clips", type=int, default=8)
    ap.add_argument("--clip-dir", default=None, help="default outputs/cosmos/clips (or clips_heldout with --held-out)")
    ap.add_argument("--held-out", action="store_true",
                    help="clips in freshly generated random rooms (seeds 60000+): layouts no training set contains")
    ap.add_argument("--world-scale", type=float, default=10.0)
    ap.add_argument("--steps", type=int, default=30, help="diffusion steps")
    ap.add_argument("--out", default="outputs/cosmos/zero_shot")
    ap.add_argument("--save-pred", action="store_true",
                    help="also save the predicted frames (<out>/pred_<seed>.npz) for scripts/ball_eval.py")
    ap.add_argument("--start-frame", type=int, default=0,
                    help="predict from this frame on (frames before it are only available as history)")
    ap.add_argument("--history", type=int, default=0,
                    help="past frames shown to the model besides the current one (a multiple of 4, <= start frame; "
                         "EXPERIMENTS #20); 0 = one still image, as before")
    ap.add_argument("--shard", default="0/1", help="i/n: only every n-th clip, starting at i (Slurm arrays)")
    args = ap.parse_args()
    if args.history % 4 or args.history > args.start_frame:
        ap.error("--history must be a multiple of 4 and at most --start-frame")

    out = Path(args.out)
    t0 = time.perf_counter()
    clip_dir = Path(args.clip_dir or ("outputs/cosmos/clips_heldout" if args.held_out else "outputs/cosmos/clips"))
    existing = sorted(clip_dir.glob("clip_*.npz")) if args.clip_dir else []
    if existing:  # a prepared folder (e.g. realistic held-out rooms rendered in Blender): use its clips as they are
        from sandbox.data.clips import Clip

        clips = [Clip.load(f) for f in existing[: args.clips]]
    else:
        clips = load_or_make_clips(clip_dir, args.clips,
                                   seeds=held_out_random_seeds(args.clips) if args.held_out else None)
    si, sn = map(int, args.shard.split("/"))
    clips = clips[si::sn]
    print(f"{len(clips)} clips ready in {time.perf_counter() - t0:.0f}s ({clips[0].frames.shape[1:3]} px)")
    backend = DiffusersBackend(args.model, steps=args.steps) if args.backend == "diffusers" else None

    rows = []
    for i, clip in enumerate(clips):
        av = states_to_av_actions(clip.states[0], clip.states[1:], world_scale=args.world_scale)
        if args.backend == "sim":
            backend = SimRenderBackend(clip_task(clip.seed).room, world_scale=args.world_scale)
            backend.state0 = clip.states[0]
        S, H = args.start_frame, args.history
        first = S - H  # the first frame the model is shown
        context = clip.frames[first: S + 1] if H else clip.frames[S]
        pred = backend.generate(context, pad_chunk(av[first:]), seed=i)[: len(clip.frames) - first]
        if pred.shape[1:3] != clip.frames.shape[1:3]:  # model canvas differs: compare at the real size
            pred = np.stack([np.asarray(Image.fromarray(f).resize(clip.frames.shape[2:0:-1])) for f in pred])
        pred = np.concatenate([clip.frames[: S + 1], pred[H + 1:]])  # aligned with the clip; real up to the start frame
        real = clip.frames
        per_frame = [dict(t=(k - S) / AV_FPS, psnr=psnr(pred[k], real[k]), psnr_small=psnr(small(pred[k]), small(real[k])),
                          frozen=psnr(real[S], real[k]), frozen_small=psnr(small(real[S]), small(real[k])))
                     for k in range(S + 1, len(real))]
        gen_s = getattr(backend, "last_seconds", 0.0)
        rows.append(dict(clip=clip.seed, room=clip.room, gen_seconds=gen_s, frames=per_frame))
        side_by_side_gif(real, pred, out / f"clip_{clip.seed}.gif", f"{clip.room} #{clip.seed}")
        if args.save_pred:
            np.savez_compressed(out / f"pred_{clip.seed}.npz", pred=pred)
        at = {s: per_frame[int(s * AV_FPS) - 1] for s in (1, 3, 6) if int(s * AV_FPS) <= len(per_frame)}
        print(f"clip {clip.seed} ({clip.room:13s}) gen {gen_s:5.1f}s  coarse PSNR model/frozen  "
              + "  ".join(f"{s}s {v['psnr_small']:5.1f}/{v['frozen_small']:5.1f}" for s, v in at.items()))

    summary = dict(backend=args.backend, model=args.model, world_scale=args.world_scale, steps=args.steps,
                   clips=rows)
    try:
        import torch

        if torch.cuda.is_available():
            summary["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
            summary["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    out.mkdir(parents=True, exist_ok=True)
    (out / ("results.json" if sn == 1 else f"results_{si}.json")).write_text(json.dumps(summary, indent=1, default=float))

    def mean_at(key, s):
        vals = [r["frames"][int(s * AV_FPS) - 1][key] for r in rows if len(r["frames"]) >= int(s * AV_FPS)]
        vals = [v for v in vals if np.isfinite(v)]
        return np.mean(vals) if vals else float("inf")

    print("\nmean PSNR (dB)          1 s     3 s     6 s")
    for key, name in [("psnr", "model, full res"), ("frozen", "frozen, full res"),
                      ("psnr_small", "model, coarse"), ("frozen_small", "frozen, coarse")]:
        print(f"  {name:20s} " + "  ".join(f"{mean_at(key, s):6.1f}" for s in (1, 3, 6)))
    if "peak_gpu_gib" in summary:
        print(f"peak GPU memory {summary['peak_gpu_gib']:.1f} GiB on {summary['gpu']}")
    print(f"wrote {out / 'results.json'} and side-by-side GIFs")


if __name__ == "__main__":
    main()
