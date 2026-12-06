"""How fast can Cosmos imagine, and what does speed cost? (EXPERIMENTS #14)

The planner asks for 2 s futures (20 AV action rows -> 20 frames at 10 fps) from the current frame. This measures,
on held-out clips (new random rooms, seeds 60000+), for each number of denoising steps:
  - seconds per imagined candidate (warm, after a warm-up call), one candidate per call and batched if supported
  - coarse PSNR (104x60) of the imagined frames vs the real ones at 1 s and 2 s (frozen-frame baseline alongside)
  - what the planner actually uses: the clearance probe's 9 ray distances + front clearance on imagined vs real
    frames (mean absolute error in m), i.e. does a faster, blurrier future still show the obstacles in the right place

    python scripts/cosmos_speed.py --model <planner dir> --steps 30 16 8 4 --clips 8 --batch 1 6
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from sandbox.data.clips import held_out_random_seeds, load_or_make_clips
from sandbox.dynamics.cosmos import DiffusersBackend, frames_to_uint8
from sandbox.dynamics.cosmos_actions import AV_FPS, pad_chunk, states_to_av_actions

CHUNK_S = 2.0
STARTS = (0, 20, 40)  # window start frames per clip (10 fps): 3 planner-sized futures per clip


def psnr(a, b) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def finite_mean(v) -> float:
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def small(frame, size=(104, 60)):
    from PIL import Image

    return np.asarray(Image.fromarray(frame).resize(size, Image.BILINEAR))


def windows(clips, world_scale: float, min_move_m: float = 0.3, min_turn_rad: float = 0.3):
    """(first frame, AV action rows (20, 9), real frames (21, H, W, 3)) for each 2 s window."""
    n = int(CHUNK_S * AV_FPS)
    per_frame = (len(clips[0].states) - 1) // (len(clips[0].frames) - 1)  # sim steps per video frame (20 Hz / 10 fps = 2)
    out = []
    for clip in clips:
        for f0 in STARTS:
            if f0 + n >= len(clip.frames):
                continue
            s = clip.states[f0 * per_frame: (f0 + n) * per_frame + 1]
            moved = np.linalg.norm(s[-1, :2] - s[0, :2])
            turned = abs((s[-1, 2] - s[0, 2] + np.pi) % (2 * np.pi) - np.pi)
            if moved < min_move_m and turned < min_turn_rad:
                continue  # parked (e.g. reached its goal and holding still): nothing to predict (BUGS #18)
            av = states_to_av_actions(s[0], s[1:], world_scale=world_scale)
            out.append((clip.frames[f0], av, clip.frames[f0: f0 + n + 1]))
    return out


def generate_batch(backend: DiffusersBackend, images, avs, seed: int) -> list[np.ndarray] | None:
    """One pipeline call for several candidates (same first frame in the planner). None if unsupported."""
    import torch
    from diffusers import CosmosActionCondition
    from PIL import Image

    pipe = backend.pipe or backend.load()
    conds = [CosmosActionCondition(mode="forward_dynamics", chunk_size=len(a), domain_name="av",
                                   resolution_tier=backend.resolution_tier, view_point="ego_view",
                                   raw_actions=torch.as_tensor(pad_chunk(a), dtype=torch.float32),
                                   image=Image.fromarray(np.asarray(im, dtype=np.uint8))) for im, a in zip(images, avs)]
    try:
        out = pipe(prompt=[backend.prompt] * len(conds), action=conds, fps=backend.fps,
                   num_inference_steps=backend.steps, guidance_scale=backend.guidance, use_system_prompt=False,
                   generator=torch.Generator(device="cuda").manual_seed(seed))
    except Exception as e:  # noqa: BLE001 - report, don't crash the sweep
        print(f"  batched call unsupported: {type(e).__name__}: {str(e)[:200]}", flush=True)
        return None
    vids = out.video
    if isinstance(vids, (list, tuple)) and len(vids) == len(conds) and not hasattr(vids[0], "size"):
        return [frames_to_uint8(v) for v in vids]
    arr = np.asarray(vids)
    if arr.ndim == 5 and arr.shape[0] == len(conds):
        return [frames_to_uint8(v[None]) for v in arr]
    print(f"  batched call returned an unexpected shape {getattr(arr, 'shape', None)}", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[30, 16, 8, 4])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 6])
    ap.add_argument("--clips", type=int, default=16)
    ap.add_argument("--world-scale", type=float, default=10.0)
    ap.add_argument("--probe", default="models/probe.pt")
    ap.add_argument("--out", default="outputs/cosmos/speed")
    args = ap.parse_args()

    import torch

    from sandbox.probe import ClearanceProbe

    clips = load_or_make_clips(Path("outputs/cosmos/clips_heldout"), args.clips, seeds=held_out_random_seeds(args.clips))
    wins = windows(clips, args.world_scale)
    probe = ClearanceProbe(args.probe, device="cuda")
    backend = DiffusersBackend(args.model)
    backend.load()
    gpu = torch.cuda.get_device_name(0)
    print(f"{len(wins)} two-second windows from {len(clips)} held-out clips on {gpu}", flush=True)
    backend.generate(wins[0][0], pad_chunk(wins[0][1]), seed=0)  # warm-up (compile, caches)

    rows = []
    for steps in args.steps:
        backend.steps = steps
        preds, secs = [], []
        for i, (im, av, real) in enumerate(wins):
            t0 = time.perf_counter()
            preds.append(backend.generate(im, pad_chunk(av), seed=i)[: len(real)])
            torch.cuda.synchronize()
            secs.append(time.perf_counter() - t0)
        reals = [w[2] for w in wins]
        # psnr() is inf for identical frames; windows() drops parked windows, and finite() guards the means
        p1 = [psnr(small(p[10]), small(r[10])) for p, r in zip(preds, reals)]
        p2 = [psnr(small(p[-1]), small(r[-1])) for p, r in zip(preds, reals)]
        f1 = [psnr(small(r[0]), small(r[10])) for r in reals]
        f2 = [psnr(small(r[0]), small(r[-1])) for r in reals]
        P = probe.outputs(np.stack([p[1:] for p in preds]))  # (W, 20, 10): 9 rays + front clearance
        R = probe.outputs(np.stack([r[1:] for r in reals]))
        row = dict(steps=steps, batch=1, sec_per_candidate=float(np.mean(secs)),
                   psnr_1s=finite_mean(p1), psnr_2s=finite_mean(p2),
                   frozen_1s=finite_mean(f1), frozen_2s=finite_mean(f2),
                   ray_mae_m=float(np.abs(P[..., :9] - R[..., :9]).mean()),
                   front_mae_m=float(np.abs(P[..., 9] - R[..., 9]).mean()))
        rows.append(row)
        print(f"steps {steps:2d}  {row['sec_per_candidate']:5.2f} s/candidate  coarse PSNR 1s {row['psnr_1s']:5.1f} "
              f"2s {row['psnr_2s']:5.1f} (frozen {row['frozen_1s']:.1f}/{row['frozen_2s']:.1f})  probe error rays "
              f"{row['ray_mae_m']:.3f} m, front {row['front_mae_m']:.3f} m", flush=True)

        for b in [b for b in args.batch if b > 1]:
            im0 = wins[0][0]  # the planner's case: one current frame, b different candidate futures
            avs = [wins[j % len(wins)][1] for j in range(b)]
            got = generate_batch(backend, [im0] * b, avs, seed=0)  # warm-up for this batch shape
            if got is None:
                rows.append(dict(steps=steps, batch=b, sec_per_candidate=None, note="batched call unsupported"))
                continue
            t0 = time.perf_counter()
            generate_batch(backend, [im0] * b, avs, seed=1)
            torch.cuda.synchronize()
            per = (time.perf_counter() - t0) / b
            rows.append(dict(steps=steps, batch=b, sec_per_candidate=per))
            print(f"steps {steps:2d}  batch {b}: {per:5.2f} s/candidate", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(dict(model=args.model, gpu=gpu, windows=len(wins),
                                                      peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
                                                      rows=rows), indent=1))
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB; wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
