"""Does the world model predict where a moving ball goes? (EXPERIMENTS #17)

Whole-frame PSNR is dominated by the room and the car's own motion; a ball is a small patch. This score looks only at
the balls. For every predicted frame, two references are rendered from the car's TRUE pose: the real frame (balls
where they really are) and the same view with the balls frozen where they were at the start. In the pixels where
either shows a ball, is the prediction closer to where the balls really are, or to where they started?

  "motion score" = fraction of frames (with a visibly moved ball) where the prediction is closer to the truth.
  1.0 = always puts the ball where it goes; 0.0 = always leaves it where it was; a model that draws no ball at all
  sits wherever the background comparison happens to fall (calibrated by the "copy frame 0" row).

    python scripts/ball_eval.py --clip-dir outputs/cosmos/clips_movers_heldout \
        --runs outputs/cosmos/eval_movers/v2 outputs/cosmos/eval_movers/v3 outputs/cosmos/eval_movers/v4m
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sandbox.data.clips import Clip
from sandbox.data.clips_v2 import episode_room
from sandbox.env.camera import Camera, CameraParams
from sandbox.env.car import CarParams
from sandbox.env.room import Room

STRIDE = 2  # 10 fps frames from 20 Hz states


def references(clip: Clip, base_seed: int, movers: int):
    """Per frame: (real, balls frozen at the start, no balls) + a check that the rebuilt room matches the clip."""
    room = episode_room(clip.seed - base_seed, str(clip.source), base_seed, movers, seconds=(len(clip.states) - 1) * 0.05)
    cam = CameraParams(width=clip.frames.shape[2], height=clip.frames.shape[1])
    frozen_cam = Camera(room.at(0.0), cam)
    static_cam = Camera(Room(room.name, room.size, room.walls, list(room.objects), room.start, room.goal,
                             room.wall_height), cam)
    true0 = Camera(room.at(0.0), cam).render(clip.states[0])
    mismatch = float(np.abs(true0.astype(int) - clip.frames[0].astype(int)).mean())
    frozen = np.stack([frozen_cam.render(clip.states[k * STRIDE]) for k in range(len(clip.frames))])
    static = np.stack([static_cam.render(clip.states[k * STRIDE]) for k in range(len(clip.frames))])
    return frozen, static, mismatch


def score(pred, real, frozen, static, min_px: int = 30):
    rows = []
    for k in range(1, len(real)):
        r, f, s, p = (x[k].astype(int) for x in (real, frozen, static, pred))
        mask = (np.abs(r - s).sum(-1) > 30) | (np.abs(f - s).sum(-1) > 30)
        moved = (np.abs(r - f).sum(-1) > 30) & mask
        if moved.sum() < min_px:  # no ball in view, or it hasn't visibly moved
            continue
        e_true, e_frozen = np.abs(p - r)[mask].mean(), np.abs(p - f)[mask].mean()
        rows.append(dict(k=k, t=k / 10, e_true=float(e_true), e_frozen=float(e_frozen), closer=bool(e_true < e_frozen)))
    return rows


def summarize(rows):
    out = {}
    for name, lo, hi in [("0-1 s", 0, 1.0), ("1-3 s", 1.0, 3.0), ("3-6 s", 3.0, 6.1), ("all", 0, 6.1)]:
        rs = [r for r in rows if lo < r["t"] <= hi]
        out[name] = dict(frames=len(rs), motion_score=float(np.mean([r["closer"] for r in rs])) if rs else None,
                         err_true=float(np.mean([r["e_true"] for r in rs])) if rs else None,
                         err_frozen=float(np.mean([r["e_frozen"] for r in rs])) if rs else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip-dir", default="outputs/cosmos/clips_movers_heldout")
    ap.add_argument("--runs", nargs="*", default=[], help="cosmos_zero_shot.py --save-pred output folders")
    ap.add_argument("--base-seed", type=int, default=97000)
    ap.add_argument("--movers", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    clips = [Clip.load(f) for f in sorted(Path(args.clip_dir).glob("clip_*.npz"))]
    refs = {}
    for c in clips:
        frozen, static, mismatch = references(c, args.base_seed, args.movers)
        if mismatch > 2.0:
            print(f"clip {c.seed}: rebuilt room doesn't match the clip (mean diff {mismatch:.1f}); skipped")
            continue
        refs[c.seed] = (c, frozen, static)
    print(f"{len(refs)}/{len(clips)} clips rebuilt", flush=True)
    results = {}
    baselines = {"perfect (the real frames)": lambda c: c.frames, "copy frame 0": lambda c: np.repeat(c.frames[:1], len(c.frames), 0)}
    for name, get in list(baselines.items()) + [(Path(r).name, None) for r in args.runs]:
        rows = []
        for seed, (c, frozen, static) in refs.items():
            if get is not None:
                pred = get(c)
            else:
                f = Path([r for r in args.runs if Path(r).name == name][0], f"pred_{seed}.npz")
                if not f.exists():
                    continue
                pred = np.load(f)["pred"]
            rows += score(pred, c.frames, frozen, static)
        results[name] = summarize(rows)
        s = results[name]
        print(f"{name:28s} " + "  ".join(f"{k}: {v['motion_score']:.2f} ({v['frames']})" if v["motion_score"] is not None
                                          else f"{k}: -" for k, v in s.items()), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
