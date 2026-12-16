"""How far does the world model move a ball, as a fraction of how far it really goes? (EXPERIMENTS #20)

Sharper than scripts/ball_eval.py, which only asks "closer to the truth or to frozen?" and gives 0.34 to a model that
predicts nothing. For every predicted frame the same view is rendered (from the car's true pose) with the balls at
h x their true displacement since the last frame the model saw, for h = -1 ... 2, and once with no balls at all. The
version that matches the prediction best in the pixels where the versions differ says what the model did:

    h = 1 follows the ball   |   h = 0 leaves it where it was   |   "none" the ball vanished / smeared away

Only balls the model could see count (visible in the last frame it was given), and only frames where the truth has
visibly moved. 95% CIs resample whole clips (frames of one clip are not independent).

    python scripts/ball_motion.py --start-frame 8 --runs outputs/cosmos/eval_history/v4m_h0 outputs/cosmos/eval_history/v4m_h8
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sandbox.data.clips import Clip
from sandbox.data.clips_v2 import episode_room
from sandbox.env.camera import Camera, CameraParams
from sandbox.env.room import Circle, Room

STRIDE, FPS = 2, 10
FRACTIONS = np.array([-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
WINDOWS = [("0-1 s", 0, 1.0), ("1-2 s", 1.0, 2.0), ("2-5 s", 2.0, 5.3)]
MIN_PX = 30


def room_with(room, balls) -> Room:
    return Room(room.name, room.size, room.walls, list(room.objects) + balls, room.start, room.goal, room.wall_height)


def versions(clip: Clip, base_seed: int, movers: int, S: int, last: int):
    """Per predicted frame k: renders (len(FRACTIONS) + 1, H, W, 3), the last one without balls."""
    room = episode_room(clip.seed - base_seed, str(clip.source), base_seed, movers, seconds=(len(clip.states) - 1) * 0.05)
    cam = Camera(room.at(0.0), CameraParams(width=clip.frames.shape[2], height=clip.frames.shape[1]))
    if np.abs(cam.render(clip.states[0]).astype(int) - clip.frames[0].astype(int)).mean() > 2.0:
        return None  # the rebuilt room is not the clip's room

    def shot(balls, state):
        cam.set_room(room_with(room, balls))
        return cam.render(state)

    def seen(m):  # in view in the last frame the model was shown?
        s = clip.states[S * STRIDE]
        return (np.abs(shot([m.solid(S / FPS)], s).astype(int) - shot([], s).astype(int)).sum(-1) > 30).sum() >= MIN_PX

    visible = [m for m in room.movers if seen(m)]
    hidden = [m for m in room.movers if m not in visible]
    if not visible:
        return {}
    out = {}
    for k in range(S + 1, last + 1):
        s, t = clip.states[k * STRIDE], k / FPS
        others = [m.solid(t) for m in hidden]  # balls the model never saw are drawn where they are, in every version
        imgs = []
        for h in FRACTIONS:
            balls = [Circle(m.name, tuple(m.center(S / FPS) + h * (m.center(t) - m.center(S / FPS))), m.radius, m.color,
                            m.height) for m in visible]
            imgs.append(shot(balls + others, s))
        imgs.append(shot(others, s))
        out[k] = np.stack(imgs)
    return out


def score_clip(job):
    path, runs, base_seed, movers, S, last = job
    clip = Clip.load(path)
    last = min(last, len(clip.frames) - 1)
    V = versions(clip, base_seed, movers, S, last)
    if V is None:
        return clip.seed, None
    i1, i0 = list(FRACTIONS).index(1.0), list(FRACTIONS).index(0.0)
    preds = {"real frames": clip.frames, "repeat last frame": np.repeat(clip.frames[S: S + 1], len(clip.frames), 0)}
    for r in runs:
        f = Path(r, f"pred_{clip.seed}.npz")
        if f.exists():
            preds[Path(r).name] = np.load(f)["pred"]
    rows = {n: [] for n in preds}
    for k, imgs in V.items():
        im = imgs.astype(int)
        if (np.abs(im[i1] - im[i0]).sum(-1) > 30).sum() < MIN_PX:
            continue  # the ball hasn't visibly moved (or left the view)
        mask = (np.abs(im - im[-1]).sum(-1) > 30).any(0)
        for n, p in preds.items():
            err = np.abs(im[:, mask] - p[k].astype(int)[mask]).mean((1, 2))
            b = int(err.argmin())
            rows[n].append(((k - S) / FPS, float(FRACTIONS[b]) if b < len(FRACTIONS) else None))
    return clip.seed, rows


def summarize(per_clip: list[list], n_boot: int = 2000) -> dict:
    out = {}
    rng = np.random.default_rng(0)
    for name, lo, hi in WINDOWS:
        C = []  # per clip: frames, follows (0.5-1.5), frozen (|h| <= 0.25), vanished
        for rows in per_clip:
            h = [x for t, x in rows if lo < t <= hi]
            if h:
                C.append([len(h), sum(x is not None and 0.5 <= x <= 1.5 for x in h),
                          sum(x is not None and abs(x) <= 0.25 for x in h), sum(x is None for x in h)])
        if not C:
            out[name] = None
            continue
        C = np.array(C, float)
        idx = rng.integers(len(C), size=(n_boot, len(C)))
        boot = C[idx].sum(1)
        ci = np.percentile(boot[:, 1] / boot[:, 0], [2.5, 97.5])
        T = C.sum(0)
        out[name] = dict(clips=len(C), frames=int(T[0]), follows=T[1] / T[0], follows_ci=ci.tolist(), frozen=T[2] / T[0],
                         vanished=T[3] / T[0])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip-dir", default="outputs/cosmos/clips_movers_heldout")
    ap.add_argument("--runs", nargs="*", default=[], help="cosmos_zero_shot.py --save-pred folders (same --start-frame)")
    ap.add_argument("--start-frame", type=int, default=8)
    ap.add_argument("--last-frame", type=int, default=60)
    ap.add_argument("--base-seed", type=int, default=97000)
    ap.add_argument("--movers", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    files = sorted(Path(args.clip_dir).glob("clip_*.npz"))
    jobs = [(f, args.runs, args.base_seed, args.movers, args.start_frame, args.last_frame) for f in files]
    with ProcessPoolExecutor(args.workers) as ex:
        done = list(ex.map(score_clip, jobs))
    bad = [s for s, r in done if r is None]
    if bad:
        print("rebuilt room does not match the clip, skipped:", bad)
    names = ["real frames", "repeat last frame"] + [Path(r).name for r in args.runs]
    res = {}
    print("share of frames where the ball is put where it goes [95% CI over clips] (frozen / vanished)")
    for n in names:
        res[n] = summarize([r[n] for _, r in done if r and n in r])
        print(f"{n:24s} " + "   ".join(
            f"{w}: -" if v is None else f"{w}: {v['follows']:.2f} [{v['follows_ci'][0]:.2f}-{v['follows_ci'][1]:.2f}] "
            f"({v['frozen']:.2f}/{v['vanished']:.2f}) n={v['clips']}" for w, v in res[n].items()), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
