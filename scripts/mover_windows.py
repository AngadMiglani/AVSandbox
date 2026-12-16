"""Which windows of the ball clips actually show a moving ball? (EXPERIMENTS #20)

Only 18 of the 40 held-out ball clips had a ball in view at the start, so about half of v4m's "ball" training showed
none. For each clip this casts 96 rays across the camera's view at every 10 fps frame, with and without the balls, and
keeps the windows where a ball is in view for most of the history, in the last shown frame, and moves afterwards.

    python scripts/mover_windows.py --clips outputs/cosmos/train_clips_v4m --base-seed 50000 --out outputs/cosmos/windows_v4m.json
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HALF = np.radians(45)


def visible(job):
    from sandbox.data.clips import Clip
    from sandbox.data.clips_v2 import episode_room
    from sandbox.env.room import Room

    path, base, movers = job
    c = Clip.load(path)
    room = episode_room(c.seed - base, str(c.source), base, movers, seconds=(len(c.states) - 1) * 0.05)
    still = Room(room.name, room.size, room.walls, list(room.objects), room.start, room.goal, room.wall_height)
    rays = []
    for k in range(len(c.frames)):
        s = c.states[2 * k]
        o = s[:2] + 0.28 * np.array([np.cos(s[2]), np.sin(s[2])])
        a = s[2] + np.linspace(HALF, -HALF, 96)
        rays.append(int((room.at(k / 10).raycast(o, a, 6.0) < still.raycast(o, a, 6.0) - 0.02).sum()))
    return Path(path).name, rays


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--base-seed", type=int, required=True)
    ap.add_argument("--movers", type=int, default=2)
    ap.add_argument("--history", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=28)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--min-rays", type=int, default=4, help="a ball this many of 96 rays wide counts as in view")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = sorted(Path(args.clips).glob("clip_*.npz"))
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(visible, [(str(f), args.base_seed, args.movers) for f in files], chunksize=8))
    out, n_all = {}, 0
    for name, rays in res:
        v = np.array(rays) >= args.min_rays
        starts = range(0, len(v) - args.chunk, args.stride)
        n_all += len(starts)
        good = [s for s in starts if v[s + args.history] and v[s: s + args.history].mean() >= 0.5
                and v[s + args.history + 1: s + args.history + 11].mean() >= 0.5]
        if good:
            out[name] = good
    Path(args.out).write_text(json.dumps(out))
    print(f"{len(files)} clips: {len(out)} have a window with a visible ball; {sum(map(len, out.values()))} of {n_all} windows")


if __name__ == "__main__":
    main()
