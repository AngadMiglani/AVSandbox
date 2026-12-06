"""Dataset v3 pilot (EXPERIMENTS #13): v2-style driving clips in a realistic Infinigen room, frames prerendered in Blender.

    # 1. plan (laptop or CPU node): trajectories + the camera poses to render
    python scripts/make_room_clips.py plan --floorplan <room>/camera/floorplan.npz --n 100 --out <dir>
    # 2. render the poses (GPU array): scripts/slurm/room_render.sbatch with POSES=<dir>/poses.npz FRAMES=<dir>/frames
    # 3. pack frames + states into Clip files, then the unchanged prep for fine-tuning
    python scripts/make_room_clips.py pack --out <dir>
    python scripts/cosmos_ft_prepare.py --clips <dir>/clips --out <dir>/ft_data

<dir>/states/clip_<i>.npz: states (121, 5), source, seed, contact_steps.  <dir>/poses.npz: world (N, 3) camera-pose
inputs (rear-axle x, y, heading in the Blender scene) for frames 0..60 of every clip, clip/frame indices, floor_z.
<dir>/clips/clip_<seed>.npz: the usual Clip (frames (61, 480, 832, 3) uint8 + states), named by the clip's seed so
clips from many rooms can share one ft_data folder (seeds are unique across rooms).  <dir>/summary.json: v2 stats.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sandbox.data.clips import Clip
from sandbox.data.clips_room import ROOM_BASE_SEED, frame_stride, room_episode
from sandbox.data.clips_v2 import assign_sources, clip_stats, parse_mix, summarize
from sandbox.render.batch import frame_name, save_pose_file
from sandbox.render.floorplan_room import load_floorplan_room

_ROOM = None


def _init(floorplan):
    global _ROOM
    _ROOM = load_floorplan_room(floorplan)


def _plan_one(job):
    i, source, seconds, base_seed, out = job
    path = Path(out) / "states" / f"clip_{i:05d}.npz"
    if not path.exists():
        states, contacts = room_episode(i, source, _ROOM, seconds, base_seed)
        np.savez_compressed(path, states=states, source=source, seed=base_seed + i, contact_steps=contacts,
                            room=_ROOM.name)
    return i


def plan(a):
    out = Path(a.out)
    (out / "states").mkdir(parents=True, exist_ok=True)
    sources = assign_sources(a.n, parse_mix(a.mix), seed=a.base_seed)
    t0 = time.perf_counter()
    with Pool(a.workers, initializer=_init, initargs=(a.floorplan,)) as pool:
        for k, _ in enumerate(pool.imap_unordered(_plan_one, [(i, s, a.seconds, a.base_seed, str(out))
                                                              for i, s in enumerate(sources)])):
            if (k + 1) % 20 == 0:
                print(f"{k + 1}/{a.n} trajectories", flush=True)
    room = load_floorplan_room(a.floorplan)
    stride = frame_stride()
    world, clip_idx, frame_idx = [], [], []
    for i in range(a.n):
        s = np.load(out / "states" / f"clip_{i:05d}.npz")["states"][::stride]
        world.append(room.to_world(s))
        clip_idx += [i] * len(s)
        frame_idx += list(range(len(s)))
    save_pose_file(out / "poses.npz", np.concatenate(world), room.floor_z, clip=np.array(clip_idx),
                   frame=np.array(frame_idx), floorplan=str(a.floorplan))
    print(f"planned {a.n} clips ({len(clip_idx)} frames) in {time.perf_counter() - t0:.0f} s -> {out}")


def pack(a):
    from PIL import Image

    out = Path(a.out)
    poses = np.load(out / "poses.npz")
    clip_idx, frames_dir = poses["clip"], out / "frames"
    (out / "clips").mkdir(exist_ok=True)
    rows, missing = [], 0
    for i in np.unique(clip_idx):
        d = np.load(out / "states" / f"clip_{i:05d}.npz")
        target = out / "clips" / f"clip_{int(d['seed']):05d}.npz"
        idx = np.flatnonzero(clip_idx == i)
        paths = [frames_dir / frame_name(int(k)) for k in idx]
        if not all(p.exists() for p in paths):
            missing += 1
            continue
        clip = Clip(None, d["states"], str(d["room"]), int(d["seed"]), str(d["source"]), d["contact_steps"])
        if not target.exists():
            clip.frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
            clip.save(target)
        rows.append(clip_stats(clip))
    summary = summarize(rows)
    summary["missing_clips"] = missing
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--floorplan", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--mix", default=None, help='e.g. "crash=0.3,expert=0.7" (default: the v2 mix)')
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--base-seed", type=int, default=ROOM_BASE_SEED)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    k = sub.add_parser("pack")
    k.add_argument("--out", required=True)
    a = ap.parse_args()
    plan(a) if a.cmd == "plan" else pack(a)


if __name__ == "__main__":
    main()
