"""How much can a perfect probe know? Crash detection from EXACT ray readings, by number of rays and field of view
(probe v2 design, EXPERIMENTS #18).

Replays the distillation teacher plans (start view + 12 candidate 2 s plans, true crash labels): for each plan, exact
ray distances are cast from the true room at the current pose and at every future frame (10 fps), turned into
obstacle points, and checked against the car's disc cover along the path, exactly as the planner does with the probe.
A perfect 9-ray, 90 deg probe is today's ceiling; more rays / a wider view show what a better probe format could
reach. Nothing here is learned.

    python scripts/probe_ceiling.py --data outputs/distill/teacher_v3 --views-root <blender v3 root> --starts 150
    python scripts/probe_ceiling.py --data outputs/distill/teacher_v2 --starts 150      # sandbox rooms
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from sandbox.dynamics.reactive import HIT_FRACTION, disc_clearance
from sandbox.env.car import IH, IX, IY, CarParams
from sandbox.probe import RAY_RANGE, RENDER


def room_for(view: str, root: str | None, cache: dict):
    kind, key = view.split("/", 1)
    key = key if kind == "sim" else kind  # sim: one room per seed; realistic: one room per room id
    if key in cache:
        return cache[key]
    if kind == "sim":
        from scripts.distill_teacher import start_view

        room = start_view(int(key), CarParams())[0]
    else:
        from sandbox.render.floorplan_room import load_floorplan_room

        room = load_floorplan_room(Path(root, kind, "camera", "floorplan.npz"))
    cache[key] = room
    return room


def points(room, state, n_rays: int, fov_deg: float, mount_forward: float) -> np.ndarray:
    h = state[IH]
    origin = np.array([state[IX], state[IY]]) + mount_forward * np.array([np.cos(h), np.sin(h)])
    half = np.radians(fov_deg) / 2
    ang = h + np.linspace(half, -half, n_rays) if fov_deg < 360 else h + np.linspace(0, 2 * np.pi, n_rays, False)
    r = room.raycast(origin, ang, RAY_RANGE)
    pts = origin + r[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
    return pts[r < HIT_FRACTION * RAY_RANGE]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--views-root", default=None, help="realistic teacher data: the Blender rooms root")
    ap.add_argument("--starts", type=int, default=150)
    ap.add_argument("--rays", type=int, nargs="+", default=[9, 17, 33, 65])
    ap.add_argument("--fovs", type=float, nargs="+", default=[90, 180, 360])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from scripts.train_student import paths

    car = CarParams()
    files = sorted(glob.glob(f"{args.data}/shard_*.npz"))
    keys = ["state0", "actions", "collides", "view"]
    parts = [np.load(f, allow_pickle=True) for f in files]
    d = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    idx = np.random.default_rng(0).permutation(len(d["state0"]))[: args.starts]
    d = {k: v[idx] for k, v in d.items()}
    P = paths(d, car)  # (S, K, F, 5) poses at the future frame times
    true = d["collides"].astype(bool)
    cache, rows = {}, []
    print(f"{len(idx)} start views x {P.shape[1]} plans; {true.mean():.0%} of plans truly crash", flush=True)
    for fov in args.fovs:
        for n in args.rays:
            pred = np.zeros_like(true)
            for i in range(len(idx)):
                room = room_for(str(d["view"][i]), args.views_root, cache)
                now = points(room, d["state0"][i], n, fov, RENDER.mount_forward)
                for k in range(P.shape[1]):
                    fut = [points(room, P[i, k, j], n, fov, RENDER.mount_forward) for j in range(P.shape[2])]
                    pts = np.concatenate([now] + fut)
                    pred[i, k] = len(pts) > 0 and disc_clearance(P[i, k], pts, car).min() < 0.02
            tp, fp = int((pred & true).sum()), int((pred & ~true).sum())
            row = dict(fov_deg=fov, rays=n, recall=tp / max(true.sum(), 1), false_alarm=fp / max((~true).sum(), 1),
                       accuracy=float((pred == true).mean()))
            rows.append(row)
            print(f"fov {fov:5.0f} deg  {n:3d} rays  crash recall {row['recall']:.2f}  false alarms "
                  f"{row['false_alarm']:.2f}  accuracy {row['accuracy']:.2f}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
