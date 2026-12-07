"""Teacher data for distilling Cosmos into a small future-obstacle predictor (EXPERIMENTS #15).

Each sample: a start view in a room (fresh seeds 70000+, config + random rooms) and 12 candidate 2 s plans from the
planner's own sampler (primitives like hard left / straight / hard right / brake, noisy and random sequences). For
every plan:
  teacher[k, j]  the clearance probe's 9 rays + front clearance read from the j-th future frame the TEACHER imagines
                 (Cosmos, or the sim renderer = a perfect teacher)
  gt[k, j]       the same quantities computed exactly from the room at the car's true pose (control students only)
  collides[k]    whether the true path hits something
The student (sandbox/dynamics/distilled.py) learns frame0 + actions -> teacher readings.

    python scripts/distill_teacher.py --teacher sim --starts 4 --out outputs/distill/smoke          # laptop
    python scripts/distill_teacher.py --teacher cosmos --cosmos-model <planner dir> --cosmos-steps 4 \
        --starts 125 --shard 0 --out outputs/distill/teacher_v2                                       # cluster GPU
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from sandbox.data.clips import clip_task
from sandbox.dynamics.base import Observation
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.dynamics.cosmos import COSMOS_CAMERA, CosmosDynamics, DiffusersBackend, SimRenderBackend
from sandbox.env.camera import Camera
from sandbox.env.car import CarParams, CarState
from sandbox.env.room import sample_start_goal
from sandbox.planner.sampler import CandidateSampler, SamplerConfig
from sandbox.probe import N_RAYS, labels, prepare

BASE_SEED = 70000  # disjoint from clips (5000+, 20000+, 40000+, 60000+ held-out, 80000+ realistic)
CANDIDATES, HORIZON = 12, 40


def start_view(seed: int, car: CarParams):
    """(room, start state (5,), first frame) for this seed, or None if the room has no valid start."""
    rng = np.random.default_rng(seed)
    room = clip_task(seed).room
    ss = sample_start_goal(room, rng, car, min_dist=0.5)
    if ss is None:
        return None
    s = np.array([*ss[0], rng.uniform(0.0, 0.6), 0.0])  # moving at 0-0.6 m/s, wheels straight
    frame = Camera(room, COSMOS_CAMERA).render(s)
    return room, s, frame


def realistic_views(root: str, shard: int, n: int, car: CarParams, min_front_m: float = 0.15):
    """Start views from the realistic training rooms' probe renders (EXPERIMENTS #13): frames rendered in Blender at
    random poses, with the room's floor plan for exact labels. Yields (room, state (5,), frame, view id)."""
    import json

    from PIL import Image

    from sandbox.render.floorplan_room import load_floorplan_room

    man = json.loads(Path(root, "manifest.json").read_text())
    rooms = sorted(r["id"] if isinstance(r, dict) else r for r in (man["rooms"] if "rooms" in man else man)
                   if (r.get("split") if isinstance(r, dict) else None) == "train")
    cands = []
    for rid in rooms:
        lab = np.load(Path(root, rid, "probe", "labels.npz"))
        cands += [(rid, i) for i in np.flatnonzero(lab["y"][:, 9] > min_front_m)]
    rng = np.random.default_rng(1234)
    order = rng.permutation(len(cands))
    picked = [cands[i] for i in order[shard * n: (shard + 1) * n]]
    cache = {}
    for k, (rid, i) in enumerate(picked):
        if rid not in cache:
            cache[rid] = (load_floorplan_room(Path(root, rid, "camera", "floorplan.npz")),
                          np.load(Path(root, rid, "probe", "labels.npz"))["states"])
        room, states = cache[rid]
        s = np.array(states[i], dtype=float)
        if room.collides(s, car):
            continue
        s[3] = np.random.default_rng(BASE_SEED + shard * 10_000 + k).uniform(0.0, 0.6)  # moving 0-0.6 m/s
        frame = np.asarray(Image.open(Path(root, rid, "probe", "frames", f"f_{i:06d}.png")).convert("RGB"))
        yield room, s, frame, f"{rid}/{i}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", choices=["cosmos", "sim"], default="cosmos")
    ap.add_argument("--cosmos-model", default=None)
    ap.add_argument("--cosmos-steps", type=int, default=4)
    ap.add_argument("--starts", type=int, default=125, help="start views in this shard")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--probe", default="models/probe.pt")
    ap.add_argument("--out", default="outputs/distill/teacher")
    ap.add_argument("--views-root", default=None,
                    help="realistic rooms: start views from <root>/<train room>/probe/ (Blender renders) instead of sim")
    ap.add_argument("--keep-imagined", action="store_true",
                    help="also store the imagined frames at probe size (96x160), to re-read them with another probe")
    args = ap.parse_args()

    import torch

    from sandbox.probe import ClearanceProbe

    car = CarParams()
    probe = ClearanceProbe(args.probe, device="cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path_model = BicycleDynamics(car)
    cosmos_backend = DiffusersBackend(args.cosmos_model, steps=args.cosmos_steps) if args.teacher == "cosmos" else None
    rec = dict(frame0=[], state0=[], actions=[], teacher=[], gt=[], collides=[], seed=[], view=[])
    if args.keep_imagined:
        rec["imagined"] = []

    def sim_views():
        seed = BASE_SEED + args.shard * 10_000
        while True:
            seed += 1
            sv = start_view(seed, car)
            if sv is not None:
                yield (*sv, f"sim/{seed}")

    views = realistic_views(args.views_root, args.shard, args.starts * 2, car) if args.views_root else sim_views()
    t_start, done = time.perf_counter(), 0
    for k, (room, s0, frame, view) in enumerate(views):
        if done >= args.starts:
            break
        seed = BASE_SEED + args.shard * 10_000 + k
        if args.views_root and args.teacher == "sim":
            raise SystemExit("--teacher sim renders the raycaster room; for realistic views use --teacher cosmos")
        backend = cosmos_backend or SimRenderBackend(room, COSMOS_CAMERA)
        model = CosmosDynamics(backend, path_model=path_model, car=car, seed=seed)
        acts = CandidateSampler(SamplerConfig(n_candidates=CANDIDATES, horizon=HORIZON),
                                np.random.default_rng(seed + 1)).sample(None)[0]
        obs = Observation(state=CarState.from_array(s0), image=frame, t=0.0, action_history=np.zeros((1, 2)))
        roll = model.predict(obs, acts)
        steps = roll.extras["frame_steps"]
        teacher = probe.outputs(roll.frames)  # (K, F, N_RAYS + 1)
        S = roll.states[:, steps]  # (K, F, 5) true poses at the imagined frame times
        gt = np.array([[labels(room, S[k, j], car, COSMOS_CAMERA) for j in range(S.shape[1])] for k in range(len(S))])
        rec["frame0"].append(prepare(frame[None])[0])
        rec["state0"].append(s0)
        rec["actions"].append(acts)
        rec["teacher"].append(teacher.astype(np.float32))
        rec["gt"].append(gt.astype(np.float32))
        rec["collides"].append([bool(any(room.collides(st, car) for st in roll.states[k])) for k in range(len(acts))])
        rec["seed"].append(seed)
        rec["view"].append(view)
        if args.keep_imagined:
            rec["imagined"].append(prepare(roll.frames))  # (K, F, 96, 160, 3) uint8
        done += 1
        if done % 5 == 0 or done == args.starts:
            np.savez_compressed(out / f"shard_{args.shard:03d}.npz", **{k: np.asarray(v) for k, v in rec.items()},
                                teacher_kind=args.teacher, cosmos_model=str(args.cosmos_model))
            el = time.perf_counter() - t_start
            print(f"{done}/{args.starts} starts ({done * CANDIDATES} futures) in {el:.0f}s "
                  f"({el / (done * CANDIDATES):.2f} s/future)", flush=True)
    print(f"wrote {out / f'shard_{args.shard:03d}.npz'}")


if __name__ == "__main__":
    main()
