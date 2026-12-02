"""EXPERIMENTS #9: does imagining the future from the camera help when the car has no floor plan?

Same rooms, same planner (random shooting, same candidates / horizon / replan rate), only the information changes:

  map_oracle          floor plan for collisions and the route (today's planner: the upper bound)
  map_straight        floor plan for collisions, straight-line goal (isolates what the route knowledge is worth)
  camera_reactive     camera only, no imagination: candidate paths checked against what the probe sees *now*
  camera_imagine_sim  camera only + a *perfect* video model (renders each candidate's future): the ceiling of
                      imagination
  camera_cosmos       camera only + Cosmos imagining each candidate's future (cluster GPU; --cosmos-model)

Camera-only conditions: goal = straight-line distance to the destination point (a GPS-like waypoint), collisions =
clearance probe on frames, safety filter = probe on the current frame. No map reaches the decision.

    python scripts/camera_only.py                                  # laptop: the first four conditions, config rooms
    python scripts/camera_only.py --conditions camera_cosmos --cosmos-model nvidia/Cosmos3-Edge   # cluster
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.dynamics.cosmos import COSMOS_CAMERA, CosmosDynamics, DiffusersBackend, SimRenderBackend
from sandbox.dynamics.reactive import ReactiveProbeDynamics
from sandbox.env.car import CarParams
from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import list_rooms
from sandbox.planner.mpc import MPCConfig
from sandbox.planner.runner import Agent, run_episode
from sandbox.planner.safety import SafetyConfig
from sandbox.planner.sampler import SamplerConfig
from sandbox.planner.scorer import ScoreWeights

CONDITIONS = ["map_oracle", "map_straight", "camera_reactive", "camera_imagine_sim", "camera_cosmos"]
CAMERA_WEIGHTS = dict(collision_source="probe", goal_source="euclidean")


def build_agent(cond: str, env: RCCarEnv, car: CarParams, probe, args, rng):
    mpc = MPCConfig(method="random", delay_steps=car.delay_steps,
                    sampler=SamplerConfig(n_candidates=args.candidates, horizon=args.horizon))
    common = dict(rng=rng, replan_every=args.replan_every, safety_model=BicycleDynamics(car))
    if cond == "map_oracle":
        return Agent(env, BicycleDynamics(car), mpc, ScoreWeights(), **common)
    if cond == "map_straight":
        return Agent(env, BicycleDynamics(car), mpc, ScoreWeights(goal_source="euclidean"), **common)
    camera = dict(weights=ScoreWeights(**CAMERA_WEIGHTS), safety=SafetyConfig(clearance_source="probe"),
                  safety_probe=probe)
    if cond == "camera_reactive":
        model = ReactiveProbeDynamics(probe, car)
    elif cond == "camera_imagine_sim":
        model = CosmosDynamics(SimRenderBackend(env.room, COSMOS_CAMERA), probe=probe, seed=args.seed,
                               clearance_mode=args.clearance, car=car)
    elif cond == "camera_cosmos":
        model = CosmosDynamics(DiffusersBackend(args.cosmos_model), probe=probe, seed=args.seed,
                               clearance_mode=args.clearance, car=car)
    else:
        raise ValueError(cond)
    return Agent(env, model, mpc, **camera, **common)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS[:4], choices=CONDITIONS)
    ap.add_argument("--rooms", nargs="+", default=list_rooms())
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--candidates", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=40)
    ap.add_argument("--replan-every", type=int, default=10)
    ap.add_argument("--probe", default="models/probe.pt")
    ap.add_argument("--cosmos-model", default="nvidia/Cosmos3-Edge")
    ap.add_argument("--clearance", choices=["rays", "probe"], default="rays",
                    help="imagined frames -> clearance: same ray checker as camera_reactive (rays) or front probe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rerun", action="store_true", help="watch each run live in Rerun (map, plans, dream view)")
    ap.add_argument("--out", default="outputs/camera_only")
    args = ap.parse_args()

    import torch

    from sandbox.probe import ClearanceProbe

    probe = ClearanceProbe(args.probe, device="cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    car = CarParams()
    rows = []
    for cond in args.conditions:
        for room in args.rooms:
            env = RCCarEnv(room, car_params=car, camera_params=COSMOS_CAMERA, max_steps=int(args.seconds / car.dt))
            env.reset(seed=args.seed)
            agent = build_agent(cond, env, car, probe, args, np.random.default_rng(args.seed))
            viz, on_step = None, None
            if args.rerun:
                from sandbox.viz.dream import dream_mosaic
                from sandbox.viz.rerun_viz import RerunViz

                viz = RerunViz(app_id=f"camera_only_{cond}_{room}")

                def on_step(env, action, plan, sinfo, info, viz=viz):
                    if plan is not None and plan.rollout.frames is not None:
                        viz.log_dream(dream_mosaic(plan.obs.image, plan.rollout, plan.score,
                                                   chosen=int(np.argmin(plan.score.total))))
            t0 = time.perf_counter()
            r = run_episode(env, agent, seed=args.seed, viz=viz, on_step=on_step)
            row = dict(condition=cond, room=room, success=r.success, collided=r.collided,
                       timeout=not (r.reached or r.collided), sim_seconds=r.time_s, final_goal_dist=r.final_goal_dist,
                       emergency_stops=r.n_emergency_stops, wall_seconds=time.perf_counter() - t0)
            rows.append(row)
            what = "reached" if r.success else "COLLIDED" if r.collided else "timeout"
            print(f"{cond:20s} {room:14s} {what:8s} {r.time_s:5.1f}s sim  goal dist {r.final_goal_dist:4.2f} m  "
                  f"{r.n_emergency_stops:3d} safety stops  {row['wall_seconds']:6.0f}s wall", flush=True)
            (out / "results.json").write_text(json.dumps(rows, indent=1, default=float))

    print("\ncondition             success  collision  timeout")
    for cond in args.conditions:
        rs = [r for r in rows if r["condition"] == cond]
        n = len(rs)
        print(f"{cond:20s} {sum(r['success'] for r in rs):3d}/{n}    {sum(r['collided'] for r in rs):3d}/{n}     "
              f"{sum(r['timeout'] for r in rs):3d}/{n}")
    print(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
