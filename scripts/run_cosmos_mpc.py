"""Phase 5 step 5: MPC that plans by imagining *video* (Cosmos3, or the sim-render stand-in).

Stop-and-think-and-go: plan with a few candidates, follow the chosen plan for --replan-every steps, plan
again. The sim waits while the model thinks. The safety filter uses the fast bicycle model.
Every plan's dream view (real frame + each candidate's imagined frames) is saved as a PNG, and shown
in Rerun when it's on.

  python scripts/run_cosmos_mpc.py --backend sim --room corridor            # laptop, Rerun
  python scripts/run_cosmos_mpc.py --backend sim --collision probe --no-rerun
  python scripts/run_cosmos_mpc.py --backend diffusers --room corridor --no-rerun   # cluster GPU
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.dynamics.cosmos import COSMOS_CAMERA, CosmosDynamics, DiffusersBackend, SimRenderBackend
from sandbox.env.car import CarParams
from sandbox.env.rc_env import RCCarEnv
from sandbox.planner.mpc import MPCConfig
from sandbox.planner.runner import Agent, run_episode
from sandbox.planner.sampler import SamplerConfig
from sandbox.planner.scorer import ScoreWeights
from sandbox.viz.dream import dream_mosaic


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "diffusers"], default="sim")
    ap.add_argument("--model", default="nvidia/Cosmos3-Edge")
    ap.add_argument("--room", default="corridor")
    ap.add_argument("--candidates", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=40, help="sim steps (20 Hz); 40 = 2 s = 20 video frames")
    ap.add_argument("--replan-every", type=int, default=10)
    ap.add_argument("--collision", choices=["map", "probe", "both"], default="map")
    ap.add_argument("--probe", default="models/probe.pt")
    ap.add_argument("--world-scale", type=float, default=10.0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/cosmos/mpc")
    ap.add_argument("--no-rerun", action="store_true")
    args = ap.parse_args()

    car = CarParams()
    env = RCCarEnv(args.room, car_params=car, camera_params=COSMOS_CAMERA, max_steps=int(args.seconds / car.dt))
    env.reset(seed=args.seed)
    if args.backend == "sim":
        backend = SimRenderBackend(env.room, COSMOS_CAMERA, args.world_scale)
    else:
        backend = DiffusersBackend(args.model)
    probe = None
    if args.collision != "map" or Path(args.probe).exists():
        from sandbox.probe import ClearanceProbe

        import torch

        probe = ClearanceProbe(args.probe, device="cuda" if torch.cuda.is_available() else "cpu")
    model = CosmosDynamics(backend, world_scale=args.world_scale, probe=probe, seed=args.seed)
    mpc = MPCConfig(method="random", delay_steps=car.delay_steps,
                    sampler=SamplerConfig(n_candidates=args.candidates, horizon=args.horizon))
    agent = Agent(env, model, mpc, ScoreWeights(collision_source=args.collision), rng=np.random.default_rng(args.seed),
                  replan_every=args.replan_every, safety_model=BicycleDynamics(car))
    viz = None
    if not args.no_rerun:
        from sandbox.viz.rerun_viz import RerunViz

        viz = RerunViz(app_id="rc_cosmos_mpc")
    out = Path(args.out) / f"{args.backend}_{args.room}_{args.collision}"
    out.mkdir(parents=True, exist_ok=True)
    plans = []

    def on_step(env, action, plan, sinfo, info):
        if plan is None:
            return
        best = int(np.argmin(plan.score.total))
        mosaic = dream_mosaic(plan.obs.image, plan.rollout, plan.score, chosen=best)
        Image.fromarray(mosaic).save(out / f"dream_{len(plans):03d}.png")
        if viz is not None:
            viz.log_dream(mosaic)
        gen = plan.rollout.extras.get("gen_seconds", 0.0)
        plans.append(dict(t=env.t, gen_seconds=gen, plan_seconds=plan.plan_time, cost=plan.plan_cost,
                          collides=int(plan.score.collides.sum())))
        print(f"t={env.t:5.1f}s  plan {len(plans):3d}: {plan.plan_time:6.1f}s thinking ({gen:5.1f}s video), "
              f"{int(plan.score.collides.sum())}/{len(plan.score.total)} candidates collide, "
              f"goal dist {info['goal_dist']:.2f} m", flush=True)

    t0 = time.perf_counter()
    r = run_episode(env, agent, seed=args.seed, viz=viz, on_step=on_step)
    result = dict(success=r.success, reached=r.reached, collided=r.collided, sim_seconds=r.time_s,
                  emergency_stops=r.n_emergency_stops,
                  wall_seconds=time.perf_counter() - t0, n_plans=len(plans), plans=plans, args=vars(args))
    (out / "result.json").write_text(json.dumps(result, indent=1, default=float))
    print(f"\n{'reached the goal' if r.success else 'collided' if r.collided else 'did not reach the goal'} "
          f"in {r.time_s:.1f} s sim time, {len(plans)} plans, {r.n_emergency_stops} safety stops, {result['wall_seconds']:.0f} s wall time -> {out}")


if __name__ == "__main__":
    main()
