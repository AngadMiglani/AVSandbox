"""Generate driving logs for training dynamics models.

Policy mix (per episode, seeded):
  mpc        ground-truth MPC driving to a random goal (clean, goal-directed driving)
  noisy_mpc  MPC with heavy action noise + random bursts (near-misses, some collisions)
  random     smooth random steering/throttle (covers reverse, hard turns, odd speeds; crashes)
Rooms: the config rooms and random rooms, each episode with a random start + goal.
Episodes end on collision (the collision step is logged), reaching the goal, or a step limit.

Examples:
  python scripts/collect_data.py --episodes 400 --out episodes/train
  python scripts/collect_data.py --episodes 50 --out episodes/frames --frames   # with camera PNGs
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sandbox.data.logger import EpisodeLogger
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.env.car import CarParams
from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import list_rooms, load_room, random_room, sample_start_goal
from sandbox.goals.schema import Goal
from sandbox.planner.runner import Agent

POLICIES = {"mpc": 0.4, "noisy_mpc": 0.3, "random": 0.3}
COLLECT_NOISE = dict(action_noise=0.05, state_noise_pos=0.002, state_noise_heading=0.004)


def random_policy(rng: np.random.Generator):
    """Ornstein-Uhlenbeck-ish smooth random commands, with occasional mode switches."""
    a = np.array([0.0, 0.3])
    target = np.array([rng.uniform(-1, 1), rng.uniform(-0.6, 1.0)])

    def act(env):
        nonlocal a, target
        if rng.random() < 0.04:
            target = np.array([rng.uniform(-1, 1), rng.uniform(-0.6, 1.0)])
        a = np.clip(a + 0.15 * (target - a) + rng.normal(0, [0.12, 0.08]), -1, 1)
        return a.copy()

    return act


def run_one(args) -> dict:
    idx, out, base_seed, save_frames, max_steps = args
    rng = np.random.default_rng(base_seed + idx)
    policy = rng.choice(list(POLICIES), p=list(POLICIES.values()))
    names = list_rooms() + ["random"]
    name = names[rng.integers(len(names))]
    car = CarParams(**COLLECT_NOISE)
    # vary top speed a little so the model sees a range of speeds
    car = replace(car, max_speed=float(rng.uniform(0.8, 1.3)))
    room = random_room(rng, car) if name == "random" else load_room(name)
    task = sample_start_goal(room, rng, car)
    env = RCCarEnv(room, car_params=car, use_camera=save_frames, max_steps=max_steps)
    env.reset(seed=int(base_seed + idx), options={"start": task[0], "goal": Goal(task[1])})

    agent, act_random = None, None
    if policy in ("mpc", "noisy_mpc"):
        clean = replace(car, action_noise=0.0, state_noise_pos=0.0, state_noise_heading=0.0)
        agent = Agent(env, BicycleDynamics(clean), rng=rng)
    if policy in ("random", "noisy_mpc"):
        act_random = random_policy(rng)

    meta = dict(room=room.name, seed=int(base_seed + idx), policy=str(policy), car=asdict(car),
                goal=env.goal.to_dict(), start=list(task[0]))
    log = EpisodeLogger(out, f"ep_{idx:05d}", meta, save_frames=save_frames)
    burst = 0
    info = {"collided": False, "reached": False}
    for _ in range(max_steps):
        if policy == "random":
            a = act_random(env)
        else:
            a, _, _ = agent.act(env, env.goal)
            if policy == "noisy_mpc":
                if burst == 0 and rng.random() < 0.03:
                    burst = int(rng.integers(5, 25))  # a stretch of random driving
                if burst > 0:
                    a = act_random(env)
                    burst -= 1
                else:
                    a = np.clip(a + rng.normal(0, [0.35, 0.25]), -1, 1)
                agent.planner.commit(a)  # keep the planner's in-flight command record honest
        state = env.car.state
        frame = env.observation().image if save_frames else None
        _, _, term, trunc, info = env.step(a)
        log.log(env.t - car.dt, state, a, info["collided"], info["goal_dist"], frame)
        if term or trunc:
            break
    frame = env.image() if save_frames else None
    log.log(env.t, env.car.state, None, False, env.goal_dist(), frame)
    outcome = dict(reached=bool(info["reached"]), collided=bool(info["collided"]), steps=env.steps)
    log.close(outcome)
    return dict(policy=str(policy), room=room.name, **outcome)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--out", default="episodes/train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", action="store_true", help="also save first-person PNG frames")
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    jobs = [(i, args.out, args.seed * 100_000, args.frames, args.max_steps) for i in range(args.episodes)]
    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        results = pool.map(run_one, jobs, chunksize=4)
    steps = sum(r["steps"] for r in results)
    print(f"{len(results)} episodes, {steps} steps ({steps * 0.05 / 60:.1f} min of driving) "
          f"in {time.perf_counter() - t0:.0f}s -> {args.out}")
    for p in POLICIES:
        rs = [r for r in results if r["policy"] == p]
        if rs:
            print(f"  {p:10s} {len(rs):4d} episodes  reached {np.mean([r['reached'] for r in rs]):4.0%}  "
                  f"collided {np.mean([r['collided'] for r in rs]):4.0%}")


if __name__ == "__main__":
    main()
