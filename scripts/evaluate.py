"""Fixed evaluation set: rooms x seeds x goals -> one results table.

Each run i uses room = [config rooms..., random][i % 7], with a seeded random start pose and
reachable goal (min 1.5 m apart). Action + state noise is on by default. The same task list is
generated for every planner/model, so rows are directly comparable.

Examples:
  python scripts/evaluate.py                          # 50 runs, MPPI + random shooting, bicycle model
  python scripts/evaluate.py --runs 20 --methods mppi
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.env.car import CarParams
from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import Room, list_rooms, load_room, random_room, sample_start_goal
from sandbox.goals.schema import Goal
from sandbox.planner.mpc import MPCConfig
from sandbox.planner.runner import Agent, run_episode

EVAL_NOISE = dict(action_noise=0.05, state_noise_pos=0.002, state_noise_heading=0.004)


@dataclass
class Task:
    idx: int
    room: Room
    start: tuple
    goal: Goal


def make_tasks(n: int, base_seed: int = 1000) -> list[Task]:
    names = list_rooms() + ["random"]
    tasks = []
    for i in range(n):
        rng = np.random.default_rng(base_seed + i)
        name = names[i % len(names)]
        room = random_room(rng) if name == "random" else load_room(name)
        task = sample_start_goal(room, rng)
        assert task is not None, f"could not sample a task in {name}"
        tasks.append(Task(i, room, task[0], Goal(task[1])))
    return tasks


def make_model(name: str, car: CarParams):
    if name == "bicycle":
        return BicycleDynamics(CarParams(**{k: v for k, v in asdict(car).items() if "noise" not in k}))
    if name == "mlp" or name.endswith(".npz"):
        from sandbox.dynamics.learned_state import DEFAULT_PATH, LearnedStateDynamics

        return LearnedStateDynamics(DEFAULT_PATH if name == "mlp" else name)
    raise ValueError(f"unknown model {name!r}: bicycle | mlp | path/to/model.npz")


def evaluate(method: str, model_name: str, tasks: list[Task], noise: bool, max_steps: int, verbose: bool):
    car = CarParams(**EVAL_NOISE) if noise else CarParams()
    rows = []
    for task in tasks:
        env = RCCarEnv(task.room, car_params=car, use_camera=False, max_steps=max_steps)
        agent = Agent(env, make_model(model_name, car), MPCConfig(method=method, delay_steps=car.delay_steps),
                      rng=np.random.default_rng(task.idx))
        r = run_episode(env, agent, seed=task.idx, reset_options={"room": task.room, "start": task.start,
                                                                  "goal": task.goal})
        rows.append(dict(task=task.idx, room=task.room.name, success=r.success, collided=r.collided,
                         reached=r.reached, time_s=r.time_s, plan_ms=r.plan_time_mean * 1000,
                         plan_ms_max=r.plan_time_max * 1000, estops=r.n_emergency_stops,
                         final_goal_dist=r.final_goal_dist))
        if verbose:
            status = "ok " if r.success else ("COLLISION" if r.collided else "timeout")
            print(f"  [{method}/{model_name}] task {task.idx:3d} {task.room.name:14s} {status:9s} "
                  f"t={r.time_s:5.1f}s plan={r.plan_time_mean*1000:4.1f}ms")
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    return dict(runs=n, success=sum(r["success"] for r in rows) / n, collision=sum(r["collided"] for r in rows) / n,
                timeout=sum(not r["reached"] and not r["collided"] for r in rows) / n,
                time_to_goal=float(np.mean([r["time_s"] for r in succ])) if succ else float("nan"),
                plan_ms=float(np.mean([r["plan_ms"] for r in rows])),
                plan_ms_max=float(np.max([r["plan_ms_max"] for r in rows])),
                estops=float(np.mean([r["estops"] for r in rows])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--methods", nargs="+", default=["mppi", "random"])
    ap.add_argument("--models", nargs="+", default=["bicycle"])
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--max-steps", type=int, default=900, help="per-episode limit (20 Hz), default 45 s")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    tasks = make_tasks(args.runs)
    results, per_room = {}, {}
    for model in args.models:
        for method in args.methods:
            t0 = time.perf_counter()
            rows = evaluate(method, model, tasks, not args.no_noise, args.max_steps, not args.quiet)
            key = f"{method} / {Path(model).stem if model.endswith('.npz') else model}"
            results[key] = summarize(rows) | {"wall_s": time.perf_counter() - t0, "rows": rows}
            per_room[key] = {room: summarize([r for r in rows if r["room"] == room])
                             for room in dict.fromkeys(r["room"] for r in rows)}

    lines = ["| planner / dynamics | runs | success | collision | timeout | time to goal (s) | plan ms (mean / max) |",
             "|---|---|---|---|---|---|---|"]
    for key, s in results.items():
        lines.append(f"| {key} | {s['runs']} | {s['success']:.0%} | {s['collision']:.0%} | {s['timeout']:.0%} | "
                     f"{s['time_to_goal']:.1f} | {s['plan_ms']:.1f} / {s['plan_ms_max']:.1f} |")
    lines += ["", "Success by room:", "",
              "| planner / dynamics | " + " | ".join(next(iter(per_room.values())).keys()) + " |",
              "|---|" + "---|" * len(next(iter(per_room.values())))]
    for key, rooms in per_room.items():
        lines.append(f"| {key} | " + " | ".join(f"{s['success']:.0%} ({s['runs']})" for s in rooms.values()) + " |")
    table = "\n".join(lines)
    print("\n" + table)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / f"eval-{stamp}.md").write_text(
        f"# Evaluation {stamp}\n\nnoise={'off' if args.no_noise else EVAL_NOISE}\n\n{table}\n")
    (out / f"eval-{stamp}.json").write_text(json.dumps(results, indent=1, default=float))
    print(f"\nwrote {out}/eval-{stamp}.md and .json")


if __name__ == "__main__":
    main()
