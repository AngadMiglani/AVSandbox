"""Shared evaluation: the fixed task set and closed-loop evaluation of any agent.

Each run i uses room = [config rooms..., random][i % 7], with a seeded random start pose and a
reachable goal (min 1.5 m apart). Action + state noise is on by default. The same task list is
generated for every agent, so results are directly comparable. Used by scripts/evaluate.py,
scripts/data_scaling.py and sandbox/rl/train_ppo.py.
"""

from __future__ import annotations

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


def make_agent(method: str, model_name: str, env: RCCarEnv, car: CarParams, seed: int):
    """MPC (method + dynamics model) or a learned policy: 'ppo:<path to .zip>' or 'ppo:<path>@<epsilon>'."""
    if model_name.startswith("ppo:"):
        from sandbox.rl.nav_env import PPOAgent

        path, _, eps = model_name[4:].partition("@")
        return PPOAgent(path, epsilon=float(eps or 0.0), seed=seed)
    return Agent(env, make_model(model_name, car), MPCConfig(method=method, delay_steps=car.delay_steps),
                 rng=np.random.default_rng(seed))


def label(method: str, model_name: str) -> str:
    if model_name.startswith("ppo:"):
        path, _, eps = model_name[4:].partition("@")
        run = Path(path).parent.name if Path(path).parent.name != "ckpts" else Path(path).parent.parent.name
        return f"PPO policy ({run})" + (f", epsilon={eps}" if eps else "")
    return f"{method} / {Path(model_name).stem if model_name.endswith('.npz') else model_name}"


def evaluate(method: str, model_name: str, tasks: list[Task], noise: bool, max_steps: int, verbose: bool):
    car = CarParams(**EVAL_NOISE) if noise else CarParams()
    rows = []
    for task in tasks:
        env = RCCarEnv(task.room, car_params=car, use_camera=False, max_steps=max_steps)
        agent = make_agent(method, model_name, env, car, task.idx)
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
