"""Closed-loop episode runner: env + planner + safety filter (+ optional visualizer).

Shared by run_mpc.py, evaluate.py and (Phase 3) collect_data.py.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from sandbox.dynamics.base import DynamicsModel
from sandbox.env.rc_env import RCCarEnv
from sandbox.goals.schema import Goal
from sandbox.planner.mpc import MPCConfig, MPCPlanner
from sandbox.planner.safety import SafetyConfig, SafetyFilter
from sandbox.planner.scorer import Scorer, ScoreWeights


@dataclass
class EpisodeResult:
    success: bool  # reached the goal with no collision
    reached: bool
    collided: bool
    steps: int
    time_s: float
    plan_time_mean: float
    plan_time_max: float
    n_emergency_stops: int
    final_goal_dist: float
    trail: np.ndarray = field(repr=False)


class Agent:
    """Planner + safety filter bound to one room. Rebuild (or call set_room) when the room changes."""

    def __init__(self, env: RCCarEnv, model: DynamicsModel, mpc: MPCConfig | None = None,
                 weights: ScoreWeights | None = None, safety: SafetyConfig | None = None,
                 rng: np.random.Generator | None = None, replan_every: int = 1, safety_model=None,
                 safety_probe=None, prefilter_model=None):
        """replan_every > 1: plan, then follow that plan for this many steps before planning again (for slow
        models like Cosmos: stop-and-think-and-go). safety_model: a fast model for the per-step safety
        check (defaults to `model`; for a video model pass the bicycle model)."""
        self.model = model
        self.scorer = Scorer(env.room, env.car_params, weights)
        mpc = mpc or MPCConfig(delay_steps=env.car_params.delay_steps)
        self.planner = MPCPlanner(model, self.scorer, mpc, rng, prefilter_model=prefilter_model)
        self.safety = SafetyFilter(env.room, env.car_params, safety_model or model, safety, probe=safety_probe)
        self.replan_every = int(replan_every)
        self._queue, self._k = None, 0

    def set_room(self, room):
        self.scorer.set_room(room)
        self.safety.room = room
        if hasattr(self.model, "set_room"):
            self.model.set_room(room)
        self.reset()

    def reset(self):
        self.planner.reset()
        self.safety.reset()
        self._queue, self._k = None, 0

    def act(self, env: RCCarEnv, goal: Goal):
        return self.act_obs(env.observation(), goal)

    def act_obs(self, obs, goal: Goal):
        """Plan (or follow the current plan) from an observation the caller built (e.g. with an estimated state)."""
        plan = None
        if self._queue is None or self._k >= min(self.replan_every, len(self._queue)):
            plan = self.planner.plan(obs, goal)
            self._queue, self._k = plan.plan, 0
        proposed = self._queue[self._k]
        self._k += 1
        action, sinfo = self.safety.filter(obs, proposed, self.planner.pending)
        self.planner.commit(action)
        return action, plan, sinfo


def run_episode(env: RCCarEnv, agent, reset_options: dict | None = None, seed: int | None = None,
                viz=None, max_steps: int | None = None, on_step=None) -> EpisodeResult:
    env.reset(seed=seed, options=reset_options)
    if reset_options and "room" in reset_options:
        agent.set_room(env.room)
    agent.reset()
    if viz is not None:
        viz.log_room(env.room)
        viz.log_goal(env.goal_point(), label=_goal_label(env.goal), tolerance=env.goal.tolerance_m)
    max_steps = max_steps or env.max_steps
    plan_times, n_estop = [], 0
    info = {"collided": False, "reached": False, "goal_dist": env.goal_dist()}
    collided = False
    for _ in range(max_steps):
        t0 = time.perf_counter()
        action, plan, sinfo = agent.act(env, env.goal)  # plan is None for policies (e.g. PPO)
        plan_times.append(time.perf_counter() - t0)
        n_estop += sinfo["emergency_stop"]
        _, _, term, trunc, info = env.step(action)
        collided |= info["collided"]
        if viz is not None:
            viz.log_step(env, action, info)
            if plan is not None:
                viz.log_plan(plan, env.car_params, sinfo)
        if on_step is not None:
            on_step(env, action, plan, sinfo, info)
        if term or trunc:
            break
    return EpisodeResult(
        success=bool(info["reached"] and not collided), reached=bool(info["reached"]), collided=collided,
        steps=env.steps, time_s=env.t, plan_time_mean=float(np.mean(plan_times)),
        plan_time_max=float(np.max(plan_times)), n_emergency_stops=n_estop,
        final_goal_dist=float(info["goal_dist"]), trail=np.array(env.trail))


def _goal_label(goal: Goal) -> str:
    if isinstance(goal.target, str):
        return f"{goal.relation} {goal.target}"
    return f"{goal.relation} ({goal.target[0]:.1f}, {goal.target[1]:.1f})"
