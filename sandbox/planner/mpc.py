"""Sampling-based MPC: sample candidates -> imagine with the dynamics model -> score -> act -> replan.

Two update rules:
  random  (random shooting): execute the best candidate.
  mppi    (MPPI): blend candidates with softmax(-cost / lambda) weights into a new nominal plan.
          The blend is itself imagined and scored, and only used if it beats the best sample,
          so averaging can never steer into a collision the samples avoided.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from sandbox.dynamics.base import DynamicsModel, Observation, Rollout
from sandbox.goals.schema import Goal
from sandbox.planner.sampler import CandidateSampler, SamplerConfig
from sandbox.planner.scorer import Scorer, ScoreResult


@dataclass
class MPCConfig:
    method: str = "mppi"  # mppi | random
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    temperature: float = 1.0  # MPPI: lambda = temperature * (cost spread of the top ~1/8)
    # Actuation delay compensation: commands already sent but not yet applied are prepended
    # to every candidate before imagining, so plans start from where the car will really be.
    delay_steps: int = 1
    # Imagine only the k most promising candidates with the (slow) dynamics model: all candidates are first scored
    # with a fast prefilter model (e.g. bicycle path + current-frame rays). 0 = off (every candidate is imagined).
    # Model-agnostic; meant for video models (EXPERIMENTS #9: ~9 s per imagined Cosmos candidate on an A5000).
    prefilter_k: int = 0


@dataclass
class PlanResult:
    action: np.ndarray  # (2,) first action of the chosen plan
    plan: np.ndarray  # (H, 2) chosen action sequence
    plan_states: np.ndarray | None  # (H, D) imagined states of the chosen plan
    plan_cost: float
    plan_terms: dict[str, float]
    candidates: np.ndarray  # (N, H, 2)
    rollout: Rollout  # imagined futures of the candidates
    score: ScoreResult
    sources: np.ndarray  # (N,) candidate source labels (see CandidateSampler.sample)
    chose: str  # "best_sample" | "mppi_blend"
    plan_time: float  # seconds
    obs: Observation | None = None  # what the plan was made from
    pending: np.ndarray | None = None  # in-flight commands prepended before imagining

    def applied_sequence(self) -> np.ndarray:
        """(H, 2) commands the car will actually apply if this plan is followed (pending first)."""
        if self.pending is None or len(self.pending) == 0:
            return self.plan
        return np.concatenate([self.pending, self.plan[: len(self.plan) - len(self.pending)]])


class MPCPlanner:
    def __init__(self, model: DynamicsModel, scorer: Scorer, config: MPCConfig | None = None,
                 rng: np.random.Generator | None = None, prefilter_model: DynamicsModel | None = None):
        self.model, self.scorer, self.prefilter_model = model, scorer, prefilter_model
        self.cfg = config or MPCConfig()
        self.sampler = CandidateSampler(self.cfg.sampler, rng)
        self.nominal: np.ndarray | None = None
        self.prev_action = np.zeros(2)
        self.pending = np.zeros((self.cfg.delay_steps, 2))  # sent, not yet applied (oldest first)

    def reset(self):
        self.nominal, self.prev_action = None, np.zeros(2)
        self.pending = np.zeros((self.cfg.delay_steps, 2))

    def commit(self, executed: np.ndarray):
        """Record the action actually sent to the car (after the safety filter)."""
        self.prev_action = np.asarray(executed, dtype=float).copy()
        if self.cfg.delay_steps:
            self.pending = np.concatenate([self.pending[1:], self.prev_action[None]])

    def imagine(self, obs: Observation, cands: np.ndarray, model: DynamicsModel | None = None) -> Rollout:
        """Roll candidates through the model with in-flight commands prepended.

        The sequence actually applied is [pending (d steps), cands[:, :H-d]], so states[:, k] is the
        predicted state k+1 control steps from now, i.e. the true future the car will see.
        """
        model = model or self.model
        d = self.cfg.delay_steps
        if d == 0:
            return model.predict(obs, cands)
        H = cands.shape[1]
        seq = np.concatenate([np.broadcast_to(self.pending, (len(cands), d, 2)), cands[:, : H - d]], axis=1)
        return model.predict(obs, seq)

    def plan(self, obs: Observation, goal: Goal) -> PlanResult:
        t0 = time.perf_counter()
        pending = self.pending.copy()
        cands, sources = self.sampler.sample(self.nominal)
        s0 = None if obs.state is None else obs.state.to_array()
        k = self.cfg.prefilter_k
        if k and self.prefilter_model is not None and k < len(cands):
            pre = self.scorer.score(self.imagine(obs, cands, self.prefilter_model), cands, goal, self.prev_action, s0)
            keep = np.argsort(pre.total)[:k]
            if 0 not in keep:  # always imagine the warm-start nominal too, so a good plan isn't dropped between replans
                keep[-1] = 0
            keep = np.sort(keep)
            cands, sources = cands[keep], sources[keep]
        roll = self.imagine(obs, cands)
        sc = self.scorer.score(roll, cands, goal, self.prev_action, s0)
        best = int(np.argmin(sc.total))
        plan, chose = cands[best], "best_sample"
        plan_states = None if roll.states is None else roll.states[best]
        plan_cost = float(sc.total[best])
        plan_terms = {k: float(v[best]) for k, v in sc.terms.items()}

        if self.cfg.method == "mppi":
            c = np.sort(sc.total)
            spread = max(c[max(len(c) // 8, 1)] - c[0], 1e-6)
            wts = np.exp(-(sc.total - c[0]) / (self.cfg.temperature * spread))
            wts /= wts.sum()
            blend = np.clip(np.tensordot(wts, cands, axes=1), -1, 1)
            broll = self.imagine(obs, blend[None])
            bsc = self.scorer.score(broll, blend[None], goal, self.prev_action, s0)
            if bsc.total[0] <= plan_cost:
                plan, chose, plan_cost = blend, "mppi_blend", float(bsc.total[0])
                plan_states = None if broll.states is None else broll.states[0]
                plan_terms = {k: float(v[0]) for k, v in bsc.terms.items()}
        elif self.cfg.method != "random":
            raise ValueError(f"unknown MPC method {self.cfg.method!r}")

        # Warm start: shift the chosen plan one step, repeat the last action.
        self.nominal = np.concatenate([plan[1:], plan[-1:]], axis=0)
        return PlanResult(plan[0].copy(), plan, plan_states, plan_cost, plan_terms, cands, roll, sc, sources, chose,
                          time.perf_counter() - t0, obs, pending)
