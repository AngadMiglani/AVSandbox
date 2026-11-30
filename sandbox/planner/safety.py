"""Deterministic action filter that runs after the planner, whatever the planner or model.

1. Clamp to the valid range and limit how fast the steering command can swing.
2. Emergency stop: if holding the proposed action is predicted to collide within the next few
   steps, cut throttle to 0 (the ESC then brakes toward zero speed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sandbox.dynamics.base import DynamicsModel, Observation
from sandbox.env.car import CarParams, car_discs
from sandbox.env.room import Room


@dataclass
class SafetyConfig:
    max_steer_delta: float = 0.5  # per step, in normalized command units
    lookahead_steps: int = 3
    margin: float = 0.0  # extra clearance (m) required by the emergency check


class SafetyFilter:
    def __init__(self, room: Room, car: CarParams, model: DynamicsModel, config: SafetyConfig | None = None):
        self.room, self.car, self.model = room, car, model
        self.cfg = config or SafetyConfig()
        self.prev = np.zeros(2)

    def reset(self):
        self.prev = np.zeros(2)

    def _collides_soon(self, obs: Observation, action: np.ndarray, pending: np.ndarray) -> bool:
        seq = np.concatenate([pending, np.tile(action, (self.cfg.lookahead_steps, 1))])[None]
        states = self.model.predict(obs, seq).states
        if states is None:
            return False  # can't check without state predictions
        centers, r = car_discs(states[0], self.car)
        predicted = float((self.room.sdf(centers) - r).min())
        c0, r0 = car_discs(obs.state.to_array(), self.car)
        current = float((self.room.sdf(c0) - r0).min())
        # Only intervene if the action gets us into trouble *and* makes it worse; otherwise a car
        # already inside the (conservative) margin could never move away again.
        return predicted < self.cfg.margin and predicted < current - 1e-6

    def filter(self, obs: Observation, action: np.ndarray, pending: np.ndarray | None = None
               ) -> tuple[np.ndarray, dict]:
        """pending: (d, 2) commands already sent but not yet applied by the car (actuation delay)."""
        pending = np.zeros((0, 2)) if pending is None else np.asarray(pending, dtype=float).reshape(-1, 2)
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        d = self.cfg.max_steer_delta
        a[0] = np.clip(a[0], self.prev[0] - d, self.prev[0] + d)
        info = {"clamped": not np.allclose(a, action), "emergency_stop": False}
        if obs.state is not None and self._collides_soon(obs, a, pending):
            a = np.array([a[0], 0.0])
            info["emergency_stop"] = True
        self.prev = a
        return a, info
