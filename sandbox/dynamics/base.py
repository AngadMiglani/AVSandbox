"""The one interface every dynamics model implements.

The planner, scorer and visualizer depend only on this module. Swapping the hand-written
bicycle model for a learned MLP, Cosmos 3, or a real car must not change them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from sandbox.env.car import STATE_DIM, CarState

__all__ = ["Observation", "Rollout", "DynamicsModel", "STATE_DIM"]


@dataclass
class Observation:
    state: CarState | None  # pose + speed (sim only; None on the real car)
    image: np.ndarray | None  # first-person RGB frame (H, W, 3) uint8
    t: float
    # Commands that have already taken effect on the car, oldest first, (K, 2). Known on a real
    # car too (it's what we sent, shifted by the actuation delay). Learned models use it to
    # infer actuator lag; `predict(actions)` then means "apply these starting now".
    action_history: np.ndarray | None = None
    # Surround range scans of the last ~1 s, oldest first (sandbox/perception/surround.py `Scan`), if the car has them.
    scans: list | None = None


@dataclass
class Rollout:
    states: np.ndarray | None  # (N, H, STATE_DIM) if the model predicts state
    frames: np.ndarray | None  # (N, H, h, w, 3) if the model predicts video
    extras: dict = field(default_factory=dict)  # e.g. model confidence

    @property
    def n_candidates(self) -> int:
        arr = self.states if self.states is not None else self.frames
        return 0 if arr is None else arr.shape[0]

    @property
    def horizon(self) -> int:
        arr = self.states if self.states is not None else self.frames
        return 0 if arr is None else arr.shape[1]


@runtime_checkable
class DynamicsModel(Protocol):
    def predict(self, obs: Observation, actions: np.ndarray) -> Rollout:
        """actions: (N_candidates, H, 2) = [steering, throttle] in [-1, 1].
        Returns N imagined futures of length H (the state/frame *after* each action)."""
        ...
