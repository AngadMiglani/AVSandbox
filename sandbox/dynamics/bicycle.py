"""Ground-truth physics wrapped as a DynamicsModel."""

from __future__ import annotations

import numpy as np

from sandbox.dynamics.base import Observation, Rollout
from sandbox.env.car import CarParams, rollout_states


class BicycleDynamics:
    """Rolls candidate action sequences through the same bicycle model the env uses.

    It does not know about the env's actuation delay or noise, so even this "ground truth"
    model has a small, realistic mismatch with what actually happens.
    """

    def __init__(self, params: CarParams | None = None):
        self.params = params or CarParams()

    def predict(self, obs: Observation, actions: np.ndarray) -> Rollout:
        if obs.state is None:
            raise ValueError("BicycleDynamics needs obs.state")
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim != 3 or actions.shape[-1] != 2:
            raise ValueError(f"actions must be (N, H, 2), got {actions.shape}")
        states = rollout_states(obs.state.to_array(), actions, self.params)
        return Rollout(states=states, frames=None, extras={})
