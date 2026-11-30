"""Learned state dynamics: a small MLP trained on driving logs (Phase 3).

Input per step:  speed + the last HIST applied commands (the newest is the action being applied).
Output per step: motion in the car's own frame (forward, left, dheading, dspeed).
Rolled out autoregressively over the horizon, integrating the body-frame motion into world poses.

It never sees the simulator's hidden steering angle, so it must learn the servo/ESC lag from
the command history. Inference is plain numpy (weights exported from torch), so the planner
doesn't depend on torch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sandbox.dynamics.base import Observation, Rollout
from sandbox.env.car import STATE_DIM, wrap_angle

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "models" / "dynamics_mlp.npz"


def silu(x):
    return x / (1.0 + np.exp(-x))


class LearnedStateDynamics:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        z = np.load(path)
        self.layers = []
        i = 0
        while f"W{i}" in z:
            self.layers.append((z[f"W{i}"], z[f"b{i}"]))
            i += 1
        self.in_mean, self.in_std = z["in_mean"], z["in_std"]
        self.out_mean, self.out_std = z["out_mean"], z["out_std"]
        self.hist = int(z["hist"])
        self.max_steer = float(z["max_steer"])
        self.meta = json.loads(str(z["meta"]))
        self.path = str(path)

    def step(self, speed: np.ndarray, hist: np.ndarray) -> np.ndarray:
        """speed (N,), hist (N, HIST, 2) -> body-frame motion (N, 4)."""
        x = np.concatenate([speed[:, None], hist.reshape(len(hist), -1)], axis=1)
        x = (x - self.in_mean) / self.in_std
        for k, (W, b) in enumerate(self.layers):
            x = x @ W + b
            if k < len(self.layers) - 1:
                x = silu(x)
        return x * self.out_std + self.out_mean

    def predict(self, obs: Observation, actions: np.ndarray) -> Rollout:
        if obs.state is None:
            raise ValueError("LearnedStateDynamics needs obs.state (pose + speed)")
        actions = np.asarray(actions, dtype=float)
        N, H, _ = actions.shape
        prior = np.zeros((self.hist - 1, 2))
        if obs.action_history is not None and len(obs.action_history):
            ah = np.asarray(obs.action_history, dtype=float)[-(self.hist - 1):]
            prior[len(prior) - len(ah):] = ah
        hist = np.broadcast_to(prior, (N, self.hist - 1, 2)).copy()
        s = obs.state
        x, y = np.full(N, s.x), np.full(N, s.y)
        h, v = np.full(N, s.heading), np.full(N, s.speed)
        out = np.empty((N, H, STATE_DIM))
        for k in range(H):
            window = np.concatenate([hist, actions[:, k: k + 1]], axis=1)
            d = self.step(v, window)
            c, sn = np.cos(h), np.sin(h)
            x = x + d[:, 0] * c - d[:, 1] * sn
            y = y + d[:, 0] * sn + d[:, 1] * c
            h = wrap_angle(h + d[:, 2])
            v = v + d[:, 3]
            out[:, k] = np.stack([x, y, h, v, actions[:, k, 0] * self.max_steer], axis=1)
            hist = window[:, 1:]
        return Rollout(states=out, frames=None, extras={"model": "mlp"})
