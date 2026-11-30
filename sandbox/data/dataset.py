"""Loads logged episodes and turns them into training data for state-dynamics models.

Everything a learned model sees is real-car compatible: speed and the history of *applied*
commands (commands shifted by the known actuation delay). Targets are per-step motion in the
car's own frame, so the model is invariant to where the car is and which way it points.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sandbox.env.car import wrap_angle

HIST = 4  # applied commands fed to the model (current + 3 previous)


@dataclass
class Episode:
    meta: dict
    states: np.ndarray  # (T+1, 4) x, y, heading, speed
    applied: np.ndarray  # (T, 2) command that actually took effect during step k
    collided: np.ndarray  # (T,)
    steer: np.ndarray | None = None  # (T+1,) sim-only actual wheel angle (for the bicycle reference)


def load_episodes(root: str | Path, limit: int | None = None) -> list[Episode]:
    dirs = sorted(p for p in Path(root).iterdir() if (p / "steps.parquet").exists())
    if limit is not None:
        dirs = dirs[:limit]
    eps = []
    for d in dirs:
        meta = json.loads((d / "meta.json").read_text())
        df = pd.read_parquet(d / "steps.parquet")
        if len(df) < 2:
            continue
        states = df[["x", "y", "heading", "speed"]].to_numpy(float)
        cmds = df[["steering", "throttle"]].to_numpy(float)[:-1]  # last row has no command
        delay = int(meta.get("car", {}).get("delay_steps", 0))
        applied = np.concatenate([np.zeros((delay, 2)), cmds])[: len(cmds)]
        steer = df["steer_angle"].to_numpy(float) if "steer_angle" in df else None
        eps.append(Episode(meta, states, applied, df["collided"].to_numpy(bool)[:-1], steer))
    return eps


def history_windows(applied: np.ndarray, prior: np.ndarray | None = None, hist: int = HIST) -> np.ndarray:
    """(T, hist, 2): for each step k, applied commands k-hist+1..k (zeros before the start)."""
    prior = np.zeros((hist - 1, 2)) if prior is None else prior[-(hist - 1):]
    padded = np.concatenate([prior, applied])
    return np.stack([padded[k: k + hist] for k in range(len(applied))])


def body_deltas(states: np.ndarray) -> np.ndarray:
    """(T, 4) per-step motion in the car frame at step k: forward, left, dheading, dspeed."""
    d = states[1:] - states[:-1]
    h = states[:-1, 2]
    c, s = np.cos(h), np.sin(h)
    fwd = d[:, 0] * c + d[:, 1] * s
    left = -d[:, 0] * s + d[:, 1] * c
    return np.stack([fwd, left, wrap_angle(d[:, 2]), d[:, 3]], axis=1)


def features(speed: np.ndarray, hist: np.ndarray) -> np.ndarray:
    """(..., 1 + 2*HIST) model input: speed + flattened applied-command history."""
    return np.concatenate([speed[..., None], hist.reshape(*hist.shape[:-2], -1)], axis=-1)


def make_windows(eps: list[Episode], length: int, stride: int = 1) -> dict[str, np.ndarray]:
    """Fixed-length training windows for multi-step (autoregressive) training.

    Returns arrays with leading dim W (number of windows):
      v0 (W,)  hist (W, L, HIST, 2)  deltas (W, L, 4)  poses (W, L+1, 3) in the window's start frame
    """
    v0, hists, deltas, poses = [], [], [], []
    for ep in eps:
        T = len(ep.applied)
        if T < length:
            continue
        H = history_windows(ep.applied)
        D = body_deltas(ep.states)
        for k in range(0, T - length + 1, stride):
            s = ep.states[k: k + length + 1]
            h0 = s[0, 2]
            c, sn = np.cos(h0), np.sin(h0)
            dx, dy = s[:, 0] - s[0, 0], s[:, 1] - s[0, 1]
            poses.append(np.stack([dx * c + dy * sn, -dx * sn + dy * c, wrap_angle(s[:, 2] - h0)], axis=1))
            v0.append(s[0, 3])
            hists.append(H[k: k + length])
            deltas.append(D[k: k + length])
    return dict(v0=np.array(v0), hist=np.array(hists), deltas=np.array(deltas), poses=np.array(poses))
