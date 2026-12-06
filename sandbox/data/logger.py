"""Writes driving episodes in the shared schema (sim now, real car later).

episodes/<episode_id>/
  meta.json        room, seed, car params, goal, policy, outcome
  frames/000000.png first-person RGB (optional; video models need them, the MLP doesn't)
  steps.parquet    one row per step

Row k holds the state *before* step k, the command sent at step k, and what happened during
step k (collided, goal_dist after the step). The last row is the final state with NaN
commands, so every transition k -> k+1 is available. The command sent at step k takes effect
`car.delay_steps` steps later (recorded in meta.json); `dataset.py` handles the shift.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from sandbox.env.car import CarParams, CarState

COLUMNS = ["t", "steering", "throttle", "x", "y", "heading", "speed", "collided", "goal_dist", "frame_idx",
           "steer_angle"]  # steer_angle: actual front-wheel angle, sim-only extra (not on a real car)


class EpisodeLogger:
    def __init__(self, root: str | Path, episode_id: str, meta: dict, save_frames: bool = False):
        self.dir = Path(root) / episode_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.save_frames = save_frames
        if save_frames:
            (self.dir / "frames").mkdir(exist_ok=True)
        self.meta = dict(meta, episode_id=episode_id)
        self.rows: list[dict] = []

    def log(self, t: float, state: CarState, command, collided: bool, goal_dist: float | None,
            frame: np.ndarray | None = None):
        idx = -1
        if self.save_frames and frame is not None:
            idx = len(self.rows)
            Image.fromarray(frame).save(self.dir / "frames" / f"{idx:06d}.png")
        cmd = (np.nan, np.nan) if command is None else tuple(float(c) for c in command)
        self.rows.append(dict(t=float(t), steering=cmd[0], throttle=cmd[1], x=state.x, y=state.y,
                              heading=state.heading, speed=state.speed, collided=bool(collided),
                              goal_dist=np.nan if goal_dist is None else float(goal_dist), frame_idx=idx,
                              steer_angle=state.steer))

    def close(self, outcome: dict) -> Path:
        pd.DataFrame(self.rows, columns=COLUMNS).to_parquet(self.dir / "steps.parquet", index=False)
        self.meta["outcome"] = outcome
        self.meta["n_steps"] = len(self.rows) - 1
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1, default=_json_default))
        return self.dir


def car_meta(car: CarParams) -> dict:
    return asdict(car)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))
