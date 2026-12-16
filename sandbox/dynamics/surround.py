"""Surround scan + a forecast of everything around the car, behind the DynamicsModel interface (EXPERIMENTS #21).

The path of each candidate comes from a state model (bicycle), as in every camera-only model here. Its clearance at
each future time comes from one picture of the surroundings per time, in one of three versions:
  "now"       surfaces seen in the current scan, assumed to stay where they are (no imagination)
  "learned"   the occupancy world model (sandbox/worldmodel/occupancy.py)
  "oracle"    the sandbox's true future scan geometry: the ceiling for any world model
Planner, scorer and goal logic are the ones every other model uses.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from sandbox.dynamics.base import Observation, Rollout
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.env.car import CarParams, car_discs
from sandbox.perception.surround import hit_points, to_car
from sandbox.worldmodel.occupancy import FUTURE, HALF, N, RES, cell, make_input


def lookup(field: np.ndarray, xy: np.ndarray, outside: float) -> np.ndarray:
    """Bilinear read of a (N, N) field of cell centers at car-frame points (..., 2)."""
    g = (np.asarray(xy) + HALF) / RES - 0.5
    v = ndimage.map_coordinates(field, [g[..., 0].ravel(), g[..., 1].ravel()], order=1, mode="constant", cval=outside)
    return v.reshape(g.shape[:-1])


class SurroundDynamics:
    def __init__(self, mode: str = "now", forecaster=None, car: CarParams | None = None, path_model=None,
                 oracle=None, fps: int = 10, sim_dt: float = 0.05):
        """oracle(points_now (M, 2) world, dt) -> (M', 2): where those surfaces will be dt s from now (sandbox only)."""
        if mode == "learned" and forecaster is None:
            raise ValueError("mode 'learned' needs a forecaster")
        self.mode, self.forecaster, self.oracle = mode, forecaster, oracle
        self.car = car or CarParams()
        self.path_model = path_model or BicycleDynamics(self.car)
        self.stride = int(round(1.0 / (fps * sim_dt)))
        self.sim_dt = sim_dt
        self.last = None  # (frame, per-time distance fields), for drawing

    def _point_clearance(self, centers: np.ndarray, pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return np.full(centers.shape[:-1], np.inf)
        from scipy.spatial import cKDTree

        return cKDTree(pts).query(centers.reshape(-1, 2))[0].reshape(centers.shape[:-1])

    def predict(self, obs: Observation, actions: np.ndarray) -> Rollout:
        from sandbox.probe import CLEAR_MAX, CLEAR_MIN

        if not obs.scans:
            raise ValueError("SurroundDynamics needs obs.scans (sandbox/perception/surround.py)")
        path = self.path_model.predict(obs, np.asarray(actions, dtype=float)).states
        steps = np.arange(self.stride - 1, path.shape[1], self.stride)
        centers, r = car_discs(path[:, steps], self.car)  # (N, F, K, 2) world
        now = hit_points(obs.scans[-1])
        if self.mode == "now":
            d = self._point_clearance(centers, now)
        elif self.mode == "oracle":
            d = np.stack([self._point_clearance(centers[:, j], self.oracle(now, (s + 1) * self.sim_dt))
                          for j, s in enumerate(steps)], 1)
        else:
            frame = obs.scans[-1].state
            prob = self.forecaster(make_input(obs.scans, frame))
            occ = prob > self.forecaster.threshold
            fields = np.stack([ndimage.distance_transform_edt(~o) if o.any() else np.full((N, N), N) for o in occ]) * RES
            self.last = (frame, prob)
            d = np.empty(centers.shape[:-1])
            c = to_car(centers, frame)
            for j, s in enumerate(steps):  # linear in time between the two nearest predicted times
                t = (s + 1) * self.sim_dt
                k = int(np.clip(np.searchsorted(FUTURE, t), 1, len(FUTURE) - 1))
                w = float(np.clip((t - FUTURE[k - 1]) / (FUTURE[k] - FUTURE[k - 1]), 0, 1))
                near = [lookup(fields[q], c[:, j], 1.0) for q in (k - 1, k)]
                # between two times a moving thing is in between too: take the nearer one when they disagree a lot
                d[:, j] = np.minimum((1 - w) * near[0] + w * near[1], np.minimum(*near) + 0.1) - RES / 2
        clear = np.clip((d - r).min(-1), CLEAR_MIN, CLEAR_MAX)
        return Rollout(states=path, frames=None, extras=dict(clearance=clear, frame_steps=steps, obstacle_points=now))
