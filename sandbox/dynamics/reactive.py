"""Camera, no imagination: the baseline a video world model has to beat (EXPERIMENTS #9).

The path comes from a state model run on the candidate commands (bicycle by default; the MLP on a real car).
Collisions come only from what the camera sees *now*: the clearance probe's 9 rays on the current frame give
obstacle points in front of the car, and each candidate's clearance along its path is the distance from the car's
disc cover to those points. Nothing outside the 90° view, behind an obstacle, or between rays is known (it counts
as free), and nothing is imagined. No map.

Same output as CosmosDynamics + probe (`extras['clearance']` at `extras['frame_steps']`), so the scorer's
collision_source="probe" treats both the same way and the comparison is only "now" vs "imagined".
"""

from __future__ import annotations

import numpy as np

from sandbox.dynamics.base import Observation, Rollout
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.env.camera import CameraParams
from sandbox.env.car import IH, IX, IY, CarParams, car_discs


class ReactiveProbeDynamics:
    def __init__(self, probe, car: CarParams | None = None, path_model=None, cam: CameraParams | None = None,
                 fps: int = 10, sim_dt: float = 0.05, hit_fraction: float = 0.97):
        from sandbox.probe import CLEAR_MAX, CLEAR_MIN, N_RAYS, RAY_RANGE, RENDER

        self.probe, self.car = probe, car or CarParams()
        self.path_model = path_model or BicycleDynamics(self.car)
        self.cam = cam or RENDER
        self.stride = int(round(1.0 / (fps * sim_dt)))
        self.n_rays, self.ray_range, self.hit_range = N_RAYS, RAY_RANGE, hit_fraction * RAY_RANGE
        self.clear_min, self.clear_max = CLEAR_MIN, CLEAR_MAX

    def obstacle_points(self, obs: Observation) -> np.ndarray:
        """(M, 2) world points where the probe's rays on the current frame hit something within range."""
        rays = self.probe.outputs(np.asarray(obs.image)[None, None])[0, 0, :self.n_rays]
        s = obs.state.to_array()
        h = s[IH]
        origin = np.array([s[IX], s[IY]]) + self.cam.mount_forward * np.array([np.cos(h), np.sin(h)])
        half = np.radians(self.cam.hfov_deg) / 2
        ang = h + np.linspace(half, -half, self.n_rays)  # left to right, as the probe was trained
        pts = origin + rays[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
        return pts[rays < self.hit_range]

    def clearance(self, states: np.ndarray, points: np.ndarray) -> np.ndarray:
        """(..., STATE_DIM) states -> (...) disc-cover clearance to the obstacle points, clipped like the probe."""
        if len(points) == 0:
            return np.full(states.shape[:-1], self.clear_max)
        centers, r = car_discs(states, self.car)  # (..., K, 2)
        d = np.linalg.norm(centers[..., None, :] - points, axis=-1).min(axis=-1) - r  # (..., K)
        return np.clip(d.min(axis=-1), self.clear_min, self.clear_max)

    def predict(self, obs: Observation, actions: np.ndarray) -> Rollout:
        if obs.state is None or obs.image is None:
            raise ValueError("ReactiveProbeDynamics needs obs.state (for the path) and obs.image (the camera)")
        path = self.path_model.predict(obs, np.asarray(actions, dtype=float)).states  # (N, H, D)
        steps = np.arange(self.stride - 1, path.shape[1], self.stride)  # same frame times as the video model
        pts = self.obstacle_points(obs)
        extras = dict(clearance=self.clearance(path[:, steps], pts), frame_steps=steps, obstacle_points=pts)
        return Rollout(states=path, frames=None, extras=extras)
