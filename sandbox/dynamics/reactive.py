"""Camera, no imagination: the baseline a video world model has to beat (EXPERIMENTS #9).

The path comes from a state model run on the candidate commands (bicycle by default; the MLP on a real car).
Collisions come only from what the camera sees *now*: the clearance probe's 9 rays on the current frame give
obstacle points in front of the car, and each candidate's clearance along its path is the distance from the car's
disc cover to those points. Nothing outside the 90° view, behind an obstacle, or between rays is known (it counts
as free), and nothing is imagined. No map.

The same two functions (`ray_points`, `disc_clearance`) turn a video model's imagined frames into clearance when
CosmosDynamics runs with clearance_mode="rays": imagination then only adds the points seen from the imagined
viewpoints, so "now" vs "imagined" is the only difference between the two (EXPERIMENTS #9, first run confounded).
"""

from __future__ import annotations

import numpy as np

from sandbox.dynamics.base import Observation, Rollout
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.env.camera import CameraParams
from sandbox.env.car import IH, IX, IY, CarParams, car_discs

HIT_FRACTION = 0.97  # a ray reading below this fraction of its range is a hit, not "nothing in range"


def ray_points(rays: np.ndarray, state: np.ndarray, cam: CameraParams) -> np.ndarray:
    """Probe ray distances (N_RAYS,) seen from the camera of a car at `state` -> (M, 2) world hit points."""
    from sandbox.probe import RAY_RANGE

    rays = np.asarray(rays, dtype=float)
    h = state[IH]
    origin = np.array([state[IX], state[IY]]) + cam.mount_forward * np.array([np.cos(h), np.sin(h)])
    half = np.radians(cam.hfov_deg) / 2
    ang = h + np.linspace(half, -half, len(rays))  # left to right, as the probe was trained
    pts = origin + rays[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
    return pts[rays < HIT_FRACTION * RAY_RANGE]


def disc_clearance(states: np.ndarray, points: np.ndarray, car: CarParams) -> np.ndarray:
    """(..., STATE_DIM) states -> (...) clearance of the car's disc cover to the points, clipped like the probe."""
    from sandbox.probe import CLEAR_MAX, CLEAR_MIN

    if len(points) == 0:
        return np.full(states.shape[:-1], CLEAR_MAX)
    centers, r = car_discs(states, car)  # (..., K, 2)
    d = np.linalg.norm(centers[..., None, :] - points, axis=-1).min(axis=-1) - r  # (..., K)
    return np.clip(d.min(axis=-1), CLEAR_MIN, CLEAR_MAX)


def plan_clearance(path_frames: np.ndarray, now_pts: np.ndarray, future_pts: np.ndarray, car: CarParams,
                   frame_times: np.ndarray | None = None, now_horizon_s: float | None = None) -> np.ndarray:
    """(F,) clearance along one plan. future_pts: obstacle points from the imagined frames (all frames).
    now_pts: points seen in the current frame; with now_horizon_s they only count for the plan's first now_horizon_s
    seconds (EXPERIMENTS #16: the present goes stale as the car moves, so imagination decides the rest).
    None = they count for the whole plan (the original behavior)."""
    from sandbox.probe import CLEAR_MAX

    c = disc_clearance(path_frames, future_pts, car) if len(future_pts) else np.full(len(path_frames), CLEAR_MAX)
    c_now = disc_clearance(path_frames, now_pts, car)
    if now_horizon_s is not None and frame_times is not None:
        c_now = np.where(frame_times <= now_horizon_s, c_now, CLEAR_MAX)
    return np.minimum(c, c_now)


def current_points(probe, obs: Observation, cam: CameraParams) -> np.ndarray:
    from sandbox.probe import N_RAYS

    rays = probe.outputs(np.asarray(obs.image)[None, None])[0, 0, :N_RAYS]
    return ray_points(rays, obs.state.to_array(), cam)


class ReactiveProbeDynamics:
    def __init__(self, probe, car: CarParams | None = None, path_model=None, cam: CameraParams | None = None,
                 fps: int = 10, sim_dt: float = 0.05):
        from sandbox.probe import RENDER

        self.probe, self.car = probe, car or CarParams()
        self.path_model = path_model or BicycleDynamics(self.car)
        self.cam = cam or RENDER
        self.stride = int(round(1.0 / (fps * sim_dt)))

    def obstacle_points(self, obs: Observation) -> np.ndarray:
        """(M, 2) world points where the probe's rays on the current frame hit something within range."""
        return current_points(self.probe, obs, self.cam)

    def clearance(self, states: np.ndarray, points: np.ndarray) -> np.ndarray:
        return disc_clearance(states, points, self.car)

    def predict(self, obs: Observation, actions: np.ndarray) -> Rollout:
        if obs.state is None or obs.image is None:
            raise ValueError("ReactiveProbeDynamics needs obs.state (for the path) and obs.image (the camera)")
        path = self.path_model.predict(obs, np.asarray(actions, dtype=float)).states  # (N, H, D)
        steps = np.arange(self.stride - 1, path.shape[1], self.stride)  # same frame times as the video model
        pts = self.obstacle_points(obs)
        extras = dict(clearance=self.clearance(path[:, steps], pts), frame_steps=steps, obstacle_points=pts)
        return Rollout(states=path, frames=None, extras=extras)
