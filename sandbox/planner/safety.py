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
    # "map": predict the next few steps and check them against the room (default). "probe": no map; brake
    # when the clearance probe on the *current* camera frame says the front is within probe_stop_m of
    # something (a bumper-sensor-like check; EXPERIMENTS #9).
    # "scan": like "map", but against the surfaces in the current surround scan (obs.scans; EXPERIMENTS #21), both ways.
    clearance_source: str = "map"
    probe_stop_m: float = 0.05
    # BUGS #19: also require the probe's 9 rays to put an obstacle within this distance of the car's front outline
    # before braking (the front-clearance head alone false-alarms on unfamiliar-looking frames, and a parked car sees
    # the same frame forever). None = the head alone (the original behavior).
    probe_confirm_rays_m: float | None = None


def ray_front_clearance(rays: np.ndarray, car: CarParams, cam=None) -> float:
    """Distance from the front half of the car's outline to the nearest obstacle point the probe's rays put in view
    (the probe's own clearance label, but read off its rays; CLEAR_MAX when every ray is out of range)."""
    from sandbox.dynamics.reactive import ray_points
    from sandbox.probe import CLEAR_MAX, CLEAR_MIN, RENDER, front_points

    s = np.zeros(5)  # car frame
    pts = ray_points(rays, s, cam or RENDER)
    if len(pts) == 0:
        return CLEAR_MAX
    d = np.linalg.norm(front_points(s, car)[:, None] - pts[None], axis=-1).min()
    return float(np.clip(d, CLEAR_MIN, CLEAR_MAX))


class SafetyFilter:
    def __init__(self, room: Room, car: CarParams, model: DynamicsModel, config: SafetyConfig | None = None,
                 probe=None):
        self.room, self.car, self.model, self.probe = room, car, model, probe
        self.cfg = config or SafetyConfig()
        self.prev = np.zeros(2)

    def reset(self):
        self.prev = np.zeros(2)

    def _collides_soon(self, obs: Observation, action: np.ndarray, pending: np.ndarray) -> bool:
        seq = np.concatenate([pending, np.tile(action, (self.cfg.lookahead_steps, 1))])[None]
        states = self.model.predict(obs, seq).states
        if states is None:
            return False  # can't check without state predictions
        dist = self.room.sdf
        if self.cfg.clearance_source == "scan":
            from scipy.spatial import cKDTree

            from sandbox.perception.surround import hit_points

            pts = hit_points(obs.scans[-1])
            if len(pts) == 0:
                return False
            tree = cKDTree(pts)

            def dist(c):
                return tree.query(c)[0]
        centers, r = car_discs(states[0], self.car)
        predicted = float((dist(centers) - r).min())
        c0, r0 = car_discs(obs.state.to_array(), self.car)
        current = float((dist(c0) - r0).min())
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
        if self.cfg.clearance_source == "probe":
            if self.probe is None or obs.image is None:
                raise ValueError("clearance_source='probe' needs a probe and a camera image")
            out = self.probe.outputs(np.asarray(obs.image)[None, None])[0, 0]
            front = float(out[-1])
            info["probe_clearance"] = front
            stop = front < self.cfg.probe_stop_m
            if stop and self.cfg.probe_confirm_rays_m is not None:
                info["ray_clearance"] = ray_front_clearance(out[:-1], self.car)
                stop = info["ray_clearance"] < self.cfg.probe_confirm_rays_m
            if a[1] > 0 and stop:  # only forward motion; the camera can't see behind
                a = np.array([a[0], 0.0])
                info["emergency_stop"] = True
        elif obs.state is not None and self._collides_soon(obs, a, pending):
            a = np.array([a[0], 0.0])
            info["emergency_stop"] = True
        self.prev = a
        return a, info
