"""Surround view (EXPERIMENTS #21): four 90 deg cameras (front, left, right, rear = one 360 deg camera) read as a ring
of distances, a "virtual lidar" scan.

Why: with exact readings a forward 90 deg view catches 71% of crashes and a 360 deg view 100% (EXPERIMENTS #18), and a
rolling ball is only predictable if it stays in view. The scan is the hand-over point between sensors and everything
after it: the sandbox renders it (exact, or read from rendered pictures by the dense probe), a real car gets it from a
depth model on its cameras or from a lidar. The occupancy world model and the planner never know which.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sandbox.env.car import IH, IX, IY

VIEW_RAYS = 64  # per 90 deg view
SCAN_RANGE = 4.0  # m
HIT = 0.97  # a range below HIT * SCAN_RANGE is a surface, above it means "nothing in range"
# name, x forward of the rear axle (m), y left (m), yaw (deg)
RIG = (("front", 0.28, 0.0, 0.0), ("left", 0.13, 0.09, 90.0), ("right", 0.13, -0.09, -90.0), ("rear", -0.06, 0.0, 180.0))
_half = np.pi / 4 * (1 - 1 / VIEW_RAYS)
VIEW_ANGLES = np.linspace(_half, -_half, VIEW_RAYS)  # left to right
RAY_ORIGIN = np.repeat([[x, y] for _, x, y, _ in RIG], VIEW_RAYS, axis=0)  # (256, 2) car frame
RAY_ANGLE = np.concatenate([np.radians(yaw) + VIEW_ANGLES for *_, yaw in RIG])  # (256,) car frame


@dataclass
class Scan:
    t: float
    state: np.ndarray  # the car's (estimated) state when it was taken
    ranges: np.ndarray  # (256,) m, SCAN_RANGE = nothing in range


def to_world(xy: np.ndarray, state: np.ndarray) -> np.ndarray:
    c, s = np.cos(state[IH]), np.sin(state[IH])
    return np.stack([state[IX] + c * xy[..., 0] - s * xy[..., 1], state[IY] + s * xy[..., 0] + c * xy[..., 1]], -1)


def to_car(xy: np.ndarray, state: np.ndarray) -> np.ndarray:
    d = np.asarray(xy) - np.asarray(state)[:2]
    c, s = np.cos(state[IH]), np.sin(state[IH])
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def hit_points(scan: Scan) -> np.ndarray:
    """(M, 2) world points where the scan sees a surface."""
    ok = scan.ranges < HIT * SCAN_RANGE
    d = np.stack([np.cos(RAY_ANGLE), np.sin(RAY_ANGLE)], -1)
    return to_world((RAY_ORIGIN + scan.ranges[:, None] * d)[ok], scan.state)


def exact_ranges(room, state: np.ndarray) -> np.ndarray:
    """(256,) true distances from the car's pose in `room` (the sandbox's perfect sensor)."""
    out = []
    for k, (_, x, y, yaw) in enumerate(RIG):
        o = to_world(np.array([x, y]), state)
        out.append(room.raycast(o, state[IH] + np.radians(yaw) + VIEW_ANGLES, SCAN_RANGE))
    return np.concatenate(out)


def view_state(state: np.ndarray, k: int, mount_forward: float) -> np.ndarray:
    """The state a forward camera (mounted mount_forward ahead of the axle) would need to look out of rig camera k."""
    _, x, y, yaw = RIG[k]
    s = np.array(state, float)
    o, h = to_world(np.array([x, y]), s), s[IH] + np.radians(yaw)
    s[IX], s[IY], s[IH] = o[0] - mount_forward * np.cos(h), o[1] - mount_forward * np.sin(h), h
    return s


SCALE_ERROR_S, WAVES = 0.5, 12  # distances read from photos are wrong for ~0.5 s and ~15 deg at a time


def next_waves(waves: np.ndarray | None, dt: float, rng) -> np.ndarray:
    """(2, WAVES) random wave heights dt seconds later (None: a fresh draw)."""
    new = rng.normal(size=(2, WAVES))
    if waves is None:
        return new
    keep = np.exp(-dt / SCALE_ERROR_S)
    return keep * waves + np.sqrt(1 - keep**2) * new


def wave_error(waves: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """(R,) unit-variance error, smooth over the ray angles."""
    k = np.arange(1, WAVES + 1)[:, None] * angles
    return (waves[0] @ np.cos(k) + waves[1] @ np.sin(k)) / np.sqrt(WAVES)


class SurroundSensor:
    """Simulated rig on the car in `env`. mode "exact": true distances (+ noise_m); "probe": the dense probe reads the
    four rendered pictures (camera only). `images()` are the pictures, for the goal detector.
    scale_error: also be wrong by this fraction (one sigma), the way depth read from photos is: whole objects too near or
    too far, drifting over about SCALE_ERROR_S seconds, instead of independent noise on each ray (EXPERIMENTS #25)."""

    def __init__(self, env, cam_params, dense_probe=None, noise_m: float = 0.0, rng=None, scale_error: float = 0.0):
        from sandbox.env.camera import Camera

        self.env, self.probe, self.noise_m, self.scale_error = env, dense_probe, noise_m, scale_error
        self._waves, self._waves_t = None, 0.0
        self.rng = rng or np.random.default_rng(0)
        self.camera = Camera(env.room, cam_params)
        self._key, self._imgs = None, None

    def images(self) -> np.ndarray:
        key = (self.env.steps, id(self.env.room))
        if key != self._key:
            self.camera.set_room(self.env.room)
            s = self.env.car.state.to_array()
            self._imgs = np.stack([self.camera.render(view_state(s, k, self.camera.p.mount_forward))
                                   for k in range(len(RIG))])
            self._key = key
        return self._imgs

    def ranges(self) -> np.ndarray:
        if self.probe is not None:
            return np.clip(self.probe.ranges(self.images()).reshape(-1), 0.0, SCAN_RANGE)
        r = exact_ranges(self.env.room, self.env.car.state.to_array())
        if self.noise_m:
            hit = r < HIT * SCAN_RANGE
            r = np.where(hit, r + self.rng.normal(0, self.noise_m, len(r)), r)
        if self.scale_error:
            r = np.where(r < HIT * SCAN_RANGE, r * np.exp(self.scale_error * self._drift()), r)
        return np.clip(r, 0.0, SCAN_RANGE)

    def _drift(self) -> np.ndarray:
        dt = self.env.t - self._waves_t
        self._waves = next_waves(self._waves if dt >= 0 else None, dt, self.rng)  # dt < 0: a new episode
        self._waves_t = self.env.t
        return wave_error(self._waves, RAY_ANGLE)
