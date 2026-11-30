"""Kinematic bicycle model for a 1/10-scale RC car.

State reference point is the center of the rear axle. Units: meters, radians, m/s.

The same vectorized step function (`bicycle_step`) is used by the environment
(N=1) and by the ground-truth dynamics model (N candidates), so there is a single
source of truth for the physics.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

# Layout of the state vector used everywhere (env, dynamics models, logs).
STATE_FIELDS = ("x", "y", "heading", "speed", "steer")
STATE_DIM = len(STATE_FIELDS)
IX, IY, IH, IV, IS = range(STATE_DIM)


@dataclass
class CarParams:
    wheelbase: float = 0.26
    length: float = 0.40
    width: float = 0.20
    rear_overhang: float = 0.07  # rear bumper is this far behind the rear axle
    max_steer: float = 0.5  # rad
    max_speed: float = 1.0  # m/s, forward speed at full throttle (indoor default)
    max_reverse_speed: float = 0.5
    max_accel: float = 2.0  # m/s^2
    max_decel: float = 3.0  # m/s^2
    tau_speed: float = 0.25  # s, first-order lag from throttle to speed
    tau_steer: float = 0.08  # s, first-order lag of the steering servo
    max_steer_rate: float = 4.0  # rad/s
    dt: float = 0.05  # 20 Hz
    delay_steps: int = 1  # actuation delay in control steps
    # Noise (std devs). Off by default in training sims; evaluation turns it on.
    action_noise: float = 0.0
    state_noise_pos: float = 0.0
    state_noise_heading: float = 0.0

    @property
    def body_center_offset(self) -> float:
        """Distance from rear axle forward to the geometric center of the body."""
        return self.length / 2 - self.rear_overhang


@dataclass
class CarState:
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed: float = 0.0
    steer: float = 0.0  # actual front-wheel angle (rad), lags the command

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.heading, self.speed, self.steer], dtype=np.float64)

    @classmethod
    def from_array(cls, a: np.ndarray) -> "CarState":
        a = np.asarray(a, dtype=np.float64)
        return cls(*(float(v) for v in a[:STATE_DIM]))


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def bicycle_step(states: np.ndarray, actions: np.ndarray, p: CarParams) -> np.ndarray:
    """Advance a batch of states by one control step.

    states:  (..., STATE_DIM)
    actions: (..., 2) = [steering, throttle] in [-1, 1]
    Returns new states with the same leading shape.
    """
    s = np.asarray(states, dtype=np.float64)
    a = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
    dt = p.dt
    x, y, h, v, d = (s[..., i] for i in range(STATE_DIM))

    # Steering servo: first-order lag plus rate limit.
    d_target = a[..., 0] * p.max_steer
    alpha_s = 1.0 - np.exp(-dt / p.tau_steer)
    dd = np.clip((d_target - d) * alpha_s, -p.max_steer_rate * dt, p.max_steer_rate * dt)
    d_new = np.clip(d + dd, -p.max_steer, p.max_steer)

    # ESC: throttle sets a target speed, approached with a lag and accel limits.
    thr = a[..., 1]
    v_target = np.where(thr >= 0, thr * p.max_speed, thr * p.max_reverse_speed)
    accel = (v_target - v) / p.tau_speed
    # Decelerating toward zero (braking) can use the stronger limit.
    braking = np.sign(accel) != np.sign(v)
    lim = np.where(braking & (np.abs(v) > 1e-6), p.max_decel, p.max_accel)
    accel = np.clip(accel, -lim, lim)
    v_new = v + accel * dt

    # Kinematic bicycle about the rear axle (semi-implicit: use average speed).
    v_mid = 0.5 * (v + v_new)
    h_mid = h + 0.5 * v_mid / p.wheelbase * np.tan(d_new) * dt
    x_new = x + v_mid * np.cos(h_mid) * dt
    y_new = y + v_mid * np.sin(h_mid) * dt
    h_new = wrap_angle(h + v_mid / p.wheelbase * np.tan(d_new) * dt)

    return np.stack([x_new, y_new, h_new, v_new, d_new], axis=-1)


def rollout_states(state0: np.ndarray, actions: np.ndarray, p: CarParams) -> np.ndarray:
    """Roll out action sequences from one or many initial states.

    state0:  (STATE_DIM,) or (N, STATE_DIM)
    actions: (N, H, 2)
    Returns (N, H, STATE_DIM): the state *after* each action.
    """
    actions = np.asarray(actions, dtype=np.float64)
    n, horizon, _ = actions.shape
    s = np.broadcast_to(np.asarray(state0, dtype=np.float64), (n, STATE_DIM)).copy()
    out = np.empty((n, horizon, STATE_DIM))
    for k in range(horizon):
        s = bicycle_step(s, actions[:, k], p)
        out[:, k] = s
    return out


def car_footprint(state: np.ndarray, p: CarParams) -> np.ndarray:
    """Corners (4, 2) of the car body rectangle, counter-clockwise, in world frame."""
    x, y, h = state[IX], state[IY], state[IH]
    c, s = np.cos(h), np.sin(h)
    cx = x + p.body_center_offset * c
    cy = y + p.body_center_offset * s
    hl, hw = p.length / 2, p.width / 2
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([cx, cy])


def car_discs(states: np.ndarray, p: CarParams, n_discs: int = 3) -> tuple[np.ndarray, float]:
    """Cover the car body with `n_discs` equal discs (for fast batched distance checks).

    states: (..., STATE_DIM). Returns centers (..., n_discs, 2) and the disc radius.
    The discs fully contain the body rectangle (slightly conservative at corners).
    """
    seg = p.length / n_discs
    radius = float(np.hypot(seg / 2, p.width / 2))
    offsets = -p.rear_overhang + seg * (np.arange(n_discs) + 0.5)  # along heading from rear axle
    h = states[..., IH][..., None]
    cx = states[..., IX][..., None] + offsets * np.cos(h)
    cy = states[..., IY][..., None] + offsets * np.sin(h)
    return np.stack([cx, cy], axis=-1), radius


@dataclass
class Car:
    """Stateful car used by the environment: adds actuation delay and noise."""

    params: CarParams = field(default_factory=CarParams)
    state: CarState = field(default_factory=CarState)
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    def __post_init__(self):
        self._queue: deque = deque()
        self.reset(self.state)

    def reset(self, state: CarState):
        self.state = CarState(**vars(state))
        self._queue = deque([np.zeros(2)] * self.params.delay_steps)
        self.applied: deque = deque([np.zeros(2)] * 8, maxlen=8)  # commands that took effect (pre-noise)

    def step(self, action: np.ndarray) -> CarState:
        p = self.params
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self._queue.append(a)
        applied = self._queue.popleft()
        self.applied.append(applied.copy())
        if p.action_noise > 0:
            applied = np.clip(applied + self.rng.normal(0, p.action_noise, 2), -1, 1)
        s = bicycle_step(self.state.to_array(), applied, p)
        if p.state_noise_pos > 0 or p.state_noise_heading > 0:
            s[IX] += self.rng.normal(0, p.state_noise_pos)
            s[IY] += self.rng.normal(0, p.state_noise_pos)
            s[IH] = wrap_angle(s[IH] + self.rng.normal(0, p.state_noise_heading))
        self.state = CarState.from_array(s)
        return self.state

    @property
    def pending_actions(self) -> np.ndarray:
        """Commands sent but not yet applied (for models that account for delay)."""
        return np.array(list(self._queue)).reshape(-1, 2)
