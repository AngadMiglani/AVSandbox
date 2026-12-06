"""The car's own position, *calculated* from its own sensors, never handed over by the sim (EXPERIMENTS #11).

WheelGyroSensors is the simulated hardware: a wheel encoder (speed, with a per-episode scale error and noise) and a
gyro (yaw rate, with a per-episode bias and noise). It is the only code that looks at the true state, the way a real
encoder looks at the real wheel. DeadReckoning integrates those readings starting from (0, 0, 0) = wherever the car
was switched on, so everything built on it (the map, the goal's location) lives in that start frame, not the room's.
It drifts, like a real car's odometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sandbox.env.car import IH, IS, IV, CarParams, CarState, bicycle_step, wrap_angle


@dataclass
class SensorNoise:
    speed_scale: float = 0.03  # std of the per-episode encoder scale error (tire size, slip)
    speed_std: float = 0.02  # m/s, per reading
    gyro_bias: float = 0.01  # rad/s, std of the per-episode bias
    gyro_std: float = 0.02  # rad/s, per reading


class WheelGyroSensors:
    """Simulated wheel encoder + gyro. read() returns (speed m/s, yaw rate rad/s) for the last control step."""

    def __init__(self, car: CarParams, noise: SensorNoise | None = None, seed: int = 0):
        self.car, self.noise = car, noise or SensorNoise()
        self.rng = np.random.default_rng(seed)
        self._prev_heading = None

    def reset(self, true_state: CarState):
        n = self.noise
        self.scale = 1.0 + self.rng.normal(0.0, n.speed_scale)
        self.bias = self.rng.normal(0.0, n.gyro_bias)
        self._prev_heading = true_state.heading

    def read(self, true_state: CarState) -> tuple[float, float]:
        if self._prev_heading is None:
            self.reset(true_state)
        n = self.noise
        yaw_rate = wrap_angle(true_state.heading - self._prev_heading) / self.car.dt
        self._prev_heading = true_state.heading
        speed = true_state.speed * self.scale + self.rng.normal(0.0, n.speed_std)
        return float(speed), float(yaw_rate + self.bias + self.rng.normal(0.0, n.gyro_std))


class DeadReckoning:
    """Integrates wheel speed + yaw rate into (x, y, heading) in the car's start frame.

    Steering angle (needed by the path model) is estimated from the commands the car itself applied, run through the
    servo model (a calibration of the car, not a sim readout)."""

    def __init__(self, car: CarParams):
        self.car = car
        self.reset()

    def reset(self):
        self.pose = np.zeros(3)
        self.speed = 0.0
        self.steer = 0.0

    def update(self, speed: float, yaw_rate: float, applied_steer_cmd: float = 0.0):
        dt = self.car.dt
        v_mid = 0.5 * (self.speed + speed)
        h_mid = self.pose[2] + 0.5 * yaw_rate * dt
        self.pose[0] += v_mid * np.cos(h_mid) * dt
        self.pose[1] += v_mid * np.sin(h_mid) * dt
        self.pose[2] = wrap_angle(self.pose[2] + yaw_rate * dt)
        self.speed = float(speed)
        servo = bicycle_step(np.array([0.0, 0.0, 0.0, 0.0, self.steer]), np.array([applied_steer_cmd, 0.0]), self.car)
        self.steer = float(servo[IS])

    def state(self) -> CarState:
        s = np.zeros(5)
        s[:3], s[IV], s[IS] = self.pose, self.speed, self.steer
        return CarState.from_array(s)

    @property
    def heading(self) -> float:
        return float(self.pose[IH])
