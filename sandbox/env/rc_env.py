"""Gymnasium environment wrapping car + room + camera."""

from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sandbox.dynamics.base import Observation
from sandbox.env.camera import Camera, CameraParams
from sandbox.env.car import IH, STATE_DIM, Car, CarParams, CarState
from sandbox.env.room import Room, load_room, random_room
from sandbox.goals.geometry import body_centers, goal_distance
from sandbox.goals.schema import Goal


class RCCarEnv(gym.Env):
    """RC car in a room.

    Action: [steering, throttle] in [-1, 1].
    Gym observation (dict):
      state     (5,)  x, y, heading, speed, steer
      goal_rel  (3,)  goal point in the car frame (forward, left) and distance to goal
      image     (H, W, 3) uint8 first-person frame (only if use_camera)
    The planner uses `env.observation()` (an `Observation`) instead.

    reset(options=...) accepts: room (name | Room | "random"), goal (Goal), start (x, y, heading).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, room: str | Room = "corridor", car_params: CarParams | None = None,
                 camera_params: CameraParams | None = None, use_camera: bool = True, max_steps: int = 600,
                 terminate_on_collision: bool = True, render_mode: str | None = None):
        self.car_params = car_params or CarParams()
        self.camera_params = camera_params or CameraParams()
        self.use_camera = use_camera
        self.max_steps = max_steps
        self.terminate_on_collision = terminate_on_collision
        self.render_mode = render_mode
        self._room_spec = room
        self.room: Room = room if isinstance(room, Room) else (
            random_room(np.random.default_rng(0)) if room == "random" else load_room(room))
        self.car = Car(self.car_params)
        self.camera = Camera(self.room, self.camera_params) if use_camera else None
        self.goal: Goal | None = self.room.goal

        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        obs_spaces = {
            "state": spaces.Box(-np.inf, np.inf, (STATE_DIM,), np.float32),
            "goal_rel": spaces.Box(-np.inf, np.inf, (3,), np.float32),
        }
        if use_camera:
            cp = self.camera_params
            obs_spaces["image"] = spaces.Box(0, 255, (cp.height, cp.width, 3), np.uint8)
        self.observation_space = spaces.Dict(obs_spaces)

        self.t = 0.0
        self.steps = 0
        self.trail: list[np.ndarray] = []
        self.n_collisions = 0
        self._last_image: np.ndarray | None = None

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        room = options.get("room")
        if room is not None or self._room_spec == "random":
            if room is None or room == "random":
                room = random_room(self.np_random, self.car_params)
            elif isinstance(room, str):
                room = load_room(room)
            self.set_room(room)
        self.goal = options.get("goal", self.room.goal)
        start = options.get("start", self.room.start)
        self.car.rng = self.np_random
        self.car.reset(CarState(*start))
        self.t, self.steps, self.n_collisions = 0.0, 0, 0
        self._advance_movers()
        self.trail = [self.car.state.to_array()]
        self._prev_goal_dist = self.goal_dist()
        return self._gym_obs(), self._info(collided=[])

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        prev = self.car.state
        prev_queue = list(self.car._queue)
        new = self.car.step(action)
        self.t += self.car_params.dt
        self.steps += 1
        self._advance_movers()

        hit = self.room.collisions(new, self.car_params)
        self.last_hit_speed = float(new.speed) if hit else None  # ~0: a moving obstacle ran into a stopped car
        if hit:
            self.n_collisions += 1
            if not self.terminate_on_collision:
                # Bump: stay at the last free pose, stopped.
                self.car.state = replace(prev, speed=0.0)
                self.car._queue.clear()
                self.car._queue.extend(np.zeros(2) for _ in prev_queue)
        self.trail.append(self.car.state.to_array())

        dist = self.goal_dist()
        reached = self.goal_reached(dist)
        terminated = bool(reached or (hit and self.terminate_on_collision))
        truncated = self.steps >= self.max_steps

        reward = 0.0
        if dist is not None:
            reward += 2.0 * (self._prev_goal_dist - dist)
            self._prev_goal_dist = dist
        reward -= 0.01
        if hit:
            reward -= 10.0
        if reached:
            reward += 10.0
        return self._gym_obs(), reward, terminated, truncated, self._info(collided=hit, reached=reached)

    def render(self):
        from sandbox.viz.topdown import TopDownRenderer

        if not hasattr(self, "_td") or self._td.room is not self.room:
            self._td = TopDownRenderer(self.room)
        goal = self.goal_point()
        return self._td.render(self.car.state, self.car_params, np.array(self.trail), goal)

    # ------------------------------------------------------------------ helpers
    def _advance_movers(self):
        """Moving obstacles (EXPERIMENTS #17): put them where they are at the env's time; refresh the camera."""
        if hasattr(self.room, "set_time"):
            self.room.set_time(self.t)
            if self.camera is not None and hasattr(self.camera, "set_room") and getattr(self.camera, "room", None) is self.room:
                self.camera.set_room(self.room)

    def set_room(self, room: Room):
        self.room = room
        if self.camera is not None:
            self.camera.set_room(room)

    def set_goal(self, goal: Goal | None):
        self.goal = goal
        self._prev_goal_dist = self.goal_dist()

    def goal_point(self) -> np.ndarray | None:
        return None if self.goal is None else self.room.goal_point(self.goal)

    def goal_dist(self) -> float | None:
        if self.goal is None:
            return None
        return float(goal_distance(self.car.state.to_array(), self.goal, self.room, self.car_params))

    def goal_reached(self, dist: float | None = None) -> bool:
        dist = self.goal_dist() if dist is None else dist
        if dist is None or dist > self.goal.tolerance_m:
            return False
        return not self.goal.stop_at_goal or abs(self.car.state.speed) < 0.15

    def image(self) -> np.ndarray | None:
        if self.camera is None:
            return None
        self._last_image = self.camera.render(self.car.state)
        return self._last_image

    def observation(self) -> Observation:
        """What a planner / dynamics model sees."""
        img = self._last_image if self._last_image is not None else self.image()
        return Observation(state=CarState(**vars(self.car.state)), image=img, t=self.t,
                           action_history=np.array(self.car.applied))

    def _goal_rel(self) -> np.ndarray:
        g = self.goal_point()
        if g is None:
            return np.zeros(3, np.float32)
        s = self.car.state.to_array()
        c = body_centers(s, self.car_params)
        d = g - c
        h = s[IH]
        fwd = d[0] * np.cos(h) + d[1] * np.sin(h)
        left = -d[0] * np.sin(h) + d[1] * np.cos(h)
        return np.array([fwd, left, self.goal_dist()], np.float32)

    def _gym_obs(self) -> dict:
        self._last_image = None
        obs = {"state": self.car.state.to_array().astype(np.float32), "goal_rel": self._goal_rel()}
        if self.use_camera:
            obs["image"] = self.image()
        return obs

    def _info(self, collided, reached: bool = False) -> dict:
        return {"t": self.t, "collided": bool(collided), "collision_objects": list(collided),
                "reached": bool(reached), "goal_dist": self.goal_dist(), "n_collisions": self.n_collisions}
