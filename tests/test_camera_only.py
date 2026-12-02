"""Camera-only driving (EXPERIMENTS #9): no floor plan reaches the decision."""

import numpy as np
import pytest

from sandbox.dynamics.base import Observation, Rollout
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.dynamics.reactive import ReactiveProbeDynamics
from sandbox.env.car import CarParams, CarState
from sandbox.goals.schema import Goal
from sandbox.planner.safety import SafetyConfig, SafetyFilter
from sandbox.planner.scorer import Scorer, ScoreWeights
from sandbox.probe import CLEAR_MAX, N_RAYS, RAY_RANGE

CAMERA_ONLY = ScoreWeights(collision_source="probe", goal_source="euclidean")


class NoMapRoom:
    """Only the destination's coordinates are available; touching the floor plan fails the test."""

    def __init__(self, goal_xy):
        self.goal_xy = np.asarray(goal_xy, float)

    def goal_point(self, goal=None):
        return self.goal_xy

    def sdf(self, *_):
        raise AssertionError("the map was used")


class FakeProbe:
    def __init__(self, rays=None, front=0.5):
        self.rays = np.full(N_RAYS, RAY_RANGE) if rays is None else np.asarray(rays, float)
        self.front = front

    def outputs(self, frames):
        lead = np.asarray(frames).shape[:-3]
        return np.broadcast_to(np.append(self.rays, self.front), lead + (N_RAYS + 1,)).copy()

    def __call__(self, frames):
        return self.outputs(frames)[..., N_RAYS]


def obs_at(x=0.0, y=0.0, h=0.0, v=0.5):
    return Observation(state=CarState(x=x, y=y, heading=h, speed=v), image=np.zeros((96, 160, 3), np.uint8),
                       t=0.0, action_history=np.zeros((1, 2)))


def straight_and_left(H=40):
    a = np.zeros((2, H, 2))
    a[:, :, 1] = 0.6
    a[1, :, 0] = 1.0  # candidate 1 turns hard left
    return a


def test_camera_only_scoring_never_touches_the_map():
    car = CarParams()
    obs = obs_at()
    acts = straight_and_left()
    path = BicycleDynamics(car).predict(obs, acts).states
    steps = np.arange(1, 40, 2)
    clear = np.full((2, len(steps)), 0.4)
    clear[0, 10:] = -0.01  # the straight candidate is imagined to hit something
    rollout = Rollout(states=path, frames=None, extras=dict(clearance=clear, frame_steps=steps))
    res = Scorer(NoMapRoom([3.0, 0.0]), car, CAMERA_ONLY).score(rollout, acts, Goal([3.0, 0.0]))
    assert res.collides.tolist() == [True, False]
    assert res.total[1] < res.total[0]


def test_euclidean_goal_prefers_heading_toward_the_destination():
    car = CarParams()
    obs = obs_at()
    acts = straight_and_left()
    path = BicycleDynamics(car).predict(obs, acts).states
    steps = np.arange(1, 40, 2)
    rollout = Rollout(states=path, frames=None, extras=dict(clearance=np.full((2, len(steps)), 0.4), frame_steps=steps))
    res = Scorer(NoMapRoom([3.0, 0.0]), car, CAMERA_ONLY).score(rollout, acts, Goal([3.0, 0.0]))
    assert res.terms["goal"][0] < res.terms["goal"][1]  # straight at a goal dead ahead


def test_probe_safety_brakes_forward_only_and_ignores_the_map():
    car = CarParams()
    near = SafetyFilter(NoMapRoom([0, 0]), car, BicycleDynamics(car), SafetyConfig(clearance_source="probe"),
                        probe=FakeProbe(front=0.01))
    a, info = near.filter(obs_at(), np.array([0.2, 0.7]))
    assert a[1] == 0.0 and info["emergency_stop"]
    near.reset()
    a, info = near.filter(obs_at(), np.array([0.0, -0.5]))  # reversing away is allowed
    assert a[1] == -0.5 and not info["emergency_stop"]
    clear = SafetyFilter(NoMapRoom([0, 0]), car, BicycleDynamics(car), SafetyConfig(clearance_source="probe"),
                         probe=FakeProbe(front=0.3))
    a, info = clear.filter(obs_at(), np.array([0.0, 0.7]))
    assert a[1] == 0.7 and not info["emergency_stop"]


def test_reactive_model_sees_only_what_is_in_front_now():
    rays = np.full(N_RAYS, RAY_RANGE)
    rays[N_RAYS // 2] = 0.6  # the center ray hits a wall 0.6 m ahead of the camera
    model = ReactiveProbeDynamics(FakeProbe(rays))
    roll = model.predict(obs_at(), straight_and_left())
    pts = roll.extras["obstacle_points"]
    assert pts.shape == (1, 2) and pts[0] == pytest.approx([0.28 + 0.6, 0.0])
    c = roll.extras["clearance"]
    assert c.shape == (2, 20)
    assert c[0].min() < 0.0 < c[1].min()  # driving straight reaches the wall; turning left misses it
    empty = ReactiveProbeDynamics(FakeProbe()).predict(obs_at(), straight_and_left())
    assert np.all(empty.extras["clearance"] == CLEAR_MAX)  # nothing seen = nothing known
