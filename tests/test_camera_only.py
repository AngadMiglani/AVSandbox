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


def test_brake_needs_the_rays_to_agree_when_confirm_is_on():
    """BUGS #19: in the held-out living room the realistic probe's front head read -0.01 m on open floor (truth 0.45 m,
    rays 1.4-3 m); the brake fired every step, the parked car saw the same frame forever and never moved."""
    car = CarParams()
    open_floor = FakeProbe(rays=np.full(N_RAYS, 2.0), front=-0.01)  # head says contact, rays say 2 m of floor
    old = SafetyFilter(NoMapRoom([0, 0]), car, BicycleDynamics(car), SafetyConfig(clearance_source="probe"),
                       probe=open_floor)
    assert old.filter(obs_at(), np.array([0.0, 0.7]))[1]["emergency_stop"]  # default unchanged
    cfg = SafetyConfig(clearance_source="probe", probe_confirm_rays_m=0.2)
    new = SafetyFilter(NoMapRoom([0, 0]), car, BicycleDynamics(car), cfg, probe=open_floor)
    a, info = new.filter(obs_at(), np.array([0.0, 0.7]))
    assert a[1] == 0.7 and not info["emergency_stop"]
    rays = np.full(N_RAYS, RAY_RANGE)
    rays[N_RAYS // 2] = 0.05  # a wall right at the camera: the rays agree, so it still brakes
    wall = SafetyFilter(NoMapRoom([0, 0]), car, BicycleDynamics(car), cfg, probe=FakeProbe(rays=rays, front=0.0))
    a, info = wall.filter(obs_at(), np.array([0.0, 0.7]))
    assert a[1] == 0.0 and info["emergency_stop"] and info["ray_clearance"] < 0.2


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


def test_object_goal_stops_short_instead_of_driving_into_the_object():
    # BUGS #13: an object goal gives only the object's center; driving onto it must not look better than stopping
    car = CarParams()
    sc = Scorer(NoMapRoom([3.0, 0.0]), car, CAMERA_ONLY)
    gd = lambda x: sc.score(Rollout(  # noqa: E731
        states=np.tile([[[x - 0.13, 0.0, 0.0, 0.0, 0.0]]], (1, 4, 1)), frames=None,
        extras=dict(clearance=np.full((1, 2), 0.4), frame_steps=np.array([1, 3]))),
        np.zeros((1, 4, 2)), Goal("red_backpack")).goal_dist[0, -1]
    assert gd(3.0) == 0.0 and gd(3.0 - 0.3) == 0.0  # anywhere inside the stand-off is "there"
    assert gd(3.0 - 1.0) == pytest.approx(1.0 - (car.length / 2 + CAMERA_ONLY.goal_standoff_m))


class OnesBackend:
    """Imagined frames are all ones; the current camera frame is all zeros."""
    fps = 10

    def generate(self, image, av_actions, seed=0):
        return np.ones((len(av_actions) + 1, 96, 160, 3), np.uint8)


class SeesOnlyInImagination(FakeProbe):
    def outputs(self, frames):
        f = np.asarray(frames)
        out = np.empty(f.shape[:-3] + (N_RAYS + 1,))
        out[...] = np.append(np.full(N_RAYS, RAY_RANGE), 0.5)
        imagined = f.reshape(f.shape[:-3] + (-1,)).max(axis=-1) > 0
        out[imagined, N_RAYS // 2] = 0.6  # a wall 0.6 m ahead of every *imagined* viewpoint
        return out


def test_imagination_with_rays_adds_what_the_imagined_views_see():
    from sandbox.dynamics.cosmos import CosmosDynamics

    probe, acts = SeesOnlyInImagination(), straight_and_left()
    now_only = ReactiveProbeDynamics(probe).predict(obs_at(), acts).extras["clearance"]
    imagined = CosmosDynamics(OnesBackend(), probe=probe, clearance_mode="rays").predict(obs_at(), acts)
    assert np.all(now_only == CLEAR_MAX)  # the current frame shows nothing
    assert imagined.extras["clearance"].shape == (2, 20)
    assert imagined.extras["clearance"].min() < CLEAR_MAX  # the imagined frames do


def test_imagine_top_k_sends_only_k_candidates_to_the_slow_model():
    from sandbox.planner.mpc import MPCConfig, MPCPlanner
    from sandbox.planner.sampler import SamplerConfig

    class Counting(ReactiveProbeDynamics):
        sizes = []

        def predict(self, obs, actions):
            self.sizes.append(len(actions))
            return super().predict(obs, actions)

    car = CarParams()
    slow = Counting(FakeProbe(), car)
    sc = Scorer(NoMapRoom([3.0, 0.0]), car, CAMERA_ONLY)
    cfg = MPCConfig(method="random", sampler=SamplerConfig(n_candidates=12, horizon=20), prefilter_k=3)
    plan = MPCPlanner(slow, sc, cfg, np.random.default_rng(0), prefilter_model=ReactiveProbeDynamics(FakeProbe(), car))
    res = plan.plan(obs_at(), Goal([3.0, 0.0]))
    assert slow.sizes == [3] and len(res.candidates) == 3 and 0 in res.sources  # the nominal is always kept
    Counting.sizes = []
    MPCPlanner(slow, sc, MPCConfig(method="random", sampler=SamplerConfig(n_candidates=12, horizon=20)),
               np.random.default_rng(0)).plan(obs_at(), Goal([3.0, 0.0]))
    assert slow.sizes == [12]  # default: every candidate is imagined


def test_current_frame_points_can_be_limited_to_the_near_future():
    # EXPERIMENTS #16: with now_horizon_s, what the car sees now only decides the first part of the plan
    from sandbox.dynamics.reactive import plan_clearance

    car = CarParams()
    path = np.zeros((20, 5))
    path[:, 0] = np.linspace(0.05, 2.0, 20)  # driving straight 2 m
    times = np.arange(1, 21) * 0.1
    wall_far = np.array([[2.3, 0.0]])  # seen now, reached only at the end of the plan
    nothing = np.empty((0, 2))
    full = plan_clearance(path, wall_far, nothing, car, times, None)
    short = plan_clearance(path, wall_far, nothing, car, times, 0.5)
    assert full.min() < 0.02  # original: the current frame decides the whole plan
    assert short.min() == CLEAR_MAX  # limited: beyond 0.5 s only imagination counts
    imagined = plan_clearance(path, wall_far, wall_far, car, times, 0.5)
    assert imagined.min() < 0.02  # if the imagined frames also show the wall, it still counts


def test_benchmark_statistics():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("cr", Path(__file__).resolve().parents[1] / "scripts/compare_runs.py")
    cr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cr)
    lo, hi = cr.wilson(25, 50)
    assert lo == pytest.approx(0.366, abs=0.002) and hi == pytest.approx(0.634, abs=0.002)
    assert cr.mcnemar_exact(0, 0) == 1.0
    assert cr.mcnemar_exact(10, 0) == pytest.approx(2 / 2**10)
    assert cr.mcnemar_exact(6, 4) == pytest.approx(0.754, abs=0.001)


def test_benchmark_tasks_have_one_red_target_and_a_valid_start():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("co", Path(__file__).resolve().parents[1] / "scripts/camera_only.py")
    co = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(co)
    car = CarParams()
    for seed in (100_000, 100_007):
        room = co.object_task_room(seed, car)
        reds = [o.name for o in room.objects if o.color == "red"]
        assert reds == ["red_backpack"] and room.goal.target == "red_backpack"
        assert not room.collides(np.array([*room.start, 0.0, 0.0]), car)
        assert co.object_task_room(seed, car).start == room.start  # reproducible
