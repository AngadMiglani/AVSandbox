"""EXPERIMENTS #11: find an object with the camera, own odometry and own map; no floor plan, coordinates or GPS."""

import numpy as np
import pytest

from sandbox.dynamics.base import Observation
from sandbox.dynamics.cosmos import COSMOS_CAMERA
from sandbox.env.car import CarParams, CarState, rollout_states, wrap_angle
from sandbox.env.rc_env import RCCarEnv
from sandbox.perception.detector import ColorDetector, locate
from sandbox.perception.occupancy import OccupancyGrid
from sandbox.perception.odometry import DeadReckoning, SensorNoise, WheelGyroSensors


def to_start_frame(xy, start):
    v = np.asarray(xy, float) - start[:2]
    c, s = np.cos(-start[2]), np.sin(-start[2])
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def test_dead_reckoning_tracks_the_true_path_from_its_own_start_frame():
    car = CarParams()
    start = np.array([2.0, 1.0, 0.7, 0.0, 0.0])
    acts = np.tile([[0.6, 0.7]], (1, 100, 1))  # 5 s of a left arc
    states = rollout_states(start, acts, car)[0]
    sensors = WheelGyroSensors(car, SensorNoise(0, 0, 0, 0))
    odom = DeadReckoning(car)
    sensors.reset(CarState.from_array(start))
    for k, s in enumerate(states):
        odom.update(*sensors.read(CarState.from_array(s)), applied_steer_cmd=acts[0, k, 0])
    end = states[-1]
    assert odom.pose[:2] == pytest.approx(to_start_frame(end[:2], start), abs=0.01)
    assert wrap_angle(odom.pose[2] - (end[2] - start[2])) == pytest.approx(0.0, abs=1e-6)
    assert odom.steer == pytest.approx(end[4], abs=1e-6)  # servo model on its own commands


def test_ground_plane_locates_the_backpack_from_its_box():
    env = RCCarEnv("living_room", car_params=CarParams(), camera_params=COSMOS_CAMERA)
    env.reset(seed=0)
    env.car.state = CarState(4.0, 3.6, np.arctan2(0.6, 1.2))
    det = ColorDetector("red")(env.image())
    assert len(det) == 1
    p = locate(det[0], env.car.state, COSMOS_CAMERA)
    bp = np.array(env.room.object("red_backpack").center)
    near_surface = bp - 0.17 * (bp - env.car.state.to_array()[:2]) / np.linalg.norm(bp - env.car.state.to_array()[:2])
    assert np.linalg.norm(p - near_surface) < 0.08


def test_color_detector_sees_nothing_when_the_object_is_out_of_view():
    env = RCCarEnv("living_room", car_params=CarParams(), camera_params=COSMOS_CAMERA)
    env.reset(seed=0)
    env.car.state = CarState(2.0, 1.0, -np.pi / 2 + 0.3)
    assert ColorDetector("red")(env.image()) == []


def test_own_map_marks_free_hit_and_unknown_and_paths_go_around_walls():
    g = OccupancyGrid(size_m=8.0, res=0.1)
    g.integrate_rays([0, 0], [0.0], [2.0], [True], max_range=3.0)
    assert g.free[tuple(g.cell([1.0, 0.0]))] and g.occupied[tuple(g.cell([2.0, 0.0]))]
    assert g.unknown[tuple(g.cell([0.0, 2.0]))]
    # a known wall at x = 1 from y = -1 to 1.5: the path to (2, 0) must go around its nearer end (y = -1)
    g = OccupancyGrid(size_m=8.0, res=0.1)
    for _ in range(3):
        for y in np.arange(-1.0, 1.5, 0.05):
            g.integrate_rays([0.5, y], [0.0], [0.5], [True], max_range=3.0)
    d = g.distance_field([2.0, 0.0], inflate_m=0.1)
    assert d[tuple(g.cell([0.0, 0.0]))] > 3.0  # longer than the 2 m straight line through the wall
    wp = g.waypoint([0.0, 0.0], [2.0, 0.0], lookahead_m=0.8)
    assert wp[1] < -0.2  # heads down toward the wall's nearer end, not straight into it


def test_frontiers_are_at_the_edge_of_what_was_seen():
    g = OccupancyGrid(size_m=8.0, res=0.1)
    g.integrate_wedge([0, 0], 0.0, np.radians(90), np.full(9, 3.0), 3.0, 0.97, trust_m=2.0)
    fronts = g.frontiers()
    assert fronts
    assert all(1.3 < np.linalg.norm(p) < 2.3 for p, _ in fronts)


class NoMap:
    """goal_point on a coordinate goal just echoes the waypoint the car computed itself; anything else is the map."""

    def goal_point(self, goal):
        if isinstance(goal.target, str):
            raise AssertionError("the planner looked up the object's true position")
        return np.asarray(goal.target, float)

    def __getattr__(self, name):
        raise AssertionError(f"the planner touched the floor plan ({name})")


def test_object_seeking_agent_never_uses_the_map_or_the_goal_coordinates():
    from sandbox.dynamics.bicycle import BicycleDynamics
    from sandbox.dynamics.reactive import ReactiveProbeDynamics
    from sandbox.planner.explore import ObjectSeekingAgent
    from sandbox.planner.mpc import MPCConfig
    from sandbox.planner.runner import Agent, run_episode
    from sandbox.planner.safety import SafetyConfig
    from sandbox.planner.sampler import SamplerConfig
    from sandbox.planner.scorer import ScoreWeights
    from tests.test_camera_only import FakeProbe

    car, probe = CarParams(), FakeProbe(front=0.4)
    env = RCCarEnv("living_room", car_params=car, camera_params=COSMOS_CAMERA, max_steps=40)
    inner = Agent(env, ReactiveProbeDynamics(probe, car),
                  MPCConfig(method="random", delay_steps=1, sampler=SamplerConfig(n_candidates=12, horizon=20)),
                  ScoreWeights(collision_source="probe", goal_source="euclidean"), SafetyConfig(clearance_source="probe"),
                  rng=np.random.default_rng(0), replan_every=10, safety_model=BicycleDynamics(car), safety_probe=probe)
    agent = ObjectSeekingAgent(inner, probe, ColorDetector("red"), "red object", car, COSMOS_CAMERA)
    inner.scorer.room = NoMap()  # the planner's only handles on the floor plan
    inner.safety.room = NoMap()
    r = run_episode(env, agent, seed=0)
    assert r.steps == 40 and agent.k == 40
    assert np.linalg.norm(agent.odom.pose[:2]) > 0.05  # it moved, and knows it did, in its own frame


def test_object_goal_rooms_all_have_the_backpack_and_an_object_goal():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("camera_only", Path(__file__).parents[1] / "scripts/camera_only.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ["corridor", "dead_end", "doorway"]:
        room = mod.object_goal_room(name)
        assert room.goal.target == "red_backpack"
        room.object("red_backpack")


def _own_map_setup():
    from types import SimpleNamespace

    from sandbox.dynamics.reactive import ReactiveProbeDynamics
    from sandbox.planner.explore import OwnMapClearance
    from tests.test_camera_only import FakeProbe

    car = CarParams()
    grid = OccupancyGrid(size_m=8.0, res=0.05)
    from sandbox.planner.explore import ExploreConfig

    agent = SimpleNamespace(grid=grid, car=car, _fields=None, cfg=ExploreConfig())
    model = OwnMapClearance(ReactiveProbeDynamics(FakeProbe(), car), agent)  # the camera sees nothing ahead
    acts = np.zeros((2, 40, 2))
    acts[0, :, 1] = 0.6  # forward
    acts[1, :, 1] = -0.6  # reverse
    obs = Observation(state=CarState(0.0, 0.0, 0.0), image=np.zeros((96, 160, 3), np.uint8), t=0.0,
                      action_history=np.zeros((1, 2)))
    from sandbox.env.car import car_discs

    grid.mark_driven(*car_discs(np.zeros(5), car))  # the agent marks where the car is every step
    return grid, agent, model, acts, obs


def test_reversing_into_an_obstacle_seen_earlier_is_a_collision():
    # BUGS #17 (living room replay): facing away from the table it had seen, the car backed into it
    grid, agent, model, acts, obs = _own_map_setup()
    grid.integrate_wedge([0.28, 0.0], 0.0, np.radians(90), np.full(9, 3.0), 3.0, 0.97, trust_m=2.2)  # seen ahead
    for y in np.arange(-0.4, 0.41, 0.05):  # it saw a table edge 0.6 m behind it, and the floor in between
        grid.integrate_rays([0.2, y], [np.pi], [0.8], [True], max_range=3.0)
        grid.integrate_rays([0.2, y], [np.pi], [0.8], [True], max_range=3.0)
    c = model.predict(obs, acts).extras["clearance"]
    assert c[1].min() < 0.02 < c[0].min()  # reverse hits the remembered table; forward is clear


def test_reversing_only_into_space_seen_or_driven_over():
    from sandbox.env.car import car_discs

    grid, agent, model, acts, obs = _own_map_setup()
    grid.integrate_wedge([0.28, 0.0], 0.0, np.radians(90), np.full(9, 3.0), 3.0, 0.97, trust_m=2.2)
    blind = model.predict(obs, acts).extras["clearance"]
    assert blind[1].min() < 0.02 < blind[0].min()  # never looked behind: reversing is blind, so not allowed
    for x in np.arange(-1.5, 0.01, 0.05):  # it drove here earlier
        centers, r = car_discs(np.array([x, 0.0, 0.0, 0.0, 0.0]), agent.car)
        grid.mark_driven(centers, r)
    agent._fields = None
    driven = model.predict(obs, acts).extras["clearance"]
    assert driven[1].min() > 0.02  # backing up along its own track is fine


def test_turning_never_sweeps_the_body_through_unseen_space():
    # BUGS #17 (hallway): turning right around a crate it never looked at, the rear corner swung into it
    from sandbox.dynamics.reactive import ReactiveProbeDynamics
    from sandbox.planner.explore import ExploreConfig, OwnMapClearance
    from tests.test_camera_only import FakeProbe

    grid, agent, _, _, obs = _own_map_setup()
    grid.integrate_wedge([0.28, 0.0], 0.0, np.radians(90), np.full(9, 3.0), 3.0, 0.97, trust_m=2.2)  # seen ahead only
    acts = np.zeros((2, 40, 2))
    acts[:, :, 1] = 0.6
    acts[1, :, 0] = -1.0  # hard right: the car's body leaves the camera's wedge
    for mode, hard_right_ok in [("reverse", True), ("always", False)]:
        agent.cfg, agent._fields = ExploreConfig(blind_check=mode), None
        c = OwnMapClearance(ReactiveProbeDynamics(FakeProbe(), agent.car), agent).predict(obs, acts).extras["clearance"]
        assert c[0].min() > 0.02  # straight ahead, into what the camera saw: fine either way
        assert (c[1].min() > 0.02) == hard_right_ok


def test_map_forgets_a_ball_that_rolled_over_empty_floor_but_keeps_walls():
    """EXPERIMENTS #19: the car's map remembered each ball as a wall where it last saw it (#17: map off lifted
    success 16 -> 21%). An obstacle on floor confidently seen empty moments ago is a moving thing: short-lived.
    An obstacle on floor never seen empty (a wall, furniture) stays, so memory behind the car still works."""
    from sandbox.perception.occupancy import OccupancyGrid

    def look(grid, t, ranges):  # 9 rays straight ahead from the origin, 30 deg wide
        ang = np.radians(np.linspace(15, -15, 9))
        r = np.asarray(ranges, float)
        grid.integrate_rays(np.zeros(2), ang, r, r < 2.9, 3.0, t=t)

    for ttl, ball_kept_later in [(1.0, False), (None, True)]:
        g = OccupancyGrid(8.0, dynamic_ttl_s=ttl)
        for k in range(5):  # floor ahead empty up to a wall at 2 m, seen several times
            look(g, 0.1 * k, [2.0] * 9)
        wall, ball = g.cell([2.0, 0.0]), g.cell([1.0, 0.0])
        assert g.occupied[tuple(wall)] and g.free[tuple(ball)]
        for k in range(4):  # a ball rolls into the middle ray at 1 m and is seen there for a few frames
            look(g, 0.6 + 0.1 * k, [2.0] * 4 + [1.0] + [2.0] * 4)
        assert g.occupied[tuple(ball)]  # it counts as an obstacle while it is there
        g.t = 5.0  # long after (out of view meanwhile)
        assert g.occupied[tuple(ball)] == ball_kept_later
        assert g.occupied[tuple(wall)]  # the wall is remembered either way
