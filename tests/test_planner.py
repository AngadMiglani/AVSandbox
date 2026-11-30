import numpy as np
import pytest

from sandbox.dynamics.base import Observation
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.env.car import CarParams, CarState
from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import load_room
from sandbox.goals.schema import Goal
from sandbox.planner.costmap import GoalField
from sandbox.planner.costmap import snap_goal as snap_goal_fn
from sandbox.planner.mpc import MPCConfig
from sandbox.planner.runner import Agent, run_episode
from sandbox.planner.safety import SafetyFilter
from sandbox.planner.sampler import PRIMITIVES, CandidateSampler, SamplerConfig
from sandbox.planner.scorer import Scorer

CAR = CarParams()


def test_sampler_shapes_and_sources():
    s = CandidateSampler(SamplerConfig(n_candidates=64, horizon=40), np.random.default_rng(0))
    a, src = s.sample(None)
    assert a.shape == (64, 40, 2) and src.shape == (64,)
    assert a.min() >= -1 and a.max() <= 1
    assert (src == 3).sum() == len(PRIMITIVES) and (src == 0).sum() == 1
    nominal = np.full((40, 2), 0.3)
    a, src = s.sample(nominal)
    np.testing.assert_allclose(a[0], nominal)


def test_geodesic_field_avoids_dead_end():
    room = load_room("dead_end")
    f = GoalField(room, room.goal, CAR)
    inside_trap, around = np.array([4.2, 2.5]), np.array([4.2, 4.4])
    # the trap is closer in a straight line but much farther to actually drive
    assert np.linalg.norm(inside_trap - room.goal_point()) < np.linalg.norm(around - room.goal_point())
    assert f(inside_trap) > f(around) + 2.0
    assert f(room.goal_point()) < 0.05


def test_scorer_prefers_safe_progress():
    room = load_room("corridor")
    scorer = Scorer(room, CAR)
    model = BicycleDynamics(CAR)
    obs = Observation(CarState(0.4, 0.8, 0.0), None, 0.0)
    H = 40
    toward = np.tile([0.0, 0.5], (H, 1))
    stay = np.tile([0.0, 0.0], (H, 1))  # safe but no progress
    into_wall = np.tile([1.0, 0.8], (H, 1))  # hard left into the north wall
    acts = np.stack([toward, stay, into_wall])
    sc = scorer.score(model.predict(obs, acts), acts, room.goal)
    assert list(sc.collides) == [False, False, True]
    assert sc.total[0] < sc.total[1] < sc.total[2]
    assert set(sc.terms) == {"collision", "goal", "heading", "proximity", "smoothness", "speed"}


def test_safety_filter_emergency_stop():
    room = load_room("corridor")
    sf = SafetyFilter(room, CAR, BicycleDynamics(CAR))
    # driving at the brown box (x 2.25-2.75, y 0-0.7) at speed, nose 5 cm away
    s = CarState(2.25 - 0.33 - 0.05, 0.35, 0.0, speed=0.8)
    a, info = sf.filter(Observation(s, None, 0.0), np.array([0.0, 1.0]))
    assert info["emergency_stop"] and a[1] == 0.0
    sf.reset()
    a, info = sf.filter(Observation(CarState(2.25 - 0.33 - 0.05, 0.35, 0.0), None, 0.0), np.array([0.0, -0.5]))
    assert not info["emergency_stop"] and a[1] == -0.5  # backing away is allowed


def test_delay_compensation_predicts_true_future():
    car = CarParams(delay_steps=1)
    env = RCCarEnv("living_room", car_params=car, use_camera=False)
    env.reset(seed=0)
    agent = Agent(env, BicycleDynamics(car), rng=np.random.default_rng(0))
    for _ in range(5):  # get some in-flight command
        a, _, _ = agent.act(env, env.goal)
        env.step(a)
    obs = env.observation()
    cands = np.random.default_rng(1).uniform(-1, 1, (2, 10, 2)) * [1, 0.5]
    pred = agent.planner.imagine(obs, cands).states
    for k in range(9):  # the env applies the in-flight command first, then the candidate
        env.step(cands[0, k])
    np.testing.assert_allclose(env.car.state.to_array(), pred[0, 8], atol=1e-9)  # 9 steps from now


@pytest.mark.parametrize("method,room", [("mppi", "dead_end"), ("random", "doorway"), ("mppi", "living_room")])
def test_mpc_reaches_goal(method, room):
    env = RCCarEnv(room, use_camera=False)
    agent = Agent(env, BicycleDynamics(CAR), MPCConfig(method=method), rng=np.random.default_rng(0))
    r = run_episode(env, agent, seed=0)
    assert r.success, r


def test_escapes_when_starting_inside_margin():
    """Regression: car parked crosswise in the corridor, 1.4 cm inside the disc margin of a bin.

    Before the scorer measured collisions relative to the starting clearance, every candidate
    'collided' at step 0 and the car froze until noise pushed it into the bin.
    """
    env = RCCarEnv("corridor", use_camera=False)
    agent = Agent(env, BicycleDynamics(CAR), rng=np.random.default_rng(29))
    start = (4.58, 0.68, 2.03)
    assert agent.scorer.clearance(np.array([*start, 0, 0])) < 0
    r = run_episode(env, agent, seed=29, reset_options={"start": start, "goal": Goal((6.775, 1.175))})
    assert r.success, r


def test_snap_goal_leaves_open_goals_alone():
    room = load_room("doorway")
    g, moved = snap_goal_fn(room, (6.5, 2.5), CAR, (1.0, 1.0))
    assert moved == 0.0 and tuple(g) == (6.5, 2.5)


@pytest.mark.parametrize("room_name,click,start", [
    ("corner", (3.94, 4.40), (4.4, 0.8)),  # inside the solid inner block
    ("dead_end", (3.17, 3.86), (1.0, 2.5)),  # 6 cm from the trap wall
    ("living_room", (5.17, 1.24), (0.6, 0.6)),  # touching the yellow box
])
def test_snap_goal_makes_unreachable_clicks_reachable(room_name, click, start):
    """Regression: clicking in/next to a wall used to leave the car parked short of the goal forever."""
    env = RCCarEnv(room_name, use_camera=False)
    env.reset(seed=0, options={"start": (*start, 0.0)})
    g, moved = snap_goal_fn(env.room, click, CAR, start)
    assert 0 < moved < 3.0  # the corner click is deep inside a 3.4 m block
    agent = Agent(env, BicycleDynamics(CAR), rng=np.random.default_rng(0))
    r = run_episode(env, agent, seed=0, reset_options={"start": (*start, 0.0), "goal": Goal(tuple(g))})
    assert r.success, r


def test_goal_field_does_not_leak_through_walls():
    """Regression (user screenshot): goal just inside the U-trap's top arm, car parked above it.

    The field used to seed every cell within 0.5 m of the goal with its straight-line distance,
    including cells on the far side of the 10 cm wall, so the car 'arrived' behind the wall.
    """
    room = load_room("dead_end")
    goal = Goal((4.18, 3.43))  # inside the trap, 0.27 m below the top arm
    f = GoalField(room, goal, CAR)
    above_wall = np.array([4.15, 4.0])  # 0.57 m away in a straight line, ~3 m to drive
    assert f(above_wall) > 2.5
    env = RCCarEnv("dead_end", use_camera=False)
    agent = Agent(env, BicycleDynamics(CAR), rng=np.random.default_rng(0))
    r = run_episode(env, agent, seed=0, reset_options={"start": (3.75, 4.05, -0.17), "goal": goal})
    assert r.success, r
