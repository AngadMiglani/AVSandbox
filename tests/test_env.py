import numpy as np
from gymnasium.utils.env_checker import check_env

from sandbox.dynamics.base import DynamicsModel, Observation
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.env.car import CarParams, CarState
from sandbox.env.rc_env import RCCarEnv
from sandbox.goals.schema import Goal


def test_gymnasium_api():
    check_env(RCCarEnv("corridor"), skip_render_check=True)


def test_drive_into_obstacle_terminates():
    env = RCCarEnv("corridor")
    env.reset(seed=0)
    for _ in range(200):
        _, r, term, trunc, info = env.step([0, 1])
        if term:
            break
    assert term and info["collided"] and info["collision_objects"] == ["wall_east"] and r < -5


def test_collision_with_named_object():
    env = RCCarEnv("corridor", use_camera=False)
    env.reset(seed=0, options={"start": (1.5, 0.4, 0.0)})
    for _ in range(100):
        _, _, term, _, info = env.step([0, 0.5])
        if term:
            break
    assert info["collision_objects"] == ["brown_box"]


def test_bump_mode_keeps_car_out_of_walls():
    env = RCCarEnv("corridor", terminate_on_collision=False)
    env.reset(seed=0)
    for _ in range(200):
        _, _, term, _, info = env.step([0, 1])
        assert not term
        assert not env.room.collides(env.car.state, env.car_params)
    assert env.n_collisions > 0


def test_reach_goal_point():
    env = RCCarEnv("corridor", use_camera=False)
    env.reset(seed=0, options={"start": (6.6, 0.8 + 0.0, 0.0), "goal": Goal((7.1, 0.8))})
    reached = False
    for _ in range(60):
        _, _, term, _, info = env.step([0, 0.3] if env.goal_dist() > 0.1 else [0, 0])
        if info["reached"]:
            reached = True
            break
    assert reached


def test_random_room_reset():
    env = RCCarEnv("random", use_camera=False)
    rooms = set()
    for seed in range(3):
        env.reset(seed=seed)
        rooms.add(env.room.size)
        assert not env.room.collides(env.car.state, env.car_params)
    assert len(rooms) == 3


def test_bicycle_dynamics_matches_env_without_delay_or_noise():
    p = CarParams(delay_steps=0)
    env = RCCarEnv("living_room", car_params=p, use_camera=False)
    env.reset(seed=0)
    model = BicycleDynamics(p)
    assert isinstance(model, DynamicsModel)
    acts = np.random.default_rng(0).uniform(-1, 1, (3, 15, 2)) * [1, 0.4]
    roll = model.predict(env.observation(), acts)
    assert roll.states.shape == (3, 15, 5) and roll.frames is None
    for k in range(15):
        env.step(acts[1, k])
    np.testing.assert_allclose(env.car.state.to_array(), roll.states[1, -1], atol=1e-9)


def test_observation_has_image():
    env = RCCarEnv("doorway")
    obs, _ = env.reset(seed=0)
    o = env.observation()
    assert isinstance(o, Observation) and isinstance(o.state, CarState)
    np.testing.assert_array_equal(o.image, obs["image"])


def test_keyboard_controller_ramps_steering():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).parents[1] / "scripts" / "run_manual.py"
    spec = importlib.util.spec_from_file_location("run_manual", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    c = mod.KeyboardController(dt=0.05, steer_rate=4.0, max_throttle=0.6)
    a = c.update(left=True, right=False, up=True, down=False, brake=False)
    np.testing.assert_allclose(a, [0.2, 0.6])
    for _ in range(10):
        a = c.update(True, False, False, False, False)
    assert a[0] == 1.0 and a[1] == 0.0
    a = c.update(False, True, False, True, False)
    np.testing.assert_allclose(a, [0.8, -0.6])
    assert c.update(False, False, True, False, True)[1] == 0.0  # brake overrides throttle
