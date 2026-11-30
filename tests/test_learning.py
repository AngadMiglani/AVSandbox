import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sandbox.data.dataset import body_deltas, history_windows, load_episodes, make_windows
from sandbox.data.logger import EpisodeLogger
from sandbox.dynamics.base import DynamicsModel, Observation
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.env.car import CarParams, CarState
from sandbox.env.rc_env import RCCarEnv
from sandbox.planner.runner import Agent

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


def test_logger_roundtrip_and_delay_shift(tmp_path):
    log = EpisodeLogger(tmp_path, "ep", {"car": {"delay_steps": 2}}, save_frames=True)
    frame = np.zeros((4, 4, 3), np.uint8)
    for k in range(5):
        log.log(0.05 * k, CarState(k, 0, 0, 1.0), (0.1 * k, 0.5), False, 1.0, frame)
    log.log(0.25, CarState(5, 0, 0, 1.0), None, False, 1.0, frame)
    log.close({"reached": False})
    df = pd.read_parquet(tmp_path / "ep" / "steps.parquet")
    assert list(df.columns[:10]) == ["t", "steering", "throttle", "x", "y", "heading", "speed", "collided",
                                     "goal_dist", "frame_idx"]
    assert len(df) == 6 and np.isnan(df["steering"].iloc[-1])
    assert (tmp_path / "ep" / "frames" / "000005.png").exists()
    assert json.loads((tmp_path / "ep" / "meta.json").read_text())["n_steps"] == 5
    ep = load_episodes(tmp_path)[0]
    # command sent at step k takes effect at step k + delay
    np.testing.assert_allclose(ep.applied[:, 0], [0, 0, 0.0, 0.1, 0.2])
    assert ep.states.shape == (6, 4) and ep.applied.shape == (5, 2)


def test_body_deltas_reconstruct_trajectory():
    rng = np.random.default_rng(0)
    p = CarParams()
    env = RCCarEnv("doorway", car_params=p, use_camera=False)
    env.reset(seed=0)
    states = [env.car.state.to_array()[:4]]
    for _ in range(30):
        env.step(rng.uniform(-1, 1, 2) * [1, 0.5])
        states.append(env.car.state.to_array()[:4])
    states = np.array(states)
    d = body_deltas(states)
    x, y, h = states[0, :3]
    for k in range(len(d)):
        x, y = x + d[k, 0] * np.cos(h) - d[k, 1] * np.sin(h), y + d[k, 0] * np.sin(h) + d[k, 1] * np.cos(h)
        h += d[k, 2]
    np.testing.assert_allclose([x, y], states[-1, :2], atol=1e-9)


def test_history_windows():
    a = np.arange(10).reshape(5, 2).astype(float)
    w = history_windows(a, hist=3)
    assert w.shape == (5, 3, 2)
    np.testing.assert_array_equal(w[0], [[0, 0], [0, 0], [0, 1]])
    np.testing.assert_array_equal(w[4], [[4, 5], [6, 7], [8, 9]])


@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory):
    from collect_data import run_one

    out = tmp_path_factory.mktemp("eps")
    for i in range(6):
        run_one((i, str(out), 0, False, 120))
    return out


def test_collect_train_load_predict(small_dataset, tmp_path):
    from sandbox.dynamics.learned_state import LearnedStateDynamics
    from sandbox.dynamics.train_mlp import TrainConfig, open_loop_errors, train

    eps = load_episodes(small_dataset)
    assert len(eps) == 6
    assert {e.meta["policy"] for e in eps} <= {"mpc", "noisy_mpc", "random"}
    w = make_windows(eps, 10, stride=3)
    assert w["hist"].shape[1:] == (10, 4, 2) and w["poses"].shape[1:] == (11, 3)

    path = tmp_path / "m.npz"
    train(eps, TrainConfig(iters=60, window=10), CarParams().max_steer, path, verbose=False)
    model = LearnedStateDynamics(path)
    assert isinstance(model, DynamicsModel)
    obs = Observation(CarState(1, 1, 0.3, 0.5), None, 0.0, action_history=np.zeros((8, 2)))
    roll = model.predict(obs, np.zeros((3, 15, 2)))
    assert roll.states.shape == (3, 15, 5) and np.isfinite(roll.states).all()
    # the command history matters (it's how the model infers actuator lag)
    hist_turning = np.tile([1.0, 0.8], (8, 1))
    a = model.predict(obs, np.tile([1.0, 0.8], (1, 5, 1))).states
    b = model.predict(Observation(obs.state, None, 0.0, hist_turning), np.tile([1.0, 0.8], (1, 5, 1))).states
    assert not np.allclose(a, b)
    err = open_loop_errors(model, eps[:2], horizons=(10, 20), every=20)
    assert np.isfinite(err["pos_1.0s"])


def test_true_physics_overlay_matches_plan_when_model_is_truth():
    """The overlay re-rolls the chosen plan through the true physics; with the true model the
    two must coincide exactly (checks the in-flight command alignment of the overlay)."""
    car = CarParams()
    env = RCCarEnv("living_room", use_camera=False)
    env.reset(seed=0)
    truth = BicycleDynamics(car)
    agent = Agent(env, truth, rng=np.random.default_rng(0))
    for _ in range(8):
        a, plan, _ = agent.act(env, env.goal)
        ref = truth.predict(plan.obs, plan.applied_sequence()[None]).states[0]
        np.testing.assert_allclose(ref, plan.plan_states, atol=1e-12)
        env.step(a)


def test_shipped_model_loads_and_drives():
    from sandbox.dynamics.learned_state import DEFAULT_PATH, LearnedStateDynamics
    from sandbox.planner.runner import run_episode

    if not DEFAULT_PATH.exists():
        pytest.skip("no trained model in models/")
    env = RCCarEnv("dead_end", use_camera=False)
    agent = Agent(env, LearnedStateDynamics(), rng=np.random.default_rng(0))
    r = run_episode(env, agent, seed=0)
    assert r.success, r
