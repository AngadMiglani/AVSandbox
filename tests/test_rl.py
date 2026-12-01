import json

import numpy as np
import pytest

from sandbox.env.car import CarParams
from sandbox.env.rc_env import RCCarEnv
from sandbox.goals.schema import Goal
from sandbox.planner.costmap import GoalField
from sandbox.planner.runner import run_episode
from sandbox.rl.nav_env import NavEnv, NavObsConfig, nav_observation

pytest.importorskip("stable_baselines3")


@pytest.mark.parametrize("hint", [False, True])
def test_observation_layout(hint):
    cfg = NavObsConfig(nav_hint=hint)
    env = NavEnv(cfg)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (cfg.dim,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    rays = obs[: cfg.n_rays]
    assert (rays >= 0).all() and (rays <= 1).all()
    goal_dir = obs[cfg.n_rays: cfg.n_rays + 2]
    assert abs(np.linalg.norm(goal_dir) - 1) < 1e-5


def test_goal_and_hint_directions_in_car_frame():
    # dead_end: car inside the U-trap facing +x; the goal is straight ahead behind the trap wall.
    env = RCCarEnv("dead_end", use_camera=False)
    env.reset(seed=0, options={"start": (3.4, 2.5, 0.0)})
    field = GoalField(env.room, env.goal, env.car_params)
    obs = nav_observation(env, field, np.zeros(2), NavObsConfig(nav_hint=True))
    n = 16
    assert obs[n] > 0.99  # goal straight ahead...
    hint = obs[n + 6: n + 8]
    assert hint[0] < -0.9  # ...but the map says the way there is back out of the trap


def test_reward_pays_progress_and_punishes_collisions():
    env = NavEnv(NavObsConfig(), car=CarParams())
    env.reset(seed=0)
    env.env.reset(seed=0, options={"room": "corridor", "start": (0.4, 0.8, 0.0), "goal": Goal((7.4, 0.8))})
    env.field = GoalField(env.env.room, env.env.goal, env.car)
    env.geo = env._geo()
    fwd = sum(env.step([0.0, 0.6])[1] for _ in range(20))
    assert fwd > 0.5  # ~0.4 m of progress
    env.env.reset(seed=0, options={"room": "corridor", "start": (1.6, 0.4, 0.0), "goal": Goal((7.4, 0.8))})
    env.geo = env._geo()
    total, term = 0.0, False
    for _ in range(60):  # straight into the brown box
        _, r, term, _, info = env.step([0.0, 0.8])
        total += r
        if term:
            break
    assert term and info["collided"] and total < -4


def test_ppo_train_save_load_and_drive(tmp_path):
    from stable_baselines3 import PPO

    from sandbox.rl.nav_env import PPOAgent, save_obs_config

    cfg = NavObsConfig(nav_hint=True)
    model = PPO("MlpPolicy", NavEnv(cfg), n_steps=256, batch_size=64, n_epochs=1, device="cpu", seed=0)
    model.learn(512)
    model.save(tmp_path / "final.zip")
    save_obs_config(cfg, tmp_path / "obs_config.json")
    assert json.loads((tmp_path / "obs_config.json").read_text())["nav_hint"] is True
    agent = PPOAgent(tmp_path / "final.zip")
    env = RCCarEnv("corridor", use_camera=False, max_steps=40)
    r = run_episode(env, agent, seed=0)  # barely trained: just checks the plumbing end to end
    assert r.steps > 0 and r.plan_time_mean > 0


def test_epsilon_greedy_bursts(tmp_path):
    from stable_baselines3 import PPO

    from sandbox.rl.nav_env import PPOAgent, save_obs_config

    cfg = NavObsConfig()
    PPO("MlpPolicy", NavEnv(cfg), n_steps=64, batch_size=32, n_epochs=1, device="cpu", seed=0).save(tmp_path / "p.zip")
    save_obs_config(cfg, tmp_path / "obs_config.json")
    env = RCCarEnv("corridor", use_camera=False)
    env.reset(seed=0)
    greedy = PPOAgent(tmp_path / "p.zip", epsilon=0.0)
    assert not any(greedy.act(env, env.goal)[2]["explored"] for _ in range(20))
    explorer = PPOAgent(tmp_path / "p.zip", epsilon=1.0, burst=5)
    acts = [explorer.act(env, env.goal) for _ in range(10)]
    assert all(a[2]["explored"] for a in acts)
    np.testing.assert_array_equal(acts[0][0], acts[4][0])  # one random command held for the whole burst


def test_stuck_penalty_and_cutoff():
    from sandbox.rl.nav_env import STUCK_REWARD, RewardConfig

    # crashing must always cost more than the most the stuck penalty can add up to
    worst_stuck = (STUCK_REWARD.stuck_truncate - STUCK_REWARD.stuck_after) * (STUCK_REWARD.stuck_penalty + STUCK_REWARD.time)
    assert worst_stuck < STUCK_REWARD.collision

    cfg = NavObsConfig(stuck_timer=True)
    rewards = {}
    for name, rw in [("plain", RewardConfig()), ("stuck", STUCK_REWARD)]:
        env = NavEnv(cfg, car=CarParams(), reward=rw)
        env.reset(seed=0)
        total, trunc, steps, obs = 0.0, False, 0, None
        while not trunc and steps < 400:  # sit still: no progress ever
            obs, r, term, trunc, info = env.step([0.0, 0.0])
            total += r
            steps += 1
        rewards[name] = (total, steps, trunc, obs[-1])
    assert rewards["stuck"][2] and rewards["stuck"][1] == STUCK_REWARD.stuck_truncate  # cut off after 15 s
    assert rewards["stuck"][0] < rewards["plain"][0] * 300 / 400 - 4  # sitting still now costs a lot more
    assert rewards["stuck"][3] > 1.0  # the observation says "stuck for a long time"


def test_exp_prox_reward_bounds_and_proximity():
    from sandbox.rl.nav_env import EXP_PROX_REWARD, outline_clearance

    rw = EXP_PROX_REWARD
    assert rw.stuck_cost(rw.stuck_after) == 0.0  # grace period
    assert rw.stuck_cost(rw.stuck_after + 100) > 2.5 * rw.stuck_cost(rw.stuck_after + 50)  # grows exponentially
    assert rw.worst_stuck_total() < rw.collision  # crashing on purpose never pays
    env = NavEnv(NavObsConfig(stuck_timer=True), car=CarParams(), reward=rw)
    env.reset(seed=0)
    env.env.reset(seed=0, options={"room": "corridor", "start": (1.0, 0.8, 0.0), "goal": Goal((7.4, 0.8))})
    assert outline_clearance(env.env) > 0.5  # mid-corridor: 0.7 m to either wall
    env.env.reset(seed=0, options={"start": (1.0, 0.18, 0.0)})  # right side 8 cm from the south wall
    assert abs(outline_clearance(env.env) - 0.08) < 0.005
