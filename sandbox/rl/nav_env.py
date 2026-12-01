"""Goal-reaching env for RL baselines (Phase 4), plus a PPO agent usable by the eval runner.

Observation (all in the car's own frame, normalized):
  16 range rays (cheap lidar, 3 m)       what's around the car; a real car could carry this
  goal direction + distance               the spec's "goal-relative vector"
  speed, previous command
  [nav_hint] direction of steepest descent of the geodesic cost-to-go + its value
              (the map knowledge the MPC scorer has; off = local sensing only)
  [stuck_timer] time since the car last got closer to the goal (so the policy can tell "just
              got here" from "been circling for 10 s" and switch behavior)

Reward: progress along the geodesic distance to the goal, small time cost, a collision penalty
and episode end, +5 for stopping at the goal (the env's success definition), a speed penalty very
near the goal so the policy learns to stop. Optional no-progress penalty (RewardConfig.stuck_*):
once the car hasn't beaten its best distance-to-goal for 2 s, every further step costs extra,
and after 15 s without progress the episode ends. The collision penalty is kept larger than the
most the stuck penalty can add up to, so crashing on purpose is never the cheap way out.

Training tasks are sampled like the eval set (config rooms + random rooms, random start/goal)
but from different seeds.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sandbox.env.car import IH, CarParams, car_footprint
from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import list_rooms, load_room, random_room, sample_start_goal
from sandbox.goals.geometry import body_centers
from sandbox.goals.schema import Goal
from sandbox.planner.costmap import GoalField


@dataclass
class NavObsConfig:
    n_rays: int = 16
    ray_range: float = 3.0
    nav_hint: bool = False
    stuck_timer: bool = False

    @property
    def dim(self) -> int:
        return self.n_rays + 3 + 1 + 2 + (3 if self.nav_hint else 0) + (1 if self.stuck_timer else 0)


@dataclass
class RewardConfig:
    progress: float = 2.0  # per meter of geodesic progress
    time: float = 0.005  # per step
    collision: float = 5.0
    goal: float = 5.0
    stuck_penalty: float = 0.0  # per step once stuck (0 = off, the original reward)
    stuck_after: int = 40  # steps (2 s) without a new best distance before the penalty starts
    stuck_truncate: int | None = None  # end the episode after this many steps without progress
    stuck_shape: str = "linear"  # linear: constant per step | exp: doubles every `stuck_doubling` steps
    stuck_doubling: int = 50  # steps (2.5 s)
    proximity: float = 0.0  # per step at zero clearance between the car's outline and a solid (0 = off)
    proximity_margin: float = 0.15  # m; no penalty beyond this clearance

    def stuck_cost(self, steps_stuck: int) -> float:
        k = steps_stuck - self.stuck_after
        if not self.stuck_penalty or k <= 0:
            return 0.0
        if self.stuck_shape == "exp":
            return self.stuck_penalty * (2.0 ** (k / self.stuck_doubling) - 1.0)
        return self.stuck_penalty

    def worst_stuck_total(self) -> float:
        """Most the stuck + time penalties can add up to before the no-progress cutoff."""
        if self.stuck_truncate is None:
            return float("inf") if self.stuck_penalty else 0.0
        return sum(self.stuck_cost(k) + self.time for k in range(self.stuck_after + 1, self.stuck_truncate + 1))


# Idea 2 (docs/EXPERIMENTS.md): constant no-progress penalty. Worst case 6.5 < 10 collision.
STUCK_REWARD = RewardConfig(collision=10.0, stuck_penalty=0.02, stuck_after=40, stuck_truncate=300)
# Idea 3: exponentially growing no-progress penalty + car-outline clearance penalty.
# Worst-case stuck total 8.3 < 10 collision (worst_stuck_total), so crashing on purpose never pays.
EXP_PROX_REWARD = RewardConfig(collision=10.0, stuck_penalty=0.003, stuck_after=40, stuck_truncate=300,
                               stuck_shape="exp", stuck_doubling=50, proximity=0.05, proximity_margin=0.15)
REWARDS = {"default": RewardConfig(), "stuck": STUCK_REWARD, "exp_prox": EXP_PROX_REWARD}


def outline_clearance(env: RCCarEnv, per_edge: int = 4) -> float:
    """Smallest distance (m) from the car's outline (rectangle perimeter) to any solid."""
    corners = car_footprint(env.car.state.to_array(), env.car_params)
    t = np.arange(per_edge)[:, None] / per_edge
    pts = np.concatenate([corners[i] + t * (corners[(i + 1) % 4] - corners[i]) for i in range(4)])
    return float(env.room.sdf(pts).min())


class ProgressTracker:
    """Steps since the car last beat its best (geodesic) distance to the goal by > `min_gain`."""

    def __init__(self, min_gain: float = 0.05):
        self.min_gain = min_gain
        self.reset(np.inf)

    def reset(self, geo: float):
        self.best, self.since = geo, 0

    def update(self, geo: float) -> int:
        if geo < self.best - self.min_gain:
            self.best, self.since = geo, 0
        else:
            self.since += 1
        return self.since


def nav_observation(env: RCCarEnv, field: GoalField, prev_action: np.ndarray, cfg: NavObsConfig,
                    steps_stuck: int = 0) -> np.ndarray:
    s = env.car.state.to_array()
    c = body_centers(s, env.car_params)
    h = s[IH]
    angles = h + np.linspace(-np.pi, np.pi, cfg.n_rays, endpoint=False)
    rays = env.room.raycast(c, angles, cfg.ray_range) / cfg.ray_range

    def to_car(v):
        return np.array([v[0] * np.cos(h) + v[1] * np.sin(h), -v[0] * np.sin(h) + v[1] * np.cos(h)])

    g = to_car(env.goal_point() - c)
    dist = float(np.linalg.norm(g))
    goal = [*(g / max(dist, 1e-6)), min(dist, 5.0) / 5.0]
    parts = [rays, goal, [s[3] / env.car_params.max_speed], prev_action]
    if cfg.nav_hint:
        e = 0.05
        grad = np.array([field(c + [e, 0]) - field(c - [e, 0]), field(c + [0, e]) - field(c - [0, e])]) / (2 * e)
        n = np.linalg.norm(grad)
        hint = to_car(-grad / n) if n > 1e-6 else np.zeros(2)
        parts.append([*hint, min(float(field(c)), 10.0) / 10.0])
    if cfg.stuck_timer:
        parts.append([min(steps_stuck / 200.0, 1.5)])  # 1.0 = 10 s without progress
    return np.concatenate([np.ravel(p) for p in parts]).astype(np.float32)


def sample_task(rng: np.random.Generator, car: CarParams):
    names = list_rooms() + ["random"]
    name = names[rng.integers(len(names))]
    room = random_room(rng, car) if name == "random" else load_room(name)
    start, goal = sample_start_goal(room, rng, car)
    return room, start, Goal(goal)


class NavEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: NavObsConfig | None = None, max_steps: int = 600, car: CarParams | None = None,
                 reward: RewardConfig | None = None):
        self.cfg = cfg or NavObsConfig()
        self.rew = reward or RewardConfig()
        self.progress = ProgressTracker()
        self.car = car or CarParams(action_noise=0.05, state_noise_pos=0.002, state_noise_heading=0.004)
        self.env = RCCarEnv("corridor", car_params=self.car, use_camera=False, max_steps=max_steps)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-2.0, 2.0, (self.cfg.dim,), np.float32)
        self.field = None
        self.prev_action = np.zeros(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        room, start, goal = sample_task(self.np_random, self.car)
        self.env.reset(seed=int(self.np_random.integers(2**31)), options={"room": room, "start": start, "goal": goal})
        self.field = GoalField(self.env.room, self.env.goal, self.car)
        self.prev_action = np.zeros(2)
        self.geo = self._geo()
        self.progress.reset(self.geo)
        return nav_observation(self.env, self.field, self.prev_action, self.cfg, 0), {}

    def _geo(self) -> float:
        return float(self.field(body_centers(self.env.car.state.to_array(), self.car)))

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1, 1)
        _, _, term, trunc, info = self.env.step(a)
        rw = self.rew
        geo = self._geo()
        r = rw.progress * (self.geo - geo) - rw.time
        self.geo = geo
        stuck = self.progress.update(geo)
        r -= rw.stuck_cost(stuck)
        if rw.proximity:
            gap = max(0.0, rw.proximity_margin - outline_clearance(self.env)) / rw.proximity_margin
            r -= rw.proximity * gap**2
        if rw.stuck_truncate is not None and stuck >= rw.stuck_truncate:
            trunc = True
            info = dict(info, stuck_truncated=True)
        if info["goal_dist"] < 2 * self.env.goal.tolerance_m:
            r -= 0.05 * abs(self.env.car.state.speed)
        if info["collided"]:
            r -= rw.collision
        if info["reached"]:
            r += rw.goal
        self.prev_action = a
        obs = nav_observation(self.env, self.field, self.prev_action, self.cfg, stuck)
        return obs, float(r), bool(term), bool(trunc), info


class PPOAgent:
    """A trained SB3 policy behind the same act() interface as the MPC Agent (no planner, no safety filter).

    epsilon-greedy: the policy itself is greedy (deterministic: same situation, same action, so it
    can wedge itself in a corner forever). With probability `epsilon` per step it instead starts a
    burst of one random command held for `burst` steps (a single random 50 ms step barely moves
    the car).
    """

    def __init__(self, path: str | Path, epsilon: float = 0.0, burst: int = 10, seed: int = 0):
        from stable_baselines3 import PPO

        self.epsilon, self.burst = float(epsilon), int(burst)
        self.rng = np.random.default_rng(seed)
        self._burst_left, self._burst_action = 0, np.zeros(2)
        path = Path(path)
        self.model = PPO.load(path, device="cpu")
        # obs_config.json lives in the run folder; checkpoints are one level down in ckpts/
        candidates = [path.with_suffix(".json"), path.parent / "obs_config.json", path.parent.parent / "obs_config.json"]
        cfg_path = next((c for c in candidates if c.exists()), None)
        if cfg_path is None:
            raise FileNotFoundError(f"no obs_config.json next to {path} or in its parent folders")
        self.cfg = NavObsConfig(**json.loads(cfg_path.read_text()))
        self.prev_action = np.zeros(2)
        self._field, self._key = None, None
        self.progress = ProgressTracker()

    def set_room(self, room):
        self.reset()

    def reset(self):
        self.prev_action = np.zeros(2)
        self._field, self._key = None, None
        self._burst_left = 0
        self.progress = ProgressTracker()

    def act(self, env: RCCarEnv, goal: Goal):
        key = (id(env.room), repr(goal.to_dict()))
        if key != self._key:
            self._field, self._key = GoalField(env.room, goal, env.car_params), key
            self.progress.reset(np.inf)
        c = body_centers(env.car.state.to_array(), env.car_params)
        stuck = self.progress.update(float(self._field(c)))
        obs = nav_observation(env, self._field, self.prev_action, self.cfg, stuck)
        explored = False
        if self._burst_left == 0 and self.epsilon > 0 and self.rng.random() < self.epsilon:
            self._burst_left = self.burst
            self._burst_action = np.array([self.rng.uniform(-1, 1), self.rng.uniform(-0.6, 1.0)])
        if self._burst_left > 0:
            action, explored = self._burst_action, True
            self._burst_left -= 1
        else:
            action, _ = self.model.predict(obs, deterministic=True)
        self.prev_action = np.clip(np.asarray(action, dtype=float), -1, 1)
        return self.prev_action.copy(), None, {"emergency_stop": False, "explored": explored}


def save_obs_config(cfg: NavObsConfig, path: Path):
    path.write_text(json.dumps(asdict(cfg)))
