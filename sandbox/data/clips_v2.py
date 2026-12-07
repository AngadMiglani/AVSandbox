"""Dataset v2 for fine-tuning Cosmos (EXPERIMENTS #12): not just expert driving.

v1 clips are all the map-oracle MPC driving well, so the model never sees a crash and imagines bad plans as fine.
v2 mixes action sources, each one a short scripted or learned controller, in the same clip format as v1
(`sandbox.data.clips.Clip`: 61 frames at 10 fps, 832x480, + 121 states at 20 Hz), so `scripts/cosmos_ft_prepare.py`
and the fine-tuning recipe use them unchanged:

  expert           the v1 generator itself (map-oracle MPPI to a random goal); identical clips for the same seed
  noisy_expert     the expert with command noise and random bursts (off-policy states the planner will visit)
  random           smooth random steering/throttle, including reverse
  crash            drive at a wall or object and keep pushing after contact
  near_miss        pass an object with only 3-15 cm to spare, then the expert takes over
  recovery         drive into something, back away with the wheels turned, then the expert drives off
  look_around      K-turns and slow sweeps in open space (the #11 explorer's turning-to-look motion)
  approach_object  the expert drives up to a colored object and stops close, facing it

Contact: the env runs with terminate_on_collision=False, which bumps the car back to its last free pose and stops it
(rc_env.step). So a crash clip shows the car driving up to the wall and staying there while the commands keep
pushing: what a real car pressed against a wall looks like, not a pass-through. Contact steps are saved per clip.

Rooms: 2 of 3 clips in random rooms, the rest in the config rooms. Seeds 40000+ (v1 training 20000+, eval clips
5000+, eval tasks 1000+), so nothing overlaps. Optional appearance variation (floor colors / tile size / ceiling)
is off by default: inference renders with the default look.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sandbox.env.camera import CameraParams
from sandbox.env.car import IH, IV, IX, IY, CarParams, CarState, car_discs
from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import Box, Circle, Room, list_rooms, load_room, random_room, sample_start_goal
from sandbox.evaluation import make_agent
from sandbox.goals.schema import Goal

from .clips import Clip, make_clip, render_frames

SOURCES = ("expert", "noisy_expert", "random", "crash", "near_miss", "recovery", "look_around", "approach_object")
DEFAULT_MIX = dict(expert=0.20, noisy_expert=0.10, random=0.10, crash=0.15, near_miss=0.10, recovery=0.10,
                   look_around=0.10, approach_object=0.15)
BASE_SEED = 40000


def parse_mix(text: str | None) -> dict[str, float]:
    """'crash=0.3,expert=0.7' -> normalized fractions over SOURCES (unnamed sources get 0)."""
    if not text:
        return dict(DEFAULT_MIX)
    mix = {k: 0.0 for k in SOURCES}
    for part in text.split(","):
        k, v = part.split("=")
        if k.strip() not in mix:
            raise ValueError(f"unknown source {k!r}; expected one of {SOURCES}")
        mix[k.strip()] = float(v)
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("mix fractions sum to 0")
    return {k: v / total for k, v in mix.items()}


def assign_sources(n: int, mix: dict[str, float], seed: int = 0) -> list[str]:
    """Exactly round(n * fraction) clips per source (largest remainder), in a fixed shuffled order."""
    names = [k for k in SOURCES if mix.get(k, 0) > 0]
    raw = np.array([mix[k] * n for k in names])
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: n - counts.sum()]:
        counts[i] += 1
    out = [k for k, c in zip(names, counts) for _ in range(c)]
    np.random.default_rng(seed).shuffle(out)
    return out


# ---------------------------------------------------------------------------------------------- geometry helpers
def _clear(room: Room, state, car: CarParams) -> float:
    centers, r = car_discs(np.asarray(state, float), car)
    return float(room.sdf(centers).min() - r)


def _surface_points(room: Room, objects_only: bool) -> np.ndarray:
    """Points on the solids' outlines (walls included unless objects_only)."""
    pts = []
    for s in room.solids:
        if objects_only and s.is_wall:
            continue
        if isinstance(s, Circle):
            a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            pts.append(np.asarray(s.center) + s.radius * np.stack([np.cos(a), np.sin(a)], 1))
        elif isinstance(s, Box):
            c = s.corners()
            for k in range(4):
                p, q = c[k], c[(k + 1) % 4]
                n = max(int(np.linalg.norm(q - p) / 0.25), 1)
                pts.append(p + np.linspace(0, 1, n, endpoint=False)[:, None] * (q - p))
    pts = np.concatenate(pts) if pts else np.zeros((0, 2))
    W, H = room.size
    return pts[(pts[:, 0] > 0.05) & (pts[:, 0] < W - 0.05) & (pts[:, 1] > 0.05) & (pts[:, 1] < H - 0.05)] \
        if objects_only else pts


def _line_clear(room: Room, a, b, margin: float, skip_end: float) -> bool:
    """The straight drive from a toward b stays `margin` from every solid until `skip_end` before b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    if L <= skip_end:
        return True
    ts = np.linspace(0, (L - skip_end) / L, max(int(L / 0.05), 2))
    return bool(room.sdf(a + ts[:, None] * (b - a)).min() > margin)


def _start_facing(room: Room, rng, car: CarParams, objects_only: bool, dmin=0.8, dmax=2.8, tries=200):
    """A free start pose and a solid-surface point dmin..dmax ahead of it with a clear straight line in between."""
    pts = _surface_points(room, objects_only)
    if len(pts) == 0:
        return None
    for _ in range(tries):
        ss = sample_start_goal(room, rng, car, min_dist=0.5)
        if ss is None:
            return None
        p0 = np.array(ss[0][:2])
        d = np.linalg.norm(pts - p0, axis=1)
        ok = np.flatnonzero((d > dmin) & (d < dmax))
        if len(ok) == 0:
            continue
        tgt = pts[rng.choice(ok)]
        h = float(np.arctan2(*(tgt - p0)[::-1]))
        state = np.array([p0[0], p0[1], h, 0.0, 0.0])
        if _clear(room, state, car) > 0.03 and _line_clear(room, p0, tgt, car.width / 2 + 0.02, 0.45):
            return state, tgt
    return None


def _half_extent(solid, normal) -> float:
    """Half-width of a solid across `normal` (unit)."""
    if isinstance(solid, Circle):
        return float(solid.radius)
    return float(np.abs((solid.corners() - np.asarray(solid.center)) @ normal).max())


def _near_miss_line(room: Room, rng, car: CarParams, tries: int = 200):
    """(start state, end point) of a straight drive that passes an object with a 3-15 cm gap between the car's side
    and the object, and keeps clear of everything else, from 1-2.8 m before the object to 1 m past it."""
    objs = list(room.named_objects)
    if not objs:
        return None
    for _ in range(tries):
        o = objs[rng.integers(len(objs))]
        c = np.asarray(o.center, float)
        ss = sample_start_goal(room, rng, car, min_dist=0.5)
        if ss is None:
            return None
        p0 = np.array(ss[0][:2])
        d = np.linalg.norm(c - p0)
        if not 1.0 < d < 2.8:
            continue
        side, gap = float(rng.choice([-1, 1])), float(rng.uniform(0.03, 0.15))
        u = (c - p0) / d
        for _ in range(3):  # the pass line's direction and the object's width across it depend on each other
            nrm = np.array([-u[1], u[0]])
            p = c + side * nrm * (_half_extent(o, nrm) + car.width / 2 + gap)
            u = (p - p0) / np.linalg.norm(p - p0)
        end = p + 1.0 * u
        h = float(np.arctan2(u[1], u[0]))
        state = np.array([p0[0], p0[1], h, 0.0, 0.0])
        # the whole drive keeps half a car + 1 cm from every solid (the object itself included, by construction)
        if _clear(room, state, car) > 0.03 and _line_clear(room, p0, end + 0.3 * u, car.width / 2 + 0.01, 0.0):
            return state, end
    return None


def _open_start(room: Room, rng, car: CarParams, min_clear=0.5, tries=200):
    for _ in range(tries):
        ss = sample_start_goal(room, rng, car, min_dist=0.5)
        if ss is None:
            return None
        state = np.array([*ss[0], 0.0, 0.0])
        if _clear(room, state, car) > min_clear:
            return state
    return None


def _steer_to(state, point, car: CarParams, gain: float = 1.5) -> float:
    err = np.arctan2(point[1] - state[IY], point[0] - state[IX]) - state[IH]
    err = (err + np.pi) % (2 * np.pi) - np.pi
    return float(np.clip(gain * err / car.max_steer, -1, 1))


# ---------------------------------------------------------------------------------------------- episodes
@dataclass
class _Run:
    env: RCCarEnv
    car: CarParams
    n: int  # sim steps in the clip
    rng: np.random.Generator

    def __post_init__(self):
        self.states = [self.env.car.state.to_array()]
        self.contacts: list[int] = []
        self.last_cmd = np.zeros(2)

    @property
    def done(self) -> bool:
        return len(self.states) > self.n

    @property
    def s(self) -> np.ndarray:
        return self.env.car.state.to_array()

    def step(self, a):
        if self.done:
            return
        a = np.clip(np.asarray(a, float), -1, 1)
        _, _, _, _, info = self.env.step(a)
        if info["collided"]:
            self.contacts.append(len(self.states) - 1)
        self.states.append(self.env.car.state.to_array())
        self.last_cmd = a

    def hold(self, a, steps: int):
        for _ in range(steps):
            self.step(a)

    def expert(self, goal: Goal, seed: int, noise: float = 0.0, burst_p: float = 0.0, steps: int | None = None):
        """Map-oracle MPPI toward `goal` (optionally with command noise / random bursts) for `steps` or to the end."""
        agent = make_agent("mppi", "bicycle", self.env, self.car, seed)
        agent.reset()
        agent.planner.pending[:] = self.last_cmd  # commands already in flight from the previous segment
        burst = 0
        end = self.n + 1 if steps is None else min(len(self.states) + steps, self.n + 1)
        while len(self.states) < end:
            a, _, _ = agent.act(self.env, goal)
            if burst > 0:
                a, burst = self.burst_cmd, burst - 1
            elif burst_p and self.rng.random() < burst_p:
                self.burst_cmd, burst = self.rng.uniform(-1, 1, 2), int(self.rng.integers(5, 15))
                a = self.burst_cmd
            elif noise:
                a = a + self.rng.normal(0, noise, 2)
            self.step(a)

    def pursue(self, point, throttle: float, max_steps: int, until_contact: bool = True):
        for _ in range(max_steps):
            if self.done or (until_contact and self.contacts):
                return
            self.step([_steer_to(self.s, point, self.car), throttle])


def _goal_far_from(room: Room, rng, car: CarParams, state) -> Goal | None:
    for _ in range(30):
        ss = sample_start_goal(room, rng, car, min_dist=1.0)
        if ss is not None and np.linalg.norm(np.array(ss[1]) - state[:2]) > 1.0:
            return Goal(ss[1])
    return None


def _task_room(seed: int, rng) -> Room:
    names = list_rooms()
    return random_room(rng) if seed % 3 != 0 else load_room(names[(seed // 3) % len(names)])


def _appearance(rng, cam: CameraParams) -> CameraParams:
    base = rng.uniform(90, 200)
    tint = rng.uniform(-15, 15, 3)
    c0 = tuple(int(v) for v in np.clip(base + tint, 0, 255))
    c1 = tuple(int(v) for v in np.clip(base - rng.uniform(15, 40) + tint, 0, 255))
    ceil = tuple(int(v) for v in np.clip(rng.uniform(40, 90) + rng.uniform(-8, 8, 3), 0, 255))
    return CameraParams(width=cam.width, height=cam.height, hfov_deg=cam.hfov_deg, mount_forward=cam.mount_forward,
                        mount_height=cam.mount_height, max_range=cam.max_range, tile_size=float(rng.uniform(0.3, 0.8)),
                        floor_colors=(c0, c1), ceiling_color=ceil)


def make_clip_v2(index: int, source: str, seconds: float = 6.0, base_seed: int = BASE_SEED,
                 cam: CameraParams | None = None, vary_appearance: bool = False, movers: int = 0) -> Clip:
    """One v2 clip driven by `source` (see the module docstring)."""
    seed = base_seed + index
    cam = cam or CameraParams(width=832, height=480)
    if source == "expert":
        clip = make_clip(index, seconds, cam=_appearance(np.random.default_rng(seed + 7), cam) if vary_appearance
                         else cam, base_seed=base_seed, movers=movers)
        clip.source, clip.contact_steps = "expert", np.zeros(0, int)
        return clip
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}")
    car = CarParams()
    n = int(round(seconds / car.dt))
    room, run, rng = _pick_episode(seed, source, car, n, movers)
    room = run.env.room  # with movers: the DynamicRoom the episode ran in
    states = np.array(run.states[: n + 1])
    states = np.concatenate([states, np.repeat(states[-1:], n + 1 - len(states), 0)])
    view = _appearance(rng, cam) if vary_appearance else cam
    return Clip(render_frames(room, states, view, car.dt), states, room.name, seed, source,
                np.array(sorted(set(run.contacts)), int))


def episode_room(index: int, source: str, base_seed: int = BASE_SEED, movers: int = 0, seconds: float = 6.0) -> Room:
    """The room clip `index` was made in, moving balls included (rebuilt deterministically; scripts/ball_eval.py)."""
    seed = base_seed + index
    if source == "expert":
        from sandbox.data.clips import clip_task

        task = clip_task(seed)
        if not movers:
            return task.room
        from sandbox.env.movers import add_crossing_movers

        return add_crossing_movers(task.room, np.random.default_rng([seed, 17]), task.start[:2],
                                   task.room.goal_point(task.goal), n=movers, keep_clear_of_start_m=0.4)
    car = CarParams()
    return _pick_episode(seed, source, car, int(round(seconds / car.dt)), movers)[1].env.room


def _pick_episode(seed: int, source: str, car: CarParams, n: int, movers: int = 0):
    """(room, run, rng) for clip `seed`; deterministic. Some rooms have no suitable start for a source (e.g. no
    object to near-miss): then another room is drawn."""
    for attempt in range(20):
        rng = np.random.default_rng([seed, attempt])
        room = _task_room(seed, rng)
        run = _episode(source, room, car, n, rng, seed, movers)
        if run is not None:
            return room, run, rng
    raise RuntimeError(f"no {source} episode found for seed {seed}")


def _episode(source: str, room: Room, car: CarParams, n: int, rng, seed: int, movers: int = 0) -> _Run | None:
    start, target = None, None
    if source in ("crash", "recovery"):
        found = _start_facing(room, rng, car, objects_only=bool(rng.random() < 0.4))
        if found is None:
            return None
        start, target = found
    elif source == "near_miss":
        found = _near_miss_line(room, rng, car)
        if found is None:
            return None
        start, target = found  # target = a point on the pass line, 1 m beyond the object
    elif source == "look_around":
        start = _open_start(room, rng, car)
    else:
        ss = sample_start_goal(room, rng, car)
        start = None if ss is None else np.array([*ss[0], 0.0, 0.0])
    if start is None:
        return None
    goal = _goal_far_from(room, rng, car, start) or Goal(tuple(start[:2] + 1.0))
    if movers:  # balls rolling across where this clip drives (toward its target, else its goal); own rng: the
        from sandbox.env.movers import add_crossing_movers  # static part of the episode stays as without movers

        aim = target if target is not None else np.asarray(goal.target, float)
        room = add_crossing_movers(room, np.random.default_rng([seed, 17]), start[:2], aim, n=movers,
                                   keep_clear_of_start_m=0.4)
    env = RCCarEnv(room, car_params=car, use_camera=False, max_steps=10 * n, terminate_on_collision=False)
    env.reset(seed=seed, options={"room": room, "start": tuple(start[:3]), "goal": goal})
    run = _Run(env, car, n, rng)

    if source == "noisy_expert":
        run.expert(goal, seed, noise=float(rng.uniform(0.15, 0.35)), burst_p=0.03)
    elif source == "random":
        a = np.zeros(2)
        mean_thr = rng.uniform(-0.2, 0.6)
        while not run.done:  # Ornstein-Uhlenbeck commands: smooth but wandering
            a += 0.15 * (np.array([0.0, mean_thr]) - a) + rng.normal(0, [0.35, 0.2])
            run.step(np.clip(a, -1, 1))
    elif source == "crash":
        run.pursue(target, float(rng.uniform(0.4, 1.0)), n)
        run.hold([_steer_to(run.s, target, car), float(rng.uniform(0.3, 1.0))], n)  # keep pushing
    elif source == "recovery":
        run.pursue(target, float(rng.uniform(0.4, 0.9)), int(0.6 * n))
        run.hold(run.last_cmd, int(rng.integers(5, 12)))  # pressed against it for a moment
        run.hold([float(rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)), -float(rng.uniform(0.5, 0.9))],
                 int(rng.integers(15, 30)))  # back away, wheels turned
        run.expert(goal, seed)
    elif source == "near_miss":
        thr = float(rng.uniform(0.4, 0.8))
        for _ in range(n):  # straight along the pass line until the end point (1 m past the object)
            if run.done or np.linalg.norm(run.s[:2] - target) < 0.3:
                break
            run.step([_steer_to(run.s, target, car, gain=1.0), thr])
        run.expert(goal, seed)
    elif source == "look_around":
        while not run.done:
            if rng.random() < 0.6:  # one leg of a K-turn: full lock forward, then opposite lock in reverse
                side = float(rng.choice([-1, 1]))
                run.hold([side, float(rng.uniform(0.4, 0.8))], int(rng.integers(10, 25)))
                run.hold([-side, -float(rng.uniform(0.4, 0.7))], int(rng.integers(10, 25)))
            else:  # slow sweep or a pause to look
                run.hold([float(rng.uniform(-1, 1)), float(rng.uniform(0.0, 0.35))], int(rng.integers(8, 20)))
    elif source == "approach_object":
        objs = [o for o in room.named_objects]
        if not objs:
            return None
        o = objs[rng.integers(len(objs))]
        run.expert(Goal(o.name, relation="near", tolerance_m=float(rng.uniform(0.05, 0.2))), seed)
    else:
        raise ValueError(source)
    return run


def clip_stats(clip: Clip, car: CarParams | None = None) -> dict:
    car = car or CarParams()
    contacts = 0 if clip.contact_steps is None else len(clip.contact_steps)
    return dict(source=clip.source, room=clip.room, seed=clip.seed, contact_steps=contacts, collided=contacts > 0,
                mean_speed=float(np.abs(clip.states[:, IV]).mean()), reversing_frac=float((clip.states[:, IV] <
                                                                                          -0.05).mean()))


def summarize(rows: list[dict]) -> dict:
    out = dict(clips=len(rows), collision_frac=float(np.mean([r["collided"] for r in rows])) if rows else 0.0,
               mean_speed=float(np.mean([r["mean_speed"] for r in rows])) if rows else 0.0, per_source={})
    for src in SOURCES:
        rs = [r for r in rows if r["source"] == src]
        if rs:
            out["per_source"][src] = dict(
                clips=len(rs), collision_frac=float(np.mean([r["collided"] for r in rs])),
                mean_contact_steps=float(np.mean([r["contact_steps"] for r in rs])),
                mean_speed=float(np.mean([r["mean_speed"] for r in rs])),
                reversing_frac=float(np.mean([r["reversing_frac"] for r in rs])))
    return out


__all__ = ["SOURCES", "DEFAULT_MIX", "BASE_SEED", "parse_mix", "assign_sources", "make_clip_v2", "clip_stats",
           "summarize", "CarState"]
