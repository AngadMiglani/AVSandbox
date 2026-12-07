"""Short driving clips for the video world model: 10 fps camera frames + the car states behind them.

A clip is the MPC (bicycle model) driving a random task for `seconds`, with the camera rendered at
Cosmos's 480p canvas every second sim step. Used by the zero-shot test, probe training and fine-tuning.
Seeds 5000+ so clips never overlap the eval tasks (1000+).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sandbox.dynamics.cosmos_actions import AV_FPS
from sandbox.env.camera import Camera, CameraParams
from sandbox.env.car import CarParams
from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import list_rooms, load_room, random_room, sample_start_goal
from sandbox.evaluation import Task, make_agent
from sandbox.goals.schema import Goal
from sandbox.planner.runner import run_episode


@dataclass
class Clip:
    frames: np.ndarray  # (K + 1, H, W, 3) uint8 at 10 fps; frame 0 = the start
    states: np.ndarray  # (2K + 1, STATE_DIM) at 20 Hz; states[2k] is what frame k shows
    room: str
    seed: int
    # dataset v2 (EXPERIMENTS #12) metadata; v1 clips load with the defaults
    source: str = "expert"  # which action source drove the clip (sandbox/data/clips_v2.py)
    contact_steps: np.ndarray | None = None  # 20 Hz step indices (into states[1:]) where the car touched a solid

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self.contact_steps is None else dict(source=self.source, contact_steps=self.contact_steps)
        np.savez_compressed(path, frames=self.frames, states=self.states, room=self.room, seed=self.seed, **extra)

    @classmethod
    def load(cls, path: Path) -> "Clip":
        d = np.load(path)
        contact = d["contact_steps"] if "contact_steps" in d else None
        source = str(d["source"]) if "source" in d else "expert"
        return cls(d["frames"], d["states"], str(d["room"]), int(d["seed"]), source, contact)


def render_frames(room, states: np.ndarray, cam: CameraParams, dt: float) -> np.ndarray:
    """10 fps frames (every `stride`-th 20 Hz state) of a state sequence."""
    stride = int(round(1.0 / (AV_FPS * dt)))
    camera = Camera(room, cam)
    if not hasattr(room, "at"):
        return np.stack([camera.render(s) for s in states[::stride]])
    frames = []  # moving obstacles (EXPERIMENTS #17): each frame shows them where they were at that step
    for k in range(0, len(states), stride):
        camera.set_room(room.at(k * dt))
        frames.append(camera.render(states[k]))
    return np.stack(frames)


def clip_task(seed: int) -> Task:
    """The task (room, start, goal) behind clip `seed`; rooms cycle through every layout + random rooms."""
    names = list_rooms() + ["random"]
    rng = np.random.default_rng(seed)
    name = names[seed % len(names)]
    room = random_room(rng) if name == "random" else load_room(name)
    start, goal = sample_start_goal(room, rng)
    return Task(seed, room, start, Goal(goal))


def make_clip(index: int, seconds: float = 6.0, cam: CameraParams | None = None, base_seed: int = 5000,
              movers: int = 0) -> Clip:
    """movers: add this many balls rolling across the route (EXPERIMENTS #17); 0 = the original static clip."""
    cam = cam or CameraParams(width=832, height=480)
    task = clip_task(base_seed + index)
    if movers:
        from sandbox.env.movers import add_crossing_movers

        room = add_crossing_movers(task.room, np.random.default_rng([base_seed + index, 17]), task.start[:2],
                                   task.room.goal_point(task.goal), n=movers, keep_clear_of_start_m=0.4)
        task = Task(task.seed, room, task.start, task.goal)
    car = CarParams()
    env = RCCarEnv(task.room, car_params=car, use_camera=False, max_steps=10_000)
    agent = make_agent("mppi", "bicycle", env, car, seed=index)
    sim_steps = int(round(seconds / car.dt))
    states = []
    run_episode(env, agent, reset_options={"room": task.room, "start": task.start, "goal": task.goal},
                seed=index, max_steps=sim_steps,
                on_step=lambda e, *a: states.append(e.car.state.to_array()))
    env.reset(seed=index, options={"room": task.room, "start": task.start, "goal": task.goal})
    states = [env.car.state.to_array()] + states
    states += [states[-1]] * (sim_steps + 1 - len(states))  # reached the goal early: hold still
    states = np.array(states[: sim_steps + 1])
    return Clip(render_frames(task.room, states, cam, car.dt), states, task.room.name, base_seed + index)


def load_or_make_clips(folder: Path, n: int, seconds: float = 6.0, base_seed: int = 5000,
                       seeds: list[int] | None = None) -> list[Clip]:
    """Clips for seeds base_seed .. base_seed + n - 1 (or the given seeds), made and cached on first use."""
    clips = []
    folder.mkdir(parents=True, exist_ok=True)
    # (index, base): the default set keeps its original (i, base_seed) so cached and regenerated clips are identical
    jobs = [(0, s) for s in seeds] if seeds is not None else [(i, base_seed) for i in range(n)]
    for index, base in jobs:
        path = folder / f"clip_{base + index}.npz"
        if path.exists():
            clips.append(Clip.load(path))
        else:
            clip = make_clip(index, seconds, base_seed=base)
            clip.save(path)
            clips.append(clip)
    return clips


HELD_OUT_BASE = 60000  # never used by training (20000+, 40000+) or the default eval clips (5000+)


def held_out_random_seeds(n: int) -> list[int]:
    """Seeds whose clip is in a freshly generated random room (clip_task: seed % 7 == 6), so every layout is unseen."""
    names = list_rooms() + ["random"]
    k = names.index("random")
    return [s for s in range(HELD_OUT_BASE, HELD_OUT_BASE + len(names) * n) if s % len(names) == k][:n]
