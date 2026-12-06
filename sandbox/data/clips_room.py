"""Dataset v3 (EXPERIMENTS #13 step 2b): dataset v2's driving, in a realistic prerendered room.

The trajectories come from the same action sources and mix as v2 (`sandbox/data/clips_v2.py`), driven in a
`FloorplanRoom` (a realistic room's referee floor plan as a `Room`, sandbox/render/floorplan_room.py) instead of a
raycaster room. Only states are made here; the 10 fps frames are prerendered in Blender at the car camera's poses
(scripts/render/room_batch_render.py) and packed into the usual `Clip` format afterwards (scripts/make_room_clips.py),
so `scripts/cosmos_ft_prepare.py` and the fine-tuning recipe run unchanged.
"""

from __future__ import annotations

import numpy as np

from sandbox.dynamics.cosmos_actions import AV_FPS
from sandbox.env.car import CarParams
from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import sample_start_goal
from sandbox.goals.schema import Goal

from .clips_v2 import _episode, _Run

ROOM_BASE_SEED = 60000  # v2 uses 40000+, v1 20000+, eval 1000-5999: no overlap


def frame_stride(car: CarParams | None = None) -> int:
    """20 Hz states per 10 fps frame (states[::stride] are the frames' poses, as in clips.render_frames)."""
    car = car or CarParams()
    return int(round(1.0 / (AV_FPS * car.dt)))


def room_episode(index: int, source: str, room, seconds: float = 6.0, base_seed: int = ROOM_BASE_SEED):
    """(states (n+1, 5) at 20 Hz, contact steps) for one clip of `source` in `room`; deterministic in the seed."""
    car = CarParams()
    n = int(round(seconds / car.dt))
    seed = base_seed + index
    run = None
    for attempt in range(20):
        rng = np.random.default_rng([seed, attempt])
        if source == "expert":  # v1's expert: map-oracle MPPI from a random start to a random reachable goal
            ss = sample_start_goal(room, rng, car)
            if ss is None:
                continue
            goal = Goal(ss[1])
            env = RCCarEnv(room, car_params=car, use_camera=False, max_steps=10 * n, terminate_on_collision=False)
            env.reset(seed=seed, options={"room": room, "start": ss[0], "goal": goal})
            run = _Run(env, car, n, rng)
            run.expert(goal, seed)
        else:
            run = _episode(source, room, car, n, rng, seed)
        if run is not None:
            break
    if run is None:
        raise RuntimeError(f"no {source} episode in {room.name} for seed {seed}")
    states = np.array(run.states[: n + 1])
    states = np.concatenate([states, np.repeat(states[-1:], n + 1 - len(states), 0)])
    return states, np.array(sorted(set(run.contacts)), int)
