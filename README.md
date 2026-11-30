# RC Car World-Model Sandbox

A software-only sandbox where a virtual RC car plans by *imagining* futures: sample candidate
steering/throttle sequences, roll each through a dynamics model, score them, execute the first
action of the best one, replan (MPC). The dynamics model sits behind one interface
(`sandbox/dynamics/base.py`) so the hand-written bicycle model, a learned MLP, NVIDIA Cosmos 3,
or a real car can be swapped in without touching the planner, scorer, or visualizer.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Sandbox, camera, Rerun view, keyboard driving | done |
| 2 | MPC with ground-truth dynamics | not started |
| 3 | Learned dynamics (MLP) | not started |
| 4 | PPO baseline | not started |
| 5 | Cosmos 3 world model (GPU) | not started |
| 6 | Natural-language goals | not started |

## Setup

```bash
uv venv --python 3.13 .venv
uv pip install -e ".[manual,dev]"
source .venv/bin/activate
pytest
```

CPU only through Phase 4.

## Drive it

```bash
python scripts/run_manual.py --room living_room      # opens a pygame window + the Rerun viewer
python scripts/run_manual.py --room random --no-rerun
```

Focus the pygame window to drive: arrows steer/throttle, space brakes, `N`/`P` cycle rooms,
`G` random room, `R` reset, `B` toggles bump vs. terminate-on-collision, `[`/`]` change max
throttle, click the map to set a goal. Collisions flash the camera border red and are listed in
Rerun's event log.

Rooms: `corridor`, `corner`, `doorway`, `dead_end`, `living_room`, `hallway_rooms` (in
`configs/rooms/`), plus `random` (random size, optional dividing wall with a door, 3-9 named
obstacles; start and goal guaranteed reachable).

## Layout

```
configs/rooms/        room layouts (yaml): walls, named/colored objects, start, goal
sandbox/env/          car.py (bicycle model), room.py (geometry, collision, SDF, random rooms),
                      camera.py (raycaster), rc_env.py (gymnasium env)
sandbox/dynamics/     base.py (Observation / Rollout / DynamicsModel), bicycle.py (ground truth)
sandbox/goals/        schema.py (Goal), geometry.py (goal distance)
sandbox/viz/          rerun_viz.py (all Rerun drawing), topdown.py (PIL top-down raster)
scripts/              run_manual.py
tests/
```

## Conventions

- World frame: meters, x right, y up, heading in radians counter-clockwise from +x.
- State vector (`STATE_FIELDS`): `x, y, heading, speed, steer`, referenced at the rear axle.
  `steer` is the actual front-wheel angle, which lags the command through a servo model.
- Actions: `[steering, throttle]` in `[-1, 1]`; positive steering turns left, negative throttle reverses.
- Car: wheelbase 0.26 m, 0.40 x 0.20 m body, max steer 0.5 rad, max speed 1.0 m/s (indoor
  default; set `CarParams.max_speed=2.0` for full speed), 20 Hz, 1-step actuation delay, steering
  and speed lag. Action/state noise is off by default; evaluation turns it on.
- Camera: 160x96 pinhole, 90 deg horizontal FOV, mounted 0.28 m ahead of the rear axle and 0.12 m
  up. Objects are extruded from the floor to their height; all objects are taller than the camera.

## Collision model

- The env uses an exact test: the car body rectangle against every box (separating axis test)
  and circle.
- The planner will use `Room.sdf()`, a batched signed-distance field, on a 3-disc cover of the
  car (`car_discs`). The discs fully contain the body, so the disc check is conservative; a test
  asserts the two agree in that direction.
