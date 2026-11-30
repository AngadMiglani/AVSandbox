# RC Car World-Model Sandbox

A software-only sandbox where a virtual RC car plans by *imagining* futures: sample candidate
steering/throttle sequences, roll each through a dynamics model, score them, execute the first
action of the best one, replan (MPC). The dynamics model sits behind one interface
(`sandbox/dynamics/base.py`) so the hand-written bicycle model, a learned MLP, NVIDIA Cosmos 3,
or a real car can be swapped in without touching the planner, scorer, or visualizer.

Docs: [docs/SPEC.md](docs/SPEC.md) (build spec), [docs/BUGS.md](docs/BUGS.md) (every bug fixed and why),
[AGENTS.md](AGENTS.md) (guide for coding agents; `CLAUDE.md` imports it).

## Status

| Phase | What | State |
|---|---|---|
| 1 | Sandbox, camera, Rerun view, keyboard driving | done |
| 2 | MPC with ground-truth dynamics | done (50-run eval: 100% MPPI, 100% random shooting) |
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

## Watch it plan

```bash
python scripts/run_mpc.py --room dead_end                      # MPPI, opens Rerun
python scripts/run_mpc.py --room living_room --method random   # random shooting
python scripts/run_mpc.py --room living_room --goal-object blue_backpack
python scripts/run_mpc.py --room random --episodes 5
python scripts/run_mpc.py --room hallway_rooms --click         # click the map window to set goals live
```

In Rerun, every step shows all imagined candidate paths (green = low cost, orange = high,
faint red = predicted collision), the chosen plan (thick blue), and the executed trail. The
"cost breakdown" plot shows each term of the chosen plan over time; scrub the timeline to see
why it chose what it did at any moment.

How a step works (`sandbox/planner/`):

1. **sampler** — 64 candidates over a 2 s horizon (40 steps): the warm-started previous plan,
   smooth noise around it, random smooth sequences, and fixed primitives (hard left/right,
   straight, brake, reverse left/right/straight).
2. **dynamics model** — imagines each candidate (`BicycleDynamics` for now). Commands already sent
   but not yet applied (actuation delay) are prepended first, so predictions match reality.
3. **scorer** — collision (huge; disc cover vs. room SDF), goal (geodesic cost-to-go, see below),
   heading (for `facing` goals), proximity to obstacles, control smoothness, speed limit and
   stopping at the goal.
4. **mpc** — `random`: take the best candidate. `mppi`: softmax-weighted blend of candidates,
   kept only if its own imagined future scores better than the best sample.
5. **safety** — clamp, limit steering slew, and cut throttle if holding the action is predicted
   to collide within 3 steps.

Point goals you click (or pass with `--goal`) are moved to the nearest spot the car can reach
and fit in (`snap_goal`): a point inside a solid or hugging a wall can't be satisfied by a
20 cm-wide body, and the planner would otherwise park short of it forever because every
closer candidate is a predicted collision. The map shows your click as a gray X with a line to
the moved goal, and Rerun's event log says how far it moved.

The goal cost uses the shortest *drivable* distance to the goal (`planner/costmap.py`), not the
straight-line distance. With a 2 s horizon, straight-line distance drives the car into the
U-trap in `dead_end`; the geodesic field is computed once per goal (10-35 ms).

## Evaluate

```bash
python scripts/evaluate.py            # 50 seeded tasks, both planners, noise on
```

Tasks cycle through the 6 config rooms plus random rooms, each with a random start pose and a
reachable goal at least 1.5 m away. Results go to `outputs/eval/`. Current numbers (laptop CPU):

| planner / dynamics | runs | success | collision | timeout | time to goal (s) | plan ms (mean / max) |
|---|---|---|---|---|---|---|
| mppi / bicycle | 50 | 100% | 0% | 0% | 6.6 | 3.8 / 50.8 |
| random / bicycle | 50 | 100% | 0% | 0% | 6.4 | 2.9 / 68.6 |

The max planning time is the first step of each episode, which builds the goal's cost-to-go field.

## Layout

```
configs/rooms/        room layouts (yaml): walls, named/colored objects, start, goal
sandbox/env/          car.py (bicycle model), room.py (geometry, collision, SDF, random rooms),
                      camera.py (raycaster), rc_env.py (gymnasium env)
sandbox/dynamics/     base.py (Observation / Rollout / DynamicsModel), bicycle.py (ground truth)
sandbox/goals/        schema.py (Goal), geometry.py (goal distance)
sandbox/planner/      sampler.py, scorer.py, costmap.py, mpc.py, safety.py, runner.py
sandbox/viz/          rerun_viz.py (all Rerun drawing), topdown.py (PIL top-down raster)
scripts/              run_manual.py, run_mpc.py, evaluate.py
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
