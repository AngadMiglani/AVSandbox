# RC Car World-Model Sandbox

A software-only sandbox where a virtual RC car plans by *imagining* futures: sample candidate
steering/throttle sequences, roll each through a dynamics model, score them, execute the first
action of the best one, replan (MPC). The dynamics model sits behind one interface
(`sandbox/dynamics/base.py`) so the hand-written bicycle model, a learned MLP, NVIDIA Cosmos 3,
or a real car can be swapped in without touching the planner, scorer, or visualizer.

Docs: [docs/SPEC.md](docs/SPEC.md) (build spec), [docs/BUGS.md](docs/BUGS.md) (every bug fixed and why),
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) (ideas tried and their results),
[docs/COMPUTE.md](docs/COMPUTE.md) (running on Duke compute clusters),
[docs/COSMOS.md](docs/COSMOS.md) (Cosmos 3 facts + Phase 5 status),
[docs/NUREC.md](docs/NUREC.md) (real reconstructed street scenes), [docs/RENDER.md](docs/RENDER.md) (3D renders),
[AGENTS.md](AGENTS.md) (guide for coding agents; `CLAUDE.md` imports it). MIT licensed ([LICENSE](LICENSE)).

## See it drive

**Camera only, no map, imagining the future.** The car sees only its camera. Before each move it imagines what
the camera would show along 12 candidate plans, reads obstacle distances from those imagined frames, and picks the
best plan. It reaches the red backpack in 27.7 s (shown at 2x speed). The map on the left is for you, not the car:
candidate plans in green (fine) or red (predicted crash), the chosen one in blue. Right: the camera and the imagined
futures, the chosen plan outlined in green. ([full-speed MP4](media/camera_only_imagination_living_room.mp4),
[EXPERIMENTS #9](docs/EXPERIMENTS.md))

![camera-only driving with imagination](media/camera_only_imagination_living_room.gif)

**Cosmos 3 before fine-tuning.** Given the first frame and the car's real motion, NVIDIA's Cosmos3-Edge (zero-shot)
gets the turn direction right but not the world: the corridor becomes an outdoor road within 3 s. Left: real camera,
right: Cosmos.

![Cosmos zero-shot in the corridor](media/cosmos_zero_shot_corridor.gif)
![Cosmos zero-shot in a random room](media/cosmos_zero_shot_random_room.gif)

**The 3D car** for demo renders (Blender, built from code: front wheels steered to -0.5, 0, +0.5 rad).

![procedural RC car](media/rc_car_render.jpg)

Renders of the real NuRec street scenes are not included: NVIDIA's dataset license doesn't allow redistributing them.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Sandbox, camera, Rerun view, keyboard driving | done |
| 2 | MPC with ground-truth dynamics | done (50-run eval: 100% MPPI, 100% random shooting) |
| 3 | Learned dynamics (MLP) | done (learned-model MPC 100% vs. 100% ground truth; data-scaling plot) |
| 4 | PPO baseline | done (comparison table below; best PPO 82% vs. MPC 100%) |
| 5 | Cosmos 3 world model (GPU) | in progress: zero-shot test, 10k-step fine-tune, Cosmos MPC reached the corridor goal; camera-only driving with no map ([EXPERIMENTS #9](docs/EXPERIMENTS.md): perfect imagination 3/6 vs reacting 2/6); policy mode (#10); real street scenes with NuRec ([docs/COSMOS.md](docs/COSMOS.md)) |
| 6 | Natural-language goals | not started |

## Setup

```bash
uv venv --python 3.13 .venv
uv pip install -e ".[manual,dev,learn,rl]"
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

## Learn the dynamics (Phase 3)

```bash
python scripts/collect_data.py --episodes 400 --out episodes/train          # ~1 min, 4 workers
python scripts/collect_data.py --episodes 60 --out episodes/val --seed 7
python scripts/train_dynamics.py --data episodes/train --val-data episodes/val   # ~25 s, writes models/dynamics_mlp.npz
python scripts/evaluate.py --methods mppi --models bicycle mlp
python scripts/run_mpc.py --room dead_end --model mlp                       # plan with the learned model
python scripts/data_scaling.py                                              # ~13 min, the "watch it learn" plot
```

**Data.** `collect_data.py` mixes three policies over the config rooms and random rooms:
ground-truth MPC (clean driving), noisy MPC (heavy action noise and random bursts: near-misses,
~25% collisions) and smooth random driving (reverse, hard turns, ~95% collisions). Top speed is
randomized per episode (0.8-1.3 m/s). Episodes follow the spec schema
(`episodes/<id>/meta.json`, `steps.parquet`, optional `frames/`).

**Model.** `LearnedStateDynamics` is a 2x128 MLP. Input: speed + the last 4 *applied* commands
(what a real car knows; it never sees the simulator's hidden steering angle, so it has to learn
the servo/ESC lag from the command history). Output: per-step motion in the car's own frame
(forward, left, dheading, dspeed), integrated autoregressively over the horizon. Trained
multi-step (rolls itself out over 1 s windows, losses on motion and integrated pose). Inference
is numpy; the planner never imports torch. The only interface change was an optional
`Observation.action_history`.

**Results** (held-out episodes; closed loop on the same 50 eval tasks, noise on):

| dynamics model | open-loop error 0.5 s / 1 s / 2 s | closed-loop success | collisions | plan ms |
|---|---|---|---|---|
| true physics (bicycle, per-episode params) | 0.9 / 1.4 / 2.5 cm | 100% | 0% | 4.1 |
| learned MLP (400 episodes, 51 min of driving) | 1.4 / 2.9 / 6.4 cm | 100% | 0% | 7.3 |

**Watch it learn** (`docs/figures/data_scaling.png`): each point is a fresh MLP trained on the
first N episodes, then used by MPPI on the 50 eval tasks.

![data scaling](docs/figures/data_scaling.png)

| training episodes | driving | success | collision | open-loop error 2 s |
|---|---|---|---|---|
| 1 | 2.5 s | 40% | 30% | 56 cm |
| 2 | 6 s | 58% | 12% | 52 cm |
| 5 | 44 s | 100% | 0% | 7.9 cm |
| 40 | 5 min | 100% | 0% | 7.8 cm |
| 400 | 51 min | 100% | 0% | 6.5 cm |

Closed-loop success saturates by ~1 minute of driving: replanning at 20 Hz with a geodesic
cost corrects for a few cm of model error. Open-loop error keeps improving slowly with more
data but stays ~2.5x the true physics (some of that is the unpredictable action noise and the
per-episode top speed, which the model can only infer from recent motion).

In Rerun, `--model mlp` adds a thin black "true physics" line: the chosen plan re-rolled
through the real dynamics. The gap between it and the blue imagined plan is the model's error,
also plotted live under Planner (`model_error_1s_m`, `model_error_2s_m`).

## RL baseline (Phase 4)

```bash
python -m sandbox.rl.train_ppo --name lidar                         # ~10-20 min each on 4 cores
python -m sandbox.rl.train_ppo --name lidar_stuck --stuck
python -m sandbox.rl.train_ppo --name lidar_exp_prox --reward exp_prox
python -m sandbox.rl.train_ppo --name lidar_map --nav-hint
python scripts/run_mpc.py --room doorway --policy outputs/ppo/lidar_map/final.zip --click   # watch one
python scripts/evaluate.py --methods mppi --models bicycle mlp ppo:outputs/ppo/lidar_map/final.zip
```

PPO (stable-baselines3) drives directly from an observation: 16 range rays (a cheap lidar),
the goal direction and distance, speed, and the previous command. No planner and no safety
filter. Variants (all in `docs/EXPERIMENTS.md`): `--stuck` and `--reward exp_prox` change the
reward (penalize lingering without progress; see the reward table there), `--nav-hint` adds
the map's which-way-to-go hint (the knowledge MPC's scorer has). Each run saves checkpoints,
evaluates each one on the 50 eval tasks, and records a GIF of it driving the doorway task.

**Comparison** (same 50 tasks, eval noise on; one training seed per PPO variant, so differences
under ~10 points are within noise):

| agent | success | collision | timeout | time to goal (s) | ms / step |
|---|---|---|---|---|---|
| MPPI + true physics | 100% | 0% | 0% | 6.6 | 3.9 |
| MPPI + learned MLP | 100% | 0% | 0% | 6.6 | 7.5 |
| PPO: lidar, original reward | 52% | 20% | 28% | 9.3 | 0.4 |
| PPO: + lingering penalty (`--stuck`) | 64% | 24% | 12% | 5.7 | 0.4 |
| PPO: + exp. stuck & wall clearance (`--reward exp_prox`) | 76% | 20% | 4% | 6.3 | 0.5 |
| PPO: + map hint (`--nav-hint`) | 82% | 18% | 0% | 6.2 | 0.5 |

![PPO learning curves](docs/figures/ppo_learning.png)

![doorway, final policies](docs/figures/ppo_doorway.gif)

What it shows:
- MPC wins on success and safety: it imagines each move before taking it and has a safety
  filter. PPO is ~10x cheaper per step but crashes in ~20% of tasks.
- The lidar-only policy's main failure was getting stuck behind walls (28% timeouts), e.g.
  circling on the wrong side of the doorway divider. Penalizing lingering cut timeouts to 12%,
  and the exponential version to 4%; on 40 doorway tasks, through-the-door success went 9/31 ->
  20/31 -> 19/31. Epsilon-greedy exploration at run time did not help (it turns "stuck" into
  "crash").
- Giving PPO the map hint helps most (82%, 28/31 through the door): the gap to MPC is largely
  map knowledge, not the learning method.
- Collisions stayed ~20% for every PPO variant, including the one with the wall-clearance
  penalty.

## Layout

```
configs/rooms/        room layouts (yaml): walls, named/colored objects, start, goal
sandbox/env/          car.py (bicycle model), room.py (geometry, collision, SDF, random rooms),
                      camera.py (raycaster), rc_env.py (gymnasium env)
sandbox/dynamics/     base.py (Observation / Rollout / DynamicsModel), bicycle.py (ground truth),
                      learned_state.py (MLP, numpy inference), train_mlp.py (torch training, open-loop eval)
sandbox/data/         logger.py (episode schema), dataset.py (loading, applied commands, windows)
models/               dynamics_mlp.npz (trained MLP, 150 KB)
sandbox/goals/        schema.py (Goal), geometry.py (goal distance)
sandbox/planner/      sampler.py, scorer.py, costmap.py, mpc.py, safety.py, runner.py
sandbox/viz/          rerun_viz.py (all Rerun drawing), topdown.py (PIL top-down raster)
sandbox/rl/           nav_env.py (RL env, rewards, PPOAgent), train_ppo.py (training, checkpoint eval, GIFs)
sandbox/evaluation.py the fixed eval task set + evaluate() shared by all scripts
scripts/              run_manual.py, run_mpc.py, evaluate.py, collect_data.py, train_dynamics.py,
                      data_scaling.py, slurm/ (cluster job scripts)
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
