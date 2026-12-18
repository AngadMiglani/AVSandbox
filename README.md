# RC Car World-Model Sandbox

A software-only sandbox for a virtual 1/10-scale self-driving RC car, used to compare two ways of learning to drive:

- **PPO:** a policy network learns, by trial and error, to map what the car senses straight to steering and throttle.
- **Cosmos:** the car plans by *imagining* futures. It samples candidate steering/throttle sequences, rolls each one
  through a dynamics model, scores the imagined futures, executes the first action of the best one, and replans
  (sampling MPC / MPPI). The dynamics model sits behind one interface (`sandbox/dynamics/base.py`), so a hand-written
  bicycle model, a learned MLP, NVIDIA's Cosmos 3 video world model, or a real car can be swapped in without
  touching the planner, scorer or visualizer.

MIT licensed ([LICENSE](LICENSE)). Docs: [SPEC](docs/SPEC.md) (design and interfaces),
[EXPERIMENTS](docs/EXPERIMENTS.md) (every idea tried, with measured results), [BUGS](docs/BUGS.md) (every bug fixed
and why), [COSMOS](docs/COSMOS.md) (Cosmos 3 facts and fine-tuning), [NUREC](docs/NUREC.md) (real reconstructed street
scenes), [COMPUTE](docs/COMPUTE.md) (running on Duke's clusters),
[AGENTS](AGENTS.md) (guide for coding agents).

## Where it stands (2026-12-17)

The car now drives among moving things. It looks all around (360 deg of distances), and a small world model (1.5 M parameters,
23 ms on a laptop CPU) forecasts which floor will be taken for the next 2 s. It learns from the car's own later scans, so
driving around makes its training data. The planner is unchanged. Success with the same car and planner, when it assumes...

| test | nothing moves | plain physics | **the forecast** | perfect foresight |
|---|---|---|---|---|
| sandbox rooms, two rolling balls (200 tasks) | 43% | 64% | **82%** | 80% |
| real places with real people's recorded paths (110 drives, unseen days) | 47% | 51% | **65%** | 74% |

On 200 fresh ball tasks, run once after the model was picked and seeing only the sandbox's pictures: 51% -> **74%** (perfect
foresight 72%). In the real places it hits 14 people instead of 38. It is still a simulated car, and recorded people don't step aside.
Distances must be good to ~10%: from photos alone (~25% error) little of the gain is left, so a real car needs a lidar or depth cameras.
A forecast trained with photo-like distance errors (`models/occ_forecast_robust.pt`) holds up better (55% instead of 42% at 25%
error in the real places), but is not clearly better than assuming nothing moves (49%) there.

**Next step:** put it on a real car: the RC car, a 2D lidar (for example an RPLIDAR C1, ~$70, ±3 cm, 10 scans/s), a camera
for finding objects, and a small onboard computer. The forecast runs on a CPU, so no GPU is needed on the car.

**Cosmos** had been shown a single still picture, so it couldn't know how anything moves. Shown 0.9 s of video and retrained, it
puts a rolling ball in the right place 72% of the time up to 1 s ahead (before: 31%). On real people, even fine-tuned, it finds 22% of them 1-2 s
ahead (assuming nothing moves: 24%, the small forecast: 67%). Details: [EXPERIMENTS #20-#25](docs/EXPERIMENTS.md), [COSMOS](docs/COSMOS.md).

```bash
python scripts/run_command.py "go to the red backpack, wait 2 seconds, then come back" --room task_100003 --movers 2
```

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

Renders of the real NuRec street scenes are not included: NVIDIA's dataset license doesn't allow redistributing them.

## How it works now: see all around, forecast, plan

The car that drives among moving things. The planner, scorer and safety brake are the same as everywhere else in this
repo; only what the car sees, and how it imagines the next 2 s, are new.

```mermaid
flowchart LR
    subgraph IN["Inputs: on-board sensors only"]
        SCAN["360 deg scan<br/>256 distances (four 90 deg cameras<br/>via the dense probe, or a lidar)"]
        ODO["wheel encoder + gyro"]
        CMD["typed command<br/>'go to the red backpack, then come back'"]
    end
    subgraph WM["World model (1.5 M params, 23 ms on CPU)"]
        FC["occupancy forecast<br/>last 0.8 s of scans -> 10 maps<br/>of taken floor, 0.2 ... 2.0 s ahead"]
    end
    subgraph PLAN["Planning: sampling MPC"]
        SAMP["96 candidate plans x 2 s"]
        SCORE["cost: each plan checked against<br/>the forecast map at the matching time"]
        SAFE["safety brake"]
    end
    OUT["steering, throttle"]
    SCAN --> FC --> SCORE
    ODO --> SAMP
    CMD --> SAMP --> SCORE --> SAFE --> OUT
```

| step | what | code |
|---|---|---|
| sense | 256 distances all around; in the sandbox from four rendered 90 deg pictures (`models/dense_probe.pt`), on a real car best from a lidar | `perception/surround.py`, `perception/dense_probe.py` |
| forecast | which floor will be taken 0.2 ... 2.0 s ahead (5 cm cells). Learns from the car's own later scans, so no labels are needed; one forecast serves all 96 plans because what *else* moves hardly depends on the plan | `worldmodel/occupancy.py`, `worldmodel/train_occ.py` |
| compare | the same slot can hold "nothing moves", "plain physics" (things keep their speed), the forecast, or perfect foresight | `dynamics/surround.py` |
| plan | the MPC, scorer and safety brake used by every model here | `planner/` |
| command | a sentence becomes steps (go to / find / follow, come back, wait, forward N m); a sentence it can't parse is refused | `goals/command.py` |

## Earlier: the camera-only stack

The camera-only car, from sensors to motor commands. The loop runs at 20 Hz; with Cosmos the plan is recomputed
every 0.5 s. No floor plan, goal coordinates or GPS reach the car.

```mermaid
flowchart LR
    subgraph IN["Inputs: on-board sensors only"]
        CAM["RGB camera<br/>832x480, 90° FOV, 12 cm high"]
        ODO["wheel encoder + gyro"]
        GOAL["goal as text<br/>'red backpack'"]
    end
    subgraph PER["Perception"]
        DR["1 dead reckoning<br/>pose in its own start frame"]
        PROBE["2 clearance probe (CNN)<br/>frame -> 9 ray distances + front clearance"]
        DET["4 OWLv2 detector<br/>+ ground-plane back-projection"]
    end
    subgraph MAP["Memory"]
        GRID["3 occupancy grid (log-odds)<br/>free / obstacle / unknown"]
        TGT{"goal found?"}
        FRONT["frontier exploration<br/>+ Dijkstra path"]
    end
    subgraph PLAN["Planning: sampling MPC"]
        SAMP["5 sampler<br/>12 plans x 2 s"]
        WM["6 world model<br/>bicycle poses + Cosmos3-Edge video<br/>(or its distilled student)"]
        SCORE["7 cost function<br/>collisions: real + imagined frames + own map<br/>goal progress, smoothness, speed"]
        SAFE["8 safety filter"]
    end
    OUT["steering, throttle"]

    ODO --> DR
    CAM --> PROBE --> GRID
    DR --> GRID
    CAM --> DET --> TGT
    GOAL --> DET
    GRID --> TGT
    TGT -- "yes: go to it" --> SAMP
    TGT -- "no: explore" --> FRONT --> SAMP
    SAMP --> WM --> SCORE --> SAFE --> OUT
    CAM --> WM
    PROBE -. "reads imagined frames" .- WM
    GRID --> SCORE
```

| step | what | model / method | code |
|---|---|---|---|
| 1 | where am I | dead reckoning: integrate encoder speed + gyro yaw rate (with scale error, bias, noise) | `perception/odometry.py` |
| 2 | what's around me | **clearance probe**: small CNN regressor, trained on 30k sim frames (labels ray-cast from the room) | `probe.py` |
| 3 | remember it | log-odds occupancy grid in the car's own frame | `perception/occupancy.py` |
| 4 | where's the goal | **OWLv2** open-vocabulary detector (Apache-2.0); not found -> frontier exploration + Dijkstra | `perception/detector.py`, `planner/explore.py` |
| 5 | options | random-shooting MPC (MPPI available): 12 sequences, primitives + noise + random; actuation-delay compensation | `planner/sampler.py`, `mpc.py` |
| 6 | imagine each option | kinematic **bicycle model** (poses) + **Cosmos3-Edge** (4B action-conditioned video diffusion, fine-tuned on our clips; 4 denoising steps, top-6 candidates) or its **distilled student** (small CNN, ~4,000x faster) | `dynamics/` |
| 7 | pick the best | cost function; collisions by disc cover vs obstacle points from the real frame, the imagined frames and the car's own map | `planner/scorer.py` |
| 8 | stay safe | cut throttle if front clearance < 5 cm | `planner/safety.py` |

**The experiment:** the identical stack with vs. without step 6's imagination, in rooms the models never saw:
does imagining the future help when the car only sees part of the world?

## PPO vs. MPPI

Both drive the same car on the same 50 seeded evaluation tasks (6 hand-made rooms plus random rooms, random start,
a reachable goal at least 1.5 m away, sensor and action noise on).

| | PPO (`sandbox/rl/`) | MPPI / sampling MPC (`sandbox/planner/`) |
|---|---|---|
| How it decides | a trained network maps the observation straight to `[steering, throttle]` | every step: sample 64 candidate 2 s plans, imagine each with a dynamics model, score them, execute the first action of the best (MPPI blends the good ones), replan |
| What it gets | 16 range rays (a cheap lidar), goal direction and distance, speed, previous command; optionally the map's which-way hint (`--nav-hint`) | the dynamics model's predictions plus a cost: collisions against the room's floor plan, shortest drivable distance to the goal, smoothness, speed. Camera-only variants replace the floor plan with what the camera sees (#9, #11) |
| Training | ~2M environment steps per run (~10-20 min on 4 CPU cores); behavior depends heavily on the reward | none for the planner; the dynamics model is either known physics or learned from logged driving (1 min of driving was enough for the MLP) |
| Safety | none built in | a safety filter cuts throttle if the next steps are predicted to collide |
| Cost per step | ~0.4-0.5 ms | ~4-8 ms (bicycle / MLP); seconds per candidate with a video model like Cosmos |
| Explainable | no | yes: every candidate, its predicted future and its cost breakdown are drawn in Rerun |

**Measured** (same 50 tasks; one training seed per PPO variant, so differences under ~10 points are within noise):

| agent | success | collision | timeout | time to goal (s) | ms / step |
|---|---|---|---|---|---|
| MPPI + true physics (bicycle) | 100% | 0% | 0% | 6.6 | 3.9 |
| MPPI + learned MLP | 100% | 0% | 0% | 6.6 | 7.5 |
| random shooting + true physics | 100% | 0% | 0% | 6.4 | 2.9 |
| PPO: lidar, original reward | 52% | 20% | 28% | 9.3 | 0.4 |
| PPO: + lingering penalty (`--stuck`) | 64% | 24% | 12% | 5.7 | 0.4 |
| PPO: + exp. stuck & wall clearance (`--reward exp_prox`) | 76% | 20% | 4% | 6.3 | 0.5 |
| PPO: + map hint (`--nav-hint`) | 82% | 18% | 0% | 6.2 | 0.5 |

![PPO learning curves](docs/figures/ppo_learning.png)

![doorway, final policies](docs/figures/ppo_doorway.gif)

What it shows:
- MPC wins on success and safety: it imagines each move before taking it and has a safety filter. PPO is ~10x cheaper
  per step but crashes in ~20% of tasks, for every reward variant.
- The lidar-only policy mostly failed by getting stuck behind walls (28% timeouts), e.g. circling on the wrong side of
  the doorway divider. Reward shaping cut timeouts to 4%; the map hint removed them (doorway: 28/31 through the door).
  So most of the gap to MPC is map knowledge, not the learning method.
- That map knowledge is also why MPC scores 100%: it uses the floor plan. Without it, driving from the camera alone,
  the same planner reaches 2/6 rooms reacting to the current frame and 3/6 with perfect imagination of each plan's
  future ([EXPERIMENTS #9](docs/EXPERIMENTS.md)). That gap is what a world model like Cosmos is meant to close.

### PPO reward functions

Per-step reward = progress toward the goal (geodesic distance) - a time cost - penalties, plus a bonus on reaching the
goal. Presets in `sandbox/rl/nav_env.py` (`REWARDS`); details and runs in [EXPERIMENTS #1-#4](docs/EXPERIMENTS.md).

| preset / flag | terms | idea | 50-task success |
|---|---|---|---|
| `default` | +2 per m of progress, -0.005 per step, -5 collision, +5 goal | the original reward | 52% |
| `stuck` (`--stuck`) | default, collision -10, -0.02 per step after 2 s without a new best distance, episode cut after 15 s without progress; the observation gains a stuck timer | make lingering cost something (worst case 6.5 < the collision penalty, so crashing on purpose never pays) | 64% |
| `exp_prox` (`--reward exp_prox`) | as `stuck`, but the no-progress penalty doubles every 2.5 s, plus up to -0.05 per step for the car's outline within 15 cm of a solid | punish being stuck harder the longer it lasts, and hugging walls | 76% |
| `default` + `--nav-hint` | default reward; the observation adds the direction and value of the map's shortest-path cost | an information change, not a reward change | 82% |
| `--epsilon` (run time) | default reward; random action bursts while driving | escape being wedged | no real gain (0.05 best, within noise) |

## The Cosmos stage: planning by imagining

How a planning step works (`sandbox/planner/`):

1. **sampler:** candidates over a 2 s horizon (40 steps at 20 Hz): the warm-started previous plan, smooth noise
   around it, random smooth sequences, and fixed primitives (hard left/right, straight, brake, reverse).
2. **dynamics model:** imagines each candidate. Commands already sent but not yet applied (actuation delay) are
   prepended first, so predictions match reality.
3. **scorer:** collision (huge), goal progress (shortest drivable distance), heading (for `facing` goals),
   proximity to obstacles, smoothness, speed limit and stopping at the goal.
4. **mpc:** `random` takes the best candidate; `mppi` blends candidates by softmax(-cost) and keeps the blend only if
   its own imagined future scores better than the best sample.
5. **safety:** clamp, limit steering slew, and cut throttle if holding the action is predicted to collide.

The dynamics models tried, all through the same interface:

| model | what it predicts | result |
|---|---|---|
| bicycle (`dynamics/bicycle.py`) | states, exact physics | 100% on the 50 tasks |
| learned MLP (`dynamics/learned_state.py`) | states; trained on 51 min of logged driving, using only inputs a real car has | 100%; open-loop error 1.4 / 2.9 / 6.4 cm at 0.5 / 1 / 2 s (true physics: 0.9 / 1.4 / 2.5 cm) |
| Cosmos 3 (`dynamics/cosmos.py`) | camera video for each candidate; a small CNN probe reads obstacle distances from the imagined frames | zero-shot, camera only: 1/6 rooms (below no imagination, 2/6). With the floor plan it reached the corridor goal, but there the map made the decisions. Shown 0.9 s of video (`history`) and fine-tuned: right on rolling balls up to 1 s ahead, not on real people. [COSMOS](docs/COSMOS.md) |
| occupancy forecast (`dynamics/surround.py`, `--condition learned`) | which floor around the car will be taken over the next 2 s, from 360 deg scans | sandbox balls 43% -> 82% (200 tasks), real places 47% -> 65% (110 drives); see *Where it stands* |

### How the car sees obstacles: the probe

Without a floor plan, the car's only obstacle sense is the **probe** (`sandbox/probe.py`, weights `models/probe.pt`):
a small CNN (4 conv blocks) that turns **one camera frame** (shrunk to 160x96) into 10 numbers:

- **9 distances**, one per direction across the camera's 90° view, left to right: how far until an obstacle
  (up to 3 m; 3.0 = nothing in range),
- **front clearance**: how close the nearest obstacle is to the front half of the car's outline.

It is trained on 30,000 random sim frames, with the true distances computed from the room geometry as labels (the
map is used only to make training labels; the car never sees it). Below: the camera frame (left) and the probe's 9
readings drawn on the map for you (right; red dot = obstacle hit). Rays 1-4 on the table are within 1-5 cm of the
truth; ray 5 looks past the table's corner (2.20 m predicted, 1.18 m true): edges and corners are where it slips.

![probe: camera frame to 9 obstacle distances](media/probe_explained.png)

The same probe reads both the real camera frame (every camera-only car) and the frames Cosmos *imagines* along each
candidate plan, so with and without imagination differ only in whether the car gets to see predicted futures. Cosmos
can only help as much as the probe can read its video, which is why realistic rooms need a probe trained on
realistic frames ([EXPERIMENTS #13](docs/EXPERIMENTS.md)).

**Watch it learn** (`docs/figures/data_scaling.png`): a fresh MLP trained on the first N logged episodes, then used by
MPPI on the 50 tasks. Closed-loop success saturates by ~1 minute of driving.

![data scaling](docs/figures/data_scaling.png)

**Camera-only driving** ([EXPERIMENTS #9](docs/EXPERIMENTS.md)): same planner, but no floor plan reaches the
decision. 6 rooms, 40 s limit:

| condition | success | collisions |
|---|---|---|
| floor plan + route (the planner above) | 6/6 | 0 |
| floor plan, straight-line goal | 4/6 | 0 |
| camera, no imagination (reacts to the current frame) | 2/6 | 0 |
| camera + perfect imagination (each plan's future rendered exactly) | 3/6 | 1 |
| camera + Cosmos3-Edge zero-shot | 1/6 | 0 |

**Finding an object with no map, coordinates or GPS** ([EXPERIMENTS #11](docs/EXPERIMENTS.md)): the car tracks its
own position from simulated wheel and gyro readings, builds its own map from the camera, explores the edge of what
it has seen, and drives to the red backpack once a detector finds it (OWLv2, Apache-2.0). No imagination: 3/6 rooms,
then **5/6 with 0 collisions** once plans are also checked against the car's own map
([BUGS #17](docs/BUGS.md): it had backed into a table it couldn't see).

## Main bug fixes

Behavior bugs found while driving the demos, each reproduced headlessly first and covered by a regression test:

- [Car parked on the wrong side of a thin wall from the goal](docs/BUGS.md#7-car-parks-on-the-wrong-side-of-a-thin-wall-from-the-goal):
  the shortest-path field leaked across walls; goal cells now have to *see* the goal.
- [Car parked forever short of a goal clicked inside or against a wall](docs/BUGS.md#6-car-parks-forever-short-of-a-goal-clicked-inside-or-against-a-wall):
  impossible goals are now moved to the nearest spot the car can reach (`snap_goal`).
- [Planner ignored the one-step actuation delay and clipped obstacles](docs/BUGS.md#4-planner-ignores-the-one-step-actuation-delay-clips-obstacles):
  commands in flight are now prepended to every imagined plan.
- [Car froze when it started inside the collision safety margin](docs/BUGS.md#5-car-freezes-when-it-starts-inside-the-collision-safety-margin):
  a start inside the margin no longer makes every plan a "collision"; only going deeper counts.
- [Straight-line goal drove the camera-only car into the goal object](docs/BUGS.md#13-straight-line-goal-drove-the-car-into-the-goal-object):
  object goals now stop short of the object.
- [Cosmos was shown one still frame, so it could never know how fast a ball rolls](docs/BUGS.md#22-cosmos-was-shown-one-still-frame-so-it-could-never-know-how-fast-a-ball-rolls):
  it now sees the last 0.9 s of video.
- [Cosmos fine-tune crashed at step 1000](docs/BUGS.md#11-10k-step-fine-tune-crashed-at-step-1000-lr-schedule-ran-out):
  the learning-rate schedule is now stretched to the run length.

## Quick start

```bash
uv venv --python 3.13 .venv
uv pip install -e ".[manual,dev,learn,rl]"
source .venv/bin/activate
pytest
```

Everything except Cosmos runs on a laptop CPU. Cosmos needs a large GPU ([COMPUTE](docs/COMPUTE.md)).

```bash
python scripts/run_manual.py --room living_room            # drive with the keyboard (pygame + Rerun)
python scripts/run_mpc.py --room dead_end                  # watch MPPI plan in Rerun
python scripts/run_mpc.py --room hallway_rooms --click     # click the map to set goals live
python scripts/evaluate.py                                 # the 50-task table (~50 s)

python scripts/collect_data.py --episodes 400 --out episodes/train          # log driving for the MLP
python scripts/train_dynamics.py --data episodes/train --val-data episodes/val
python scripts/run_mpc.py --room dead_end --model mlp                       # plan with the learned model

python -m sandbox.rl.train_ppo --name lidar_map --nav-hint                  # train PPO (~10-20 min)
python scripts/run_mpc.py --room doorway --policy outputs/ppo/lidar_map/final.zip --click

python scripts/camera_only.py                                               # camera-only comparison (#9)
python scripts/camera_only.py --conditions camera_reactive --goal object --seconds 120   # find the backpack (#11)

# the world-model car (EXPERIMENTS #21-#25)
python scripts/run_command.py "go to the red backpack, wait 2 seconds, then come back" --room task_100003 --movers 2 \
    --video outputs/demo/cmd_movers.mp4                                     # typed command among rolling balls
python scripts/camera_only.py --tasks 20 --task-seed 100000 --detector color --movers 2 \
    --conditions surround_learned                                           # ball tasks (surround_now / _oracle to compare)
python -m sandbox.worldmodel.train_occ data --n 1000 --out outputs/occ/sim_val --seed 900000   # forecast training data
```

Real-place drives (EgoWalk recordings) and the 200-task benchmarks run on the cluster:
`scripts/slurm/replay_run.sbatch`, `surround_bench.sbatch`, `occ_train.sbatch` ([COMPUTE](docs/COMPUTE.md)).

Driving keys: arrows steer/throttle, space brakes, `N`/`P` cycle rooms, `G` random room, `R` reset, `B` toggles
bump vs. terminate-on-collision, `[`/`]` change max throttle, click the map to set a goal. In Rerun, every step shows
all imagined candidate paths (green = low cost, orange = high, faint red = predicted collision), the chosen plan
(blue), the executed trail, and a cost-breakdown plot you can scrub through.

Rooms: `corridor`, `corner`, `doorway`, `dead_end`, `living_room`, `hallway_rooms` (`configs/rooms/`), plus `random`.

## Layout

```
configs/rooms/        room layouts (yaml): walls, named/colored objects, start, goal
sandbox/env/          car.py (bicycle model), room.py (geometry, collision, SDF, random rooms),
                      camera.py (raycaster), rc_env.py (gymnasium env)
sandbox/dynamics/     base.py (THE interface), bicycle.py, learned_state.py (MLP), cosmos.py (Cosmos 3),
                      reactive.py (camera, no imagination), surround.py (what moves next: nothing / physics / forecast)
sandbox/worldmodel/   occupancy forecast: model, training data, training (sandbox and real scans)
sandbox/planner/      sampler, scorer, costmap (shortest drivable distance), mpc, safety, runner,
                      explore.py (find an object with no map)
sandbox/perception/   odometry, the car's own map, object detector, 360 deg scan, distances from photos
sandbox/goals/        goals and typed commands
sandbox/rl/           nav_env.py (RL env, reward presets), train_ppo.py
sandbox/probe.py      CNN: camera frame -> obstacle distances
sandbox/data/         episode logging and training windows
sandbox/nurec/        client for NVIDIA's NuRec renderer (real street scenes)
sandbox/viz/          Rerun drawing, top-down raster, dream view
sandbox/evaluation.py the fixed 50-task evaluation set
cosmos_ft/            Cosmos 3 fine-tuning recipe for sandbox clips
scripts/              demos, evaluation, data collection, training, slurm/ (cluster jobs)
models/               small trained weights (MLP, probes, occupancy forecast incl. the error-robust one)
tests/                pytest; one file per area + regression tests for logged bugs
```

## Conventions

- World frame: meters, x right, y up, heading in radians counter-clockwise from +x.
- State: `x, y, heading, speed, steer` at the rear axle; `steer` is the actual front-wheel angle, which lags the command.
- Actions: `[steering, throttle]` in `[-1, 1]`; positive steering turns left, negative throttle reverses.
- Car: wheelbase 0.26 m, 0.40 x 0.20 m body, max steer 0.5 rad, max speed 1.0 m/s indoors, 20 Hz control, 1-step
  actuation delay, steering and speed lag. Noise is off by default and on in evaluation.
- Collisions: the env tests the exact body rectangle; the planner uses a conservative 3-disc cover against the room's
  signed-distance field (a test checks the cover is conservative).
