# AGENTS.md

Guide for coding agents (and humans) working in this repo. `CLAUDE.md` imports this file.

## What this is

A software-only sandbox where a virtual 1/10-scale RC car plans by imagining futures:
sample candidate steering/throttle sequences, roll each through a **dynamics model**, score
the imagined futures, execute the first action of the best one, replan (MPC). The research
goal is to make the dynamics model a fine-tuned NVIDIA Cosmos 3 video world model; everything
before that exists so the planner, scorer and visualization are proven when it plugs in.

The work is in two stages: **PPO** (a policy learned with reinforcement learning, `sandbox/rl/`) and
**Cosmos** (planning by imagining futures with a swappable dynamics model, `sandbox/planner/` +
`sandbox/dynamics/`). The design spec (interfaces, data schema, metrics, per-stage checks) is in `docs/SPEC.md`;
measured results are in `README.md` and `docs/EXPERIMENTS.md`.

## The rule that matters most

The dynamics model sits behind one interface: `sandbox/dynamics/base.py`
(`Observation`, `Rollout`, `DynamicsModel.predict(obs, actions) -> Rollout`).
The planner, scorer, safety filter and visualizer must not change when the model is swapped
(bicycle -> learned MLP -> Cosmos 3 -> real car). If a change needs model-specific logic in
the planner, it's in the wrong place. Delay compensation, for example, lives in the planner
and works for any model.

## Commands

```bash
uv venv --python 3.13 .venv && uv pip install -e ".[manual,dev,learn]"   # setup
.venv/bin/python -m pytest -q                                        # all tests (~7 s)
.venv/bin/python scripts/evaluate.py                                 # 50-run eval table (~50 s)
.venv/bin/python scripts/run_manual.py --room living_room            # keyboard driving + Rerun
.venv/bin/python scripts/run_mpc.py --room dead_end --click          # autonomous MPC + Rerun, click goals
.venv/bin/python scripts/run_mpc.py --room dead_end --model mlp      # plan with the learned model
.venv/bin/python scripts/collect_data.py --episodes 400 --out episodes/train
.venv/bin/python scripts/train_dynamics.py --data episodes/train --val-data episodes/val
.venv/bin/python scripts/run_command.py "go to the red backpack" --room task_100003 --movers 2   # typed command
# cluster: scripts/slurm/surround_bench.sbatch (balls), replay_run.sbatch (real places), egowalk.sbatch (real people)
.venv/bin/python -m sandbox.rl.train_ppo --name lidar_map --nav-hint   # PPO baseline (+ --stuck / --reward exp_prox)
```

Use `.venv/bin/python` (the venv may not be activated). Room names: `corridor`, `corner`,
`doorway`, `dead_end`, `living_room`, `hallway_rooms`, `random`.

## Layout

```
configs/rooms/*.yaml     room layouts: walls, named/colored objects, start, goal
sandbox/env/             car.py (bicycle model), room.py (geometry, SDF, collision, random rooms,
                         task sampling), camera.py (raycaster), rc_env.py (gymnasium env)
sandbox/dynamics/        base.py (THE interface), bicycle.py (ground truth), learned_state.py (MLP),
                         train_mlp.py (training + open-loop eval), surround.py (360 deg scans: now / velocity /
                         learned / oracle), cosmos.py (video model; `history` = past frames it sees)
sandbox/worldmodel/      occupancy forecast: occupancy.py (model), train_occ.py (sim data, training), real_scans.py (EgoWalk)
sandbox/perception/      surround.py (the 256-distance scan, THE sensor hand-over point), dense_probe.py (sim pictures),
                         real_probe.py / depth_scan.py (real photos), odometry, own map, detector
sandbox/data/            logger.py (episode schema), dataset.py (applied commands, training windows)
models/                  trained model weights (small npz, committed)
sandbox/rl/              nav_env.py (RL env, reward presets, PPOAgent), train_ppo.py
sandbox/evaluation.py    fixed eval task set + evaluate(); use it for any new agent
outputs/                 eval tables, PPO runs (checkpoints, GIFs); git-ignored
sandbox/goals/           schema.py (Goal), geometry.py (goal distance), command.py (typed commands)
sandbox/planner/         sampler, scorer, costmap (geodesic cost-to-go + snap_goal), mpc, safety, runner
sandbox/viz/             rerun_viz.py (all Rerun drawing lives here), topdown.py (PIL raster)
scripts/                 run_manual.py, run_mpc.py, evaluate.py, collect_data.py, train_dynamics.py,
                         data_scaling.py
tests/                   pytest; one file per area + regression tests for logged bugs
docs/SPEC.md             the design spec (the two stages, interfaces, data schema, eval metrics)
docs/COMPUTE.md          Duke compute options (CS cluster, DCC, VCM) + scripts/slurm/ job scripts
docs/EXPERIMENTS.md      every design idea tried (esp. the user's): change, command, measured result
docs/BUGS.md             every bug fixed: symptom, cause, fix, verification, regression test
```

## Conventions

- Units: meters, radians, m/s. World frame x right, y up, heading CCW from +x.
- State vector `x, y, heading, speed, steer` at the rear axle (`STATE_FIELDS` in `car.py`).
- Actions `[steering, throttle]` in `[-1, 1]`; +steering = left, -throttle = reverse.
- 20 Hz control, 1-step actuation delay, servo/ESC lag. Noise off by default, on in eval.
- Collision: env uses the exact car rectangle; the planner uses a conservative 3-disc cover
  vs. `Room.sdf()`. Keep them consistent (a test checks the disc cover is conservative).
- Goal cost is the geodesic (drivable) distance from `GoalField`, not straight-line.
- `predict(obs, actions)` means "apply these commands starting now". The planner prepends
  in-flight commands (actuation delay); `obs.action_history` holds commands already applied.
  Learned models must only use inputs a real car has (no sim-only steering angle).
- Logged commands are what was *sent*; `dataset.py` shifts them by `delay_steps` to get what
  was *applied*. Compare models against per-episode car params (collection randomizes top speed).
- Rerun views have y down; `rerun_viz.py` flips y. Don't log to Rerun from anywhere else.
- Simple and readable over clever. Everything except Cosmos must run on a laptop CPU; GPU code
  stays behind the Cosmos model and the cluster scripts. If a library API is uncertain (Rerun,
  Cosmos), read its docs or inspect the installed package instead of guessing.

## Workflow rules

1. **One piece at a time.** Don't start the next piece of work until the current one passes its
   checks (see `docs/SPEC.md`). After each piece: run tests, run the demo, summarize what works
   and what doesn't, and stop for the user.
2. **Commit often**, in small working steps, with descriptive messages. Commits in this repo
   are authored with the repo-local git config (`user.email` is the owner's GitHub noreply address,
   set locally since the repo went public; don't change it).
3. **Every bug fix gets an entry in `docs/BUGS.md`** (symptom, cause, fix, verification,
   regression test, commit) and a regression test in `tests/`. Add it in the same commit as
   the fix, or right after.
4. **Every design idea gets an entry in `docs/EXPERIMENTS.md`** and stays in the code as an
   option (flag/config) with the old behavior as the default, so results stay comparable.
   Record the exact command and the measured before/after on the same tasks.
5. **Before committing planner/scorer/env changes:** `pytest -q` passes and `evaluate.py`
   doesn't regress. Update the README results table if numbers change.
6. **Reproduce before fixing.** For behavior bugs (car stalls, collides), write a short
   headless script that reproduces the exact scenario, find the root cause, then fix. The
   regression test should be that scenario.
7. **Verify visuals by looking at them.** Camera/top-down changes: render to PNG and check
   the image against the map geometry.

## Gotchas

- The repo lives in OneDrive; `.venv/` and `outputs/` are git-ignored but OneDrive still
  syncs them.
- `rerun-sdk` ships the viewer at `.venv/bin/rerun`; `RerunViz` finds it even when the venv
  isn't on PATH.
- The geodesic field is built once per goal (10-35 ms); that is the max planning time in eval.
- `snap_goal` moves point goals that are inside solids or hugging walls; any new way of
  setting goals (e.g. future language goals) must validate goals the same way.
