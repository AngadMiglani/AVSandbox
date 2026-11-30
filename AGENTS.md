# AGENTS.md

Guide for coding agents (and humans) working in this repo. `CLAUDE.md` imports this file.

## What this is

A software-only sandbox where a virtual 1/10-scale RC car plans by imagining futures:
sample candidate steering/throttle sequences, roll each through a **dynamics model**, score
the imagined futures, execute the first action of the best one, replan (MPC). The research
goal is to make the dynamics model a fine-tuned NVIDIA Cosmos 3 video world model; everything
before that exists so the planner, scorer and visualization are proven when it plugs in.

The full build spec (phases 1-6 and their "Done when" checks) is in `docs/SPEC.md`.
Current status is the table at the top of `README.md`.

## The rule that matters most

The dynamics model sits behind one interface: `sandbox/dynamics/base.py`
(`Observation`, `Rollout`, `DynamicsModel.predict(obs, actions) -> Rollout`).
The planner, scorer, safety filter and visualizer must not change when the model is swapped
(bicycle -> learned MLP -> Cosmos 3 -> real car). If a change needs model-specific logic in
the planner, it's in the wrong place. Delay compensation, for example, lives in the planner
and works for any model.

## Commands

```bash
uv venv --python 3.13 .venv && uv pip install -e ".[manual,dev]"   # setup
.venv/bin/python -m pytest -q                                        # all tests (~7 s)
.venv/bin/python scripts/evaluate.py                                 # 50-run eval table (~50 s)
.venv/bin/python scripts/run_manual.py --room living_room            # keyboard driving + Rerun
.venv/bin/python scripts/run_mpc.py --room dead_end --click          # autonomous MPC + Rerun, click goals
```

Use `.venv/bin/python` (the venv may not be activated). Room names: `corridor`, `corner`,
`doorway`, `dead_end`, `living_room`, `hallway_rooms`, `random`.

## Layout

```
configs/rooms/*.yaml     room layouts: walls, named/colored objects, start, goal
sandbox/env/             car.py (bicycle model), room.py (geometry, SDF, collision, random rooms,
                         task sampling), camera.py (raycaster), rc_env.py (gymnasium env)
sandbox/dynamics/        base.py (THE interface), bicycle.py (ground truth)
sandbox/goals/           schema.py (Goal), geometry.py (goal distance)
sandbox/planner/         sampler, scorer, costmap (geodesic cost-to-go + snap_goal), mpc, safety, runner
sandbox/viz/             rerun_viz.py (all Rerun drawing lives here), topdown.py (PIL raster)
scripts/                 run_manual.py, run_mpc.py, evaluate.py
tests/                   pytest; one file per area + regression tests for logged bugs
docs/SPEC.md             the build spec (phases, interfaces, data schema, eval metrics)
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
- Rerun views have y down; `rerun_viz.py` flips y. Don't log to Rerun from anywhere else.
- Simple and readable over clever. CPU-only through Phase 4; no GPU tooling or Cosmos
  weights before Phase 5. If a library API is uncertain (Rerun, Cosmos), read its docs or
  inspect the installed package instead of guessing.

## Workflow rules

1. **One phase at a time.** Don't start the next phase until the current one meets its
   "Done when" checks. After each phase: run tests, run the demo, summarize what works and
   what doesn't, and stop for the user.
2. **Commit often**, in small working steps, with descriptive messages. Commits in this repo
   are authored with the repo-local git config (`user.email` is set locally; don't change it).
3. **Every bug fix gets an entry in `docs/BUGS.md`** (symptom, cause, fix, verification,
   regression test, commit) and a regression test in `tests/`. Add it in the same commit as
   the fix, or right after.
4. **Before committing planner/scorer/env changes:** `pytest -q` passes and `evaluate.py`
   doesn't regress. Update the README results table if numbers change.
5. **Reproduce before fixing.** For behavior bugs (car stalls, collides), write a short
   headless script that reproduces the exact scenario, find the root cause, then fix. The
   regression test should be that scenario.
6. **Verify visuals by looking at them.** Camera/top-down changes: render to PNG and check
   the image against the map geometry.

## Gotchas

- The repo lives in OneDrive; `.venv/` and `outputs/` are git-ignored but OneDrive still
  syncs them.
- `rerun-sdk` ships the viewer at `.venv/bin/rerun`; `RerunViz` finds it even when the venv
  isn't on PATH.
- The geodesic field is built once per goal (10-35 ms); that is the max planning time in eval.
- `snap_goal` moves point goals that are inside solids or hugging walls; any new way of
  setting goals (Phase 6 language goals) must validate goals the same way.
