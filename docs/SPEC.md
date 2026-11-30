# RC Car World-Model Sandbox — Build Spec

The original build spec for this project (source of truth for phases and "Done when" checks).
Implementation notes that deviate from or refine it are in `AGENTS.md`, `README.md` and
`docs/BUGS.md`.

## What we're building

A software-only sandbox where a virtual RC car learns to drive and you can **watch every decision it makes**. No hardware in this project.

The car does not use a policy network to drive. Each step it:

1. Samples many candidate steering/throttle sequences
2. Rolls each one forward through a **dynamics model** (the "imagination")
3. Scores each imagined future (collisions, progress to goal, smoothness)
4. Executes only the first action of the best sequence, then replans (MPC)

The research goal is to eventually make the dynamics model a **fine-tuned NVIDIA Cosmos 3 world model** that predicts future camera frames from actions. Everything before that exists so the planner, scoring, and visualization are already proven by the time the big model plugs in.

**The one design rule that matters most:** the dynamics model sits behind a single interface. The planner, scorer, and visualizer must not change when we swap a hand-written physics model for a learned MLP or for Cosmos 3. A real RC car should later plug in the same way.

## How to work on this

- Build **one phase at a time**, in order. Don't start the next phase until the current one meets its "Done when" checks.
- After each phase: run the tests, run the demo, and stop to summarize what works and what doesn't before continuing.
- Keep everything runnable on a laptop CPU through Phase 4. GPU is only needed from Phase 5 on.
- Prefer simple and readable over clever. This is a research sandbox; we'll be changing it a lot.
- Do not download Cosmos weights or set up GPU tooling before Phase 5.
- If a library's API is uncertain (especially Cosmos 3), read its current docs or repo instead of guessing.

## Tech stack

| Part | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | ML ecosystem |
| Env API | `gymnasium` | Standard; lets us plug in RL later |
| Physics | Hand-written kinematic bicycle model (numpy) | Simple, fast, fully understood |
| First-person camera | Simple raycaster first; MuJoCo as an optional upgrade | World model needs images; raycaster has no heavy deps |
| Visualization | `rerun-sdk` (Rerun viewer) | Live 2D, images, paths, and time-series in one window, with timeline scrubbing |
| Learned models | PyTorch | |
| RL baseline | `stable-baselines3` (PPO) | Off-the-shelf comparison |
| Config | YAML + dataclasses | |
| Tests | `pytest` | |
| World model | NVIDIA Cosmos 3 (Phase 5+) | See Phase 5 |

## Core interfaces

```python
# dynamics/base.py
class DynamicsModel(Protocol):
    def predict(self, obs: Observation, actions: np.ndarray) -> Rollout:
        """actions: (N_candidates, H, 2) = [steering, throttle] in [-1, 1].
        Returns N imagined futures of length H."""

@dataclass
class Observation:
    state: CarState | None        # pose + speed (sim only; None on real car)
    image: np.ndarray | None      # first-person RGB frame
    t: float

@dataclass
class Rollout:
    states: np.ndarray | None     # (N, H, state_dim) if the model predicts state
    frames: np.ndarray | None     # (N, H, h, w, 3) if the model predicts video
    extras: dict                  # e.g. model confidence
```

- State-predicting models (bicycle, MLP) fill `states`.
- Video-predicting models (Cosmos) fill `frames`; the scorer then needs a **frame-to-state probe** (see Phase 5).
- `CarState` = x, y, heading, speed. Units: meters, radians, m/s.

```python
# goals/schema.py
@dataclass
class Goal:
    target: str | tuple[float, float]   # object name or a point
    relation: str = "at"                 # at | behind | facing | near | away_from
    tolerance_m: float = 0.3
    avoid: list[str] = field(default_factory=list)
    stop_at_goal: bool = True
```

The scorer only ever sees a `Goal` and a `Rollout`. Language never touches the motors.

## Car and world defaults

- 1/10-scale car: wheelbase ~0.26 m, max steer ~0.5 rad, max speed ~2 m/s (keep speeds low indoors, ~0.5–1 m/s).
- Kinematic bicycle update at 20 Hz; actions applied with a short delay and smoothing so control isn't unrealistically perfect.
- Optional noise on actions and state, on by default in evaluation.
- Rooms: corridors, corners, doorways, dead ends, scattered obstacles (boxes, circles for chair legs and backpacks). Named and colored objects so goals like "the red backpack" have something to point at.
- At least 5 room layouts in `configs/`, plus random room generation for training data.

## Phases

### Phase 1 — Sandbox + manual driving

- Bicycle model, rooms, collision checking against walls and obstacles
- First-person raycaster camera (low res is fine, e.g. 160×96, flat-shaded with object colors)
- Rerun view: top-down room with car, path trail, and the camera image side by side
- `run_manual.py`: drive with arrow keys

**Done when:** I can drive around every room layout, collisions are detected correctly, and the camera view matches what the car "should" see.

### Phase 2 — MPC planner with ground-truth dynamics

- Candidate generation: random sequences + smoothed noise around the previous best plan + a few hand-made primitives (hard left, straight, hard right, brake)
- Start with random shooting, then upgrade to MPPI
- Defaults to tune: 64 candidates, 2 s horizon (40 steps), replan every step
- Scorer cost terms: collision (huge), distance to goal, heading alignment for `relation`, proximity to obstacles, control smoothness, speed limit
- Safety filter after the planner: clamp actions, emergency stop if the next step is predicted to collide
- **Visualization (the main show):** every candidate path drawn each step, colored by score; best path highlighted; executed trail; cost breakdown plotted over time
- Click or config to set goal point

**Done when:** the car reaches goals across all rooms without collisions in ≥90% of 50 randomized runs, and the visualization makes it obvious why it chose each path.

### Phase 3 — Learn the dynamics

- `collect_data.py`: generate episodes using a mix of MPC driving, noisy MPC, and random exploration (include near-misses and collisions so the model sees failure)
- Train a small MLP: (state, action) → next state delta, rolled out autoregressively over the horizon
- Evaluate open-loop: predicted vs. true trajectory error at 0.5 s, 1 s, 2 s
- Run MPC with the learned model and compare against Phase 2
- Viz: show ground-truth future and learned-model future overlaid for the chosen plan
- Training curve: closed-loop success rate vs. amount of training data (this is the "watch it learn" plot)

**Done when:** learned-model MPC gets within ~10 points of ground-truth MPC success rate, and the data-scaling plot exists.

### Phase 4 — RL baseline (optional but useful)

- Wrap the env for PPO with stable-baselines3 (observation = state + goal-relative vector; later try image input)
- Train in the same rooms; record videos of the policy improving at checkpoints
- Compare against MPC on the same evaluation set

**Done when:** we have one table comparing ground-truth MPC, learned-dynamics MPC, and PPO.

### Phase 5 — Cosmos 3 as the world model (GPU)

**Model facts (verify against current docs before coding):**
- Use NVIDIA Cosmos 3 from the official repo `github.com/NVIDIA/Cosmos` and the Cosmos Framework. The older Cosmos-Predict2.5 repo is no longer maintained.
- Start with **Cosmos3-Edge (4B)** for speed; Cosmos3-Nano (16B) only if Edge quality is too poor.
- Use **forward-dynamics mode**: image + action chunk in, predicted video out.
- Cosmos 3 has a built-in autonomous-vehicle action domain (`av`, 9D). Read the forward-dynamics cookbook to find exactly what the 9 dimensions are. Convert our steering/throttle sequences to an ego-motion trajectory with the bicycle model, then map that into the AV format. Do not invent the layout.
- Edge supports 256p or 480p, 12–30 fps, 50–150 frames. Use 256p and short clips.
- Expect seconds per rollout, not milliseconds. Planning will be stop-and-think-and-go at first.

**Steps:**
1. Write `cosmos.py` implementing `DynamicsModel` via the Diffusers or vLLM-Omni path.
2. **Zero-shot test:** feed sandbox camera frames + recorded actions, compare predicted vs. actual frames.
3. **Frame-to-state probe:** train a small CNN on sandbox data that maps a frame to car pose relative to the room (and/or obstacle distances). The scorer uses this on predicted frames.
4. **Fine-tune** on sandbox driving logs. Adapt NVIDIA's 8×H100 recipes for a single 80 GB GPU using LoRA, 256p, short clips, gradient checkpointing, bf16. Run a short pilot (~1,000 steps), measure time per step in the first 50–100 steps, then decide whether to continue.
5. Run MPC with Cosmos using fewer candidates (e.g. 8–16) and short horizons. Pause the sim while the model thinks.
6. **Dream view** in Rerun: real camera frame next to each candidate's imagined video, labeled with its score; chosen one highlighted.

**Done when:** we can report zero-shot vs. fine-tuned prediction quality, and show at least one room where Cosmos-based MPC reaches a goal without collisions.

**Note:** the sandbox's raycast visuals are very different from Cosmos's training data. If zero-shot is useless, upgrade the camera to MuJoCo rendering with textures before concluding anything.

### Phase 6 — Natural-language goals

- `parser.py`: send the user's sentence + list of named objects in the room to an LLM; get back a `Goal` as JSON; validate against the schema; reject anything invalid
- Support at least: "go to the red backpack", "park behind the box", "go stare at the backpack" (relation = facing), "find the nearest red object", "hide behind something" (pick an object that blocks line of sight from a chosen point)
- Text box or CLI prompt that updates the goal live during a run
- Viz shows the parsed `Goal` on screen next to the car

**Done when:** all example commands above produce sensible goals and the car completes them using the Phase 2 or 3 planner.

## Data schema (per episode)

```
episodes/<episode_id>/
  meta.json          # room id, seed, car params, goal, policy used, outcome
  frames/000000.png  # first-person RGB
  steps.parquet      # one row per step
```

| Column | Type | Notes |
|---|---|---|
| t | float | seconds since start |
| steering, throttle | float | commanded, in [-1, 1] |
| x, y, heading, speed | float | ground-truth state |
| collided | bool | |
| goal_dist | float | |
| frame_idx | int | links to frames/ |

Same schema will be used for the real car later (state columns then come from external tracking).

## Evaluation

| Metric | What it tells us |
|---|---|
| Success rate (reached goal, no collision) | Does it work |
| Collision rate | Is it safe |
| Time to goal | Is it efficient |
| Open-loop trajectory error at 0.5/1/2 s | Is the dynamics model accurate |
| Frame error (LPIPS, PSNR) for video models | Is Cosmos's prediction any good |
| Probe-recovered pose error on predicted frames | Do imagined futures move the car the right way (action consistency) |
| Planning time per step | Is it practical |

`evaluate.py` runs a fixed set of rooms × seeds × goals and writes one results table comparing all dynamics models and the PPO baseline.

## Out of scope for now

- Real hardware, ROS, motor drivers
- 3D game engines (Isaac Sim, CARLA, Unity)
- Multi-car or moving obstacles (add later as a stretch: "go investigate whatever just moved")
