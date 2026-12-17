# Experiments log

Ideas tried in this sandbox, what was changed, and what was measured. Every idea stays in the
code as an option (never silently replacing the default), so results remain comparable.
Bugs go in `docs/BUGS.md`; this file is for design ideas and their outcomes.

| # | Date | Idea | Where (option) | Status |
|---|---|---|---|---|
| 25 | 2026-12-17 | How good do the distances have to be? (lidar vs photos) | `egowalk_replay.py --range-error`, `train_occ.py --range-error`, `perception/real_probe.py`, `perception/depth_scan.py` | up to ~10% error fine; photo-level error (25%) removes most of the gain (retrained: 42 -> 55%) -> measure distance |
| 24 | 2026-12-17 | Drive through real places with real people's recorded paths | `scripts/egowalk_replay.py` | **nothing moves 47% -> forecast 65%** (perfect foresight 74%), people hit 38 -> 14 |
| 23 | 2026-12-17 | Typed commands: "go to the red backpack, wait 3 seconds, then come back" | `scripts/run_command.py`, `sandbox/goals/command.py` | works in the sandbox; refuses what it doesn't understand |
| 22 | 2026-12-17 | Real people on real video: where will they be in 1-2 s? | `scripts/egowalk_eval.py`, `train_occ.py --real` | forecast 67%, nothing moves 24%, Cosmos 14% (stock) / 22% (fine-tuned) |
| 21 | 2026-12-17 | 360 deg cameras + a small world model that forecasts where everything will be for 2 s | `camera_only.py --conditions surround_learned`, `sandbox/worldmodel/` | **balls: 43% -> 82% of tasks solved (perfect foresight: 80%)**; static rooms 88 -> 90%; 200 fresh tasks from pictures only: 51% -> 74% (foresight 72%); 23 ms on a laptop CPU |
| 20 | 2026-12-17 | Show Cosmos the past 0.9 s instead of one picture | `history`, `HISTORY`, `WINDOWS` (`cosmos_ft/`) | **ball in the right place 0-1 s ahead: 31% -> 72%**; 1-2 s: 39%; nothing beyond |
| 19 | 2026-12-07 | Map that forgets moving things (keeps walls it can't see, drops balls) | `camera_only.py --forget-moving S`, `OccupancyGrid(dynamic_ttl_s)` | no effect (16 vs 16%, p = 0.83); not adopted |
| 18 | 2026-12-07 | Probe format: does a denser probe help, or a wider view / memory? | `scripts/probe_ceiling.py` | rays don't matter (71% at 9-65 rays); 90 -> 360 deg view: 71 -> 100% |
| 17 | 2026-12-07 | Moving obstacles: does imagining the future help when things move? (200-task benchmark) | `camera_only.py --movers N`, `sandbox/env/movers.py`, `slurm/movers_bench.sbatch` | static: no gain (42 vs 42%); balls: 16 -> 18% (n.s.); no own map 21 -> 26% (p = 0.008 vs default) |
| 16 | 2026-12-06 | Stronger statistics (seeded benchmark, CIs, paired tests) + less weight on the current frame | `camera_only.py --tasks --now-horizon`, `compare_runs.py`, `train_student.py --blind --max-starts` | blind student much worse on rays (0.45 vs 0.29 m); Cosmos-taught ~ truth-taught at every data size |
| 15 | 2026-12-06 | Distill Cosmos into a small fast future-obstacle predictor (and OWLv2 into a small detector) | `distill_teacher.py`, `train_student.py`, `dynamics/distilled.py` | Cosmos-taught student = truth-taught (0.82 vs 0.82 crash accuracy); 3.5 ms / 64 plans |
| 14 | 2026-12-06 | Faster Cosmos imagination: fewer denoising steps, batched candidates, faster GPU | `scripts/cosmos_speed.py`, `camera_only.py --cosmos-steps` | 4 steps: 1.8x faster, no less accurate; RTX PRO 3.2x an A5000 |
| 13 | 2026-12-05 | Realistic Blender rooms as the world Cosmos drives in (not display renders) | `docs/RENDER.md`, `scripts/render/room_camera.py` | v3 Cosmos in unseen realistic rooms: 21.8 dB vs frozen 17.6 / zero-shot 18.6 / v2 16.1 at 1 s; realistic probe 11 cm clearance error |
| 12 | 2026-12-05 | Dataset v2: Cosmos fine-tuning clips with crashes, near-misses, recovery, looking around (not expert-only) | `make_clips.py --v2 [--mix ...]` | built, not yet trained |
| 11 | 2026-12-05 | No goal coordinates, no free position: find the object with a detector, build its own map from the camera, explore what's unknown | `camera_only.py --goal object` | v2 (own-map collision checks, BUGS #17): 5/6, 0 crashes (v1: 3/6) |
| 6 | 2026-12-01 | Collisions from a camera-frame probe instead of the map (video MPC) | `run_cosmos_mpc.py --collision probe` | measured (sim stand-in): 2/3 rooms, doorway stuck; 0 crashes |
| 5 | 2026-12-01 | Cosmos AV actions: scale translations x10 (1/10-scale car looks like a full-size car) | `cosmos_zero_shot.py --world-scale` | pending (cluster zero-shot) |
| 4 | 2026-11-30 | PPO gets the map's which-way hint (geodesic gradient) | `train_ppo.py --nav-hint` | measured: 82% (best PPO) |
| 3 | 2026-11-30 | PPO reward: exponential no-progress penalty + car-outline-to-wall clearance penalty | `train_ppo.py --reward exp_prox` | measured: 52% -> 76%, timeouts 28% -> 4% |
| 2 | 2026-11-30 | PPO reward: penalize lingering without progress, + stuck timer input | `train_ppo.py --stuck` | measured: 52% -> 64%, doorway 9 -> 20 of 31 |
| 1 | 2026-11-30 | PPO epsilon-greedy: random bursts so the greedy policy can't stay wedged | `--epsilon`, `ppo:<zip>@<eps>` | measured: no real gain |

---

## 25. How good do the distances have to be?

**Why:** the forecast drives on distances. Cameras alone are cheapest, so: are distances read from photos good enough?
**Change:** `sandbox/perception/real_probe.py` (photo -> 96 distances, ResNet-34 trained on EgoWalk depth),
`sandbox/perception/depth_scan.py` (pretrained Depth-Anything-V2, scale from the floor). For driving,
`egowalk_replay.py --range-error E`: distances off by a fraction E, in the same direction for ~15 deg and ~0.5 s at a time.

**Photos of unseen real places:** own network: median error 16.5%, half the readings within 25 cm (under 3 m), 14% of things
closer than 2 m missed. Depth-Anything: 19.6%, 37%, 9%; without the floor trick it is unusable. A median of 16.5% is E ~ 0.25.

**Real-place drives (#24) with worse distances, 110 each:**

| distance error | forecast: reached (95% CI) | people hit | nothing moves: reached | people hit |
|---|---|---|---|---|
| 3 cm | 65% (56-74%) | 14 | 47% | 38 |
| 5% | 56% (47-65%) | 22 | - | - |
| 10% | 60% (51-69%) | 18 | - | - |
| 25% (photos) | 42% (33-51%) | 30 | 49% (40-58%) | 33 |
| 25%, forecast retrained on such errors | **55% (46-64%)** | 23 | | |

- Up to ~10% the forecast keeps most of its gain. At photo level the gain is gone: errors that drift look like motion.
- So the real car should measure distance (2D lidar or depth cameras), and use color cameras for finding things.
- **Retrained on such errors** (`train_occ.py --range-error 0.35`, `models/occ_forecast_robust.pt`): with bad distances 55% instead of
  42% (22 vs 7 drives, p = 0.008), with good ones nothing lost (64% vs 65%; 10% error: 62% vs 60%). But 55% is not significantly
  above "nothing moves" (15 vs 8, p = 0.21): photos alone are a fallback, not the plan. Physics at 25%: 40%.
- On distances from real photos it finds 59% of people 1-2 s ahead instead of 54% (#22; intervals overlap).
- Not tested on the sandbox's balls, so `models/occ_forecast.pt` stays the default. Try `--occ-model models/occ_forecast_robust.pt` with
  any noisy sensor.

**Limits:** the error is a model of photo errors, not real photos taken from where the car drives. It includes no missed things.
**Tests:** `tests/test_world_model.py::test_photo_like_distance_errors_have_the_asked_size_and_drift_slowly`.

---

## 24. Drive through real places with real people

**Proposed by:** the user (2026-12-16): see Cosmos work in a real-life environment.
**Why:** the sandbox's balls are our own invention. Driving needs more than a recorded video (the car must be able to choose
another way), so the recordings are turned into places to drive in.
**Change:** `sandbox/env/replay_room.py`, `scripts/egowalk_replay.py`. From 23 s of held-out EgoWalk depth video: the fixed
things become a floor plan, and every person a disc that walks the path they really walked. The car starts where the camera
was, is told "15 m ahead, 1 m left", and drives with the same planner, safety brake and settings as in #21. No planner
setting was tuned on these drives. Real places are shrunk to half size, so the 1/10 car stands for a 0.8 m delivery robot at up to 2 m/s.
**Run:** `NAME=learned_mix ARGS="--condition learned" sbatch --array=0-15 scripts/slurm/replay_run.sbatch`, then
`python scripts/egowalk_replay.py table outputs/replay/{now,velocity,learned_mix,oracle}`

**Result, 110 drives from 12 recordings on days no model was trained on:**

| what the car assumes about the next 2 s | reached (95% CI) | hit a person | hit a thing | out of time |
|---|---|---|---|---|
| nothing moves | 47% (38-57%) | 38 | 4 | 16 |
| plain physics (each thing keeps its measured speed) | 51% (42-60%) | 23 | 3 | 28 |
| **learned forecast** | **65% (56-74%)** | **14** | 0 | 24 |
| perfect foresight (the ceiling) | 74% (65-81%) | 7 | 3 | 19 |

- Learned vs nothing moves: 23 drives only it solves, 3 only the other (exact McNemar p < 0.001). Drives from one recording are
  alike, so also per recording: better in 10 of 12, worse in none; +18 points (95% CI 11-28, recordings resampled).
- Learned vs physics: 19 vs 3 drives (p < 0.001), +15 points (6-23) per recording. Physics has to find and match things between
  two scans and gets it wrong when people walk close together or pass behind something.
- Training mix: sim only 57% (24 people hit), real only 58% (19), sim + real 65% (14). The winner was picked
  with these same drives in view, so 65% is slightly flattering; the fresh sandbox tasks in #21 check that choice.
- Even perfect foresight does not solve all: the recordings last 20 s, and these people were filmed, so they never step aside.

**Limits:** a simulated car in a rebuilt place, not a real car. Recorded people don't react. Only 12 recordings,
all filmed on foot. Distances are exact + 3 cm; what worse distances do is in #25.
**Look:** `outputs/demo/real_places.mp4` (four drives, "nothing moves" beside the forecast, picked because they differ).
**Tests:** `tests/test_world_model.py`.

---

## 23. Typed commands

**Proposed by:** the user (2026-12-17): a multipurpose RC car that carries out typed commands.
**Change:** `sandbox/goals/command.py` splits a sentence into steps (go to / find / follow a thing, come back, wait, forward /
back N metres) and runs them one after the other with the existing search, own map, MPC and safety brake. Whatever follows
the verb is the object's description and goes unchanged to the detector (OWLv2 on real pictures; in the sandbox the colour
word decides). A sentence it can't parse is refused before the car moves.
**Run:** `python scripts/run_command.py "go to the red backpack, wait 2 seconds, then come back" --room task_100003 --movers 2
--video outputs/demo/cmd_movers.mp4`
**Result:** with the sandbox-only forecast (`outputs/occ/sim_h9`): done in 15.7 s, 0.26 m from the start, through two rolling
balls, from the four pictures alone. With the model that ships (sandbox + real) the same drive reaches the backpack, waits, and
is clipped by a ball on the way back (11.0 s): it tries to slip past. Better on average (#21) is not better every time.
**Limits:** one demo room and a regression test, so no success rate yet. "follow" never finishes by itself. No pronouns, no "if".
**Tests:** `tests/test_world_model.py::test_commands_are_parsed_or_refused`, `::test_car_carries_out_a_typed_command`.

---

## 22. Real people on real video: who knows where they will be?

**Why:** balls in our own rooms prove little. EgoWalk (MIT licence) is 50 h of real walking video with people in it, with depth
and the camera's position, so every method can be asked the same question: where will each person be in 1-2 s?
**Change:** `sandbox/data/egowalk.py`, `sandbox/worldmodel/real_scans.py` (depth video -> the same flat scans as in the
sandbox; the camera's own later scans are the labels, nobody labels anything), `train_occ.py --real`, `scripts/egowalk_eval.py`.
8 recording days are held out from all training.
**Run:** `ARGS="score --root $R --cases outputs/egowalk/cases200 --runs outputs/egowalk/pred200 --names base_h8 ... --occ
occ_mix=models/occ_forecast.pt ..." sbatch scripts/slurm/egowalk.sbatch`
**Score:** "found" = the spot where a person really is 1-2 s later is marked as taken. "Ghost" = the spot they have left is still
marked. 258 held-out windows, 363 people who moved at least 0.4 m, 95% CIs resample windows.

| method | what it sees | found 1-2 s ahead | ghost |
|---|---|---|---|
| stock Cosmos, one picture | color video | 13% (9-18%) | 4% |
| stock Cosmos, 9 pictures | color video | 14% (9-19%) | 2% |
| Cosmos fine-tuned on this footage, 9 pictures, 1,000 steps | color video | 14% (10-19%) | 4% |
| same, 4,000 steps, shown one picture (control) | color video | 12% (8-16%) | 9% |
| **Cosmos fine-tuned on this footage, 9 pictures, 4,000 steps** | color video | 22% (17-27%) | 3% |
| nothing moves (repeat the last frame) | color video | 24% (17-31%) | 2% |
| forecast trained in the sandbox only | depth | 36% (28-45%) | 27% |
| forecast trained on real scans, one scan (control) | depth | 43% (35-52%) | 60% |
| forecast, sandbox + real | **photos only** (#25) | 54% (45-62%) | 31% |
| same, also trained on photo-like distance errors | **photos only** (#25) | 59% (51-68%) | 32% |
| everyone keeps their speed | true tracks of each person | 61% (53-69%) | 10% |
| **forecast, sandbox + real** | depth | **67% (59-76%)** | 31% |
| forecast, real only | depth | 70% (61-78%) | 31% |
| the real video / the real later scan (ceilings of the scoring) | - | 71% / 89% | 6% / 11% |

- **Cosmos on real people: still no better than "nothing moves"** (22% vs 24%), although it improves with training (14 -> 22%) and
  the past is what helps (12% with one picture). Where it does draw a person, the position is better than standing still: 0.43 m
  off 1-2 s ahead, against 0.65 m (standing still), 0.77 m (stock) and 0.20 m (keeps their speed).
- By eye (`outputs/demo/cosmos_real_people.png`; columns: last picture seen, the truth 2 s later, stock, fine-tuned): fine-tuned
  Cosmos moves the camera and the place correctly, where stock hardly moves or invents a car in a mall. But it smears, and people dissolve.
- **Decision, by the rule set before the run:** a fine-tuned Cosmos with the past that stays near the copy level on real people is not used
  as a dynamics model or teacher here.
- The small forecast is about level with "everyone keeps their speed", which needs a person detector, depth and tracking that
  work perfectly. The forecast needs none of them, but marks more floor than it should (more ghosts).
- Sandbox-only training does not carry over to people (36%). Half an hour of training on the robot's own kind of data does it.


---

## 21. See all around, and forecast where everything will be

**Proposed by:** the user (2026-12-16/17): a 360 deg camera or similar, distillation, and world models that generalize.
**Why:** #18 showed a quarter of the crashes are outside the 90 deg view, and #17 that even perfect imagination barely helped
a car that sees only ahead and weighs 12 plans. A video model also needs one video per plan; but what *else* moves hardly
depends on the plan, so one forecast of the surroundings can serve every plan.
**Change (options, defaults unchanged):**
- Four 90 deg cameras read as 256 distances (`sandbox/perception/surround.py`): exact + 3 cm noise, or from the rendered
  pictures with the new dense probe (`dense_probe.py`: picture -> 64 distances, 1.2 cm mean error on unseen rooms).
- Occupancy world model (`sandbox/worldmodel/`): the last 0.8 s of scans in, the chance that each 5 cm cell is occupied at
  0.2 ... 2.0 s out; 1.5 M parameters. Its labels are the car's own later scans, so a real car makes its own training data by
  driving. Trained on 40,000 simulated drives with balls and wandering walkers, in 50 min on one A5000.
- The planner, scorer and goal logic are untouched; only `DynamicsModel.predict` changes. 96 plans instead of 12, replanned
  every 0.2 s (cheap now: no video per plan).

**Run:** `RUN=movers/surround_learned_c96 COND=surround_learned ARGS="--movers 2 --candidates 96 --replan-every 4" sbatch
--array=0-9 scripts/slurm/surround_bench.sbatch` (and surround_now / surround_oracle; `--scan probe` for pictures only).

**Result, the same 200 tasks with two crossing balls, distances exact + 3 cm noise:**

| what the car assumes about the next 2 s | solved (95% CI) | collisions | timeouts |
|---|---|---|---|
| nothing moves | 43% (36-50%) | 108 | 6 |
| learned forecast, trained on ONE scan (control) | 42% (36-49%) | 107 | 8 |
| **learned forecast, 0.8 s of scans** | **76% (70-82%)** | 35 | 12 |
| perfect foresight (the ceiling) | 80% (74-85%) | 28 | 11 |

- Learned vs "nothing moves": 79 tasks only it solves, 12 only the other (exact McNemar p < 0.001). Not distinguishable from
  perfect foresight (20 vs 28, p = 0.31).
- The control has the same network, data and training time but sees a single scan: no gain at all. The whole effect is knowing
  how things *move*, which is exactly what Cosmos was never shown (BUGS #22).
- Static rooms: 90% vs 88% (6 vs 3 tasks, p = 0.51), 1 vs 5 collisions. It costs nothing when nothing moves.
- The old 90 deg car with 12 plans solved 16% of the ball tasks and 42% of the static ones (#17).
- Cells that become occupied, unseen rooms: 88% found at 0.2 s, 64% at 2.0 s (one scan: 66%, 51%).
- One forecast takes 23 ms on a laptop CPU (18 ms network, 5 ms input).
- **More training data (sandbox + real scans, the model that ships):** 82% on the same tasks, 22 collisions; perfect foresight 80%
  (17 vs 15 tasks, p = 0.86), sandbox-only 76% (24 vs 14, p = 0.14). Static rooms 90%.
- **Against plain physics** (cluster the scans, match them, keep their speed): physics 64%, 64 collisions; the forecast wins 46
  tasks and loses 10 (p < 0.001).
- **From the four pictures alone** (dense probe, no exact distances): nothing moves 44%, forecast (sandbox-only) 75%, perfect foresight 78%;
  69 vs 8 tasks (p < 0.001). Static rooms 88% vs 87%. These are the sandbox's clean pictures; real photos: #25.
- The shipped model (sandbox + real) from the four pictures: 81% (physics 65%, nothing moves 44%, perfect foresight 78%).
- **Confirmed on 200 new tasks** (seeds 200000+, run once, after the model was picked; pictures only, `fresh/*_cam`):

| new tasks, pictures only | solved (95% CI) | collisions | timeouts |
|---|---|---|---|
| nothing moves | 51% (44-58%) | 87 | 11 |
| plain physics | 58% (52-65%) | 66 | 17 |
| **forecast** | **74% (67-79%)** | 35 | 18 |
| perfect foresight | 72% (66-78%) | 37 | 18 |
| static rooms: nothing moves / forecast | 80% / 86% (p = 0.013) | 10 / 3 | 29 / 26 |

  Forecast vs nothing moves 55 vs 10 tasks, vs physics 40 vs 10 (both p < 0.001), vs perfect foresight 22 vs 20 (p = 0.88). 74% is
  the number to quote from pictures; the 81-82% above is on tasks used to pick the model.

**Limits:** the sandbox's balls and walkers are simple and it was trained on the same kind of motion it is tested on. Real
people: #22 and #24.
**Tests:** `tests/test_world_model.py`.

---

## 20. Let Cosmos see the past (the reason it never predicted motion)

**Why:** forward dynamics gave Cosmos exactly one still picture, in NVIDIA's training recipe and in diffusers alike (BUGS #22).
No one can tell from one picture which way a ball rolls, so every earlier "does Cosmos help with moving things" result (#17)
tested a model that was never told the answer was there.
**Change (options; one picture stays the default):** `sandbox/dynamics/cosmos.py` (`history`), `HISTORY` and `WINDOWS` in
`cosmos_ft/av_clip_dataset.py`: the model gets 9 frames (0.9 s) and predicts the rest. `scripts/mover_windows.py` keeps only
windows with a moving ball in view.
**Run:** sim: 3,000 steps on 2 GPUs starting from v4m. Score: `scripts/slurm/history_eval.sbatch`, then
`python scripts/ball_motion.py --clip-dir outputs/cosmos/clips_movers_vis --base-seed 98000 --start-frame 8 --runs ...`

**Result, share of frames in which the ball is drawn where it really goes (72 unseen clips, 95% CI over clips):**

| | 0-1 s ahead | 1-2 s | 2-5 s |
|---|---|---|---|
| repeat the last frame | 0.21 (0.15-0.27) | 0.20 | 0.21 |
| v4m, one picture (40,000 steps) | 0.31 (0.23-0.41) | 0.18 | 0.16 |
| v4m, given 9 frames without retraining | 0.34 (0.25-0.43) | 0.14 | 0.18 |
| retrained with history, shown one picture (control) | 0.36 (0.27-0.45) | 0.25 | 0.16 |
| retrained with history, 1,000 steps | 0.58 (0.49-0.67) | 0.31 | 0.18 |
| **retrained with history, 3,000 steps** | **0.72 (0.64-0.80)** | **0.39 (0.30-0.49)** | 0.19 |
| the real video, through the same scorer | 0.98 | 0.89 | 0.78 |

- The diagnosis was right: the same network, with the past and 3,000 steps, learned in 2 hours what 40,000 steps without the
  past never did. The control shows it is the past frames that do it, not the extra training.
- It knows the next second well, the one after that partly, and nothing beyond 2 s.
- One 5 s video for one plan takes 25 s on an A5000. The small forecast of #21 takes 23 ms for all plans.

**Look:** `outputs/demo/cosmos_before_after.mp4` (`scripts/cosmos_pairs.py`, the first 8 clips, not picked).
Real people instead of balls: #22.
**Tests:** `tests/test_world_model.py::test_allow_history_gives_the_model_all_past_frames`, `::test_training_shows_past_frames`,
`::test_cosmos_history_must_fill_whole_latents`.

---

## 19. A map that forgets moving things

**Proposed by:** the user (2026-12-07): keep "the probe stuff, i like that with the map". #18: a third of the crashes
are out of the camera's view, which only memory (the car's own map) can cover; #17: but that map remembers a rolling
ball as a wall where it once was (map off: success 16 -> 21% with balls, timeouts 60 -> 36).
**Change (option, default off):** `OccupancyGrid(dynamic_ttl_s=S)` / `camera_only.py --forget-moving S`: an obstacle
seen on floor that was *confidently* empty (seen empty several times, log-odds <= -1.1) within the last 3 s is a moving
thing; it goes in a short-lived layer that counts as occupied until S s after it was last seen, or until that floor
is seen empty again. Obstacles on floor never seen empty (walls, furniture) stay permanent, so memory behind the car
still works. Cells hit in a view can't be cleared by other rays of the same view (neighboring rays pass through
them to the wall behind).
**Test:** `tests/test_explore.py::test_map_forgets_a_ball_that_rolled_over_empty_floor_but_keeps_walls`.
**Run:** `movers_bench.sbatch` RUN=movers/reactive_forget, movers/imagine_forget, static/reactive_forget (`--forget-moving
1.0`, 200 tasks; queued to start after the Cosmos v4m fine-tune starts). Compare with #17's reactive / imagine
(map on) and *_nomap (map off); the static control checks that static memory isn't lost.
**Result (2026-12-08; 200 tasks with 2 crossing balls, same tasks for every condition; `merge_runs.py` +
`compare_runs.py`, outputs/movers_bench/{movers,static}/compare.md):**

| condition | success (95% CI) | collisions (with a ball) | timeouts | paired vs map on, same planner |
|---|---|---|---|---|
| reactive, map on | 16% (11-21%) | 109 (76) | 60 | |
| reactive, forget 1 s | 16% (12-22%) | 107 (69) | 60 | 12 vs 10 tasks, p = 0.83 |
| reactive, map off | 21% (16-27%) | 122 (95) | 36 | 30 vs 19, p = 0.15 |
| imagine (perfect), map on | 18% (13-23%) | 101 (70) | 64 | |
| imagine, forget 1 s | 22% (17-28%) | 96 (66) | 60 | 19 vs 10, p = 0.14 |
| imagine, map off | 26% (20-32%) | 108 (90) | 40 | 34 vs 17, p = 0.024 |
| static rooms: reactive / forget | 42% / 41% | 32 / 32 | 84 / 86 | 11 vs 13, p = 0.84 |

- Forgetting moving things costs nothing in static rooms (42 vs 41%) and cuts ball collisions a little (76 -> 69,
  70 -> 66), but **does not recover what turning the map off recovers**: timeouts stay at 60 (map off: 36-40). The
  stale-ball cells are not the main way the map hurts here, or the "seen empty within 3 s" test misses most of them
  (a ball usually rolls over floor the camera saw only once or twice). Not significant for either planner.
- Perfect imagination with the map off is the best condition (26%, vs 21% for reactive with the map off, 29 vs 19
  tasks, p = 0.19).
- Not adopted as default. Next, if pursued: find why the map causes timeouts with balls (look at the stuck runs).

---

## 18. Probe format: more rays, or a wider view / memory?

**Proposed by:** the user (2026-12-07): "What about the probe, we need to make that better", for an RC car that has to
work in dynamic settings (pick-up, delivery).
**Question:** even exact 9-ray readings caught only 71% of crashes in the realistic rooms (EXPERIMENTS #15). Is the
format too coarse (more rays), or are the misses outside the camera's 90 deg view?
**Run:** `scripts/probe_ceiling.py --data outputs/distill/teacher_v3 --views-root <blender v3> --starts 150`: the
realistic teacher plans (150 start views x 12 plans, 26% truly crash) replayed with exact readings cast from the
floor plan at the current pose and every future frame, checked like the planner does.
**Result (job 14133273):** crash recall with exact readings

| view | 9 rays | 17 | 33 | 65 |
|---|---|---|---|---|
| 90 deg (the camera) | 0.71 | 0.71 | 0.71 | 0.71 |
| 180 deg | 0.77 | 0.77 | 0.77 | 0.77 |
| 360 deg | 1.00 | 1.00 | 1.00 | 1.00 |

False alarms 0.02-0.05. **The number of rays doesn't matter; the field of view does.** The missing 29% are plans that
hit something the forward camera never sees (backing up, the rear or side swinging into it). A denser probe can't
fix that; memory of what was seen (the car's own map, BUGS #17) or more cameras can.
**Decision (the user, 2026-12-07):** focus on the main bet (Cosmos for dynamic scenes; one chain: v4m fine-tune on
ball clips -> video eval -> distill -> 200-task benchmark), and keep the probe + map line: the map covers what the
camera can't see, but must not remember moving things as walls (#17: map off lifted success 16 -> 21%). Dropped:
probe v2 (denser / backbone), the push-object task, more Blender drives.

---

## 17. Moving obstacles: does imagining the future help when things move?

**Proposed by:** the user (2026-12-07): "lets add moving obstacles and run the 50 task test", after the realistic
student drove *identically* to the no-imagination car (same path, same crash; EXPERIMENTS #15) and the question "is
Cosmos just not needed".
**Why:** in a static room the future is the same room from another spot, so a depth reading + a map already know
it and imagination can't add information. A ball crossing the car's route is the simplest case where it can:
where the ball *will be* isn't in the current frame.
**Change (option; default = static rooms):** `sandbox/env/movers.py`: `Mover` (a ball rolling back and forth along a
straight track at constant speed), `DynamicRoom` (a `Room` whose solids include the movers at its current time; the
env advances it every step, so the referee and the camera see the balls where they are), `add_crossing_movers` (n
balls whose tracks cross the start-goal line through free space; never within 0.7 m of the car at t = 0).
Perfect imagination (`SimRenderBackend`) draws each future frame with the balls where they will be then.
`camera_only.py --movers N` adds them to the seeded benchmark tasks; results record what was hit and the car's speed
then (`hit`, `hit_speed`: ~0 = a ball ran into a stopped car).
**Run:** `sbatch --array=0-49 scripts/slurm/movers_bench.sbatch` (CPU; per task: with 2 balls no imagination /
perfect imagination / perfect imagination `--now-horizon 0.5`; static control: no imagination / perfect imagination
`--now-horizon 0.5`), then `scripts/merge_runs.py outputs/movers_bench` + `compare_runs.py` (Wilson CIs, paired McNemar).
Perfect imagination is the ceiling: if it doesn't beat no imagination here, Cosmos can't either. If it does, the next
step is clips with moving objects -> fine-tune Cosmos -> distill (the current Cosmos and students never saw motion).
**Bug found by the smoke run:** perfect imagination drew its futures from the wrong place in object mode (BUGS #20);
fixed before the benchmark.
**Overnight (2026-12-07), all on the cluster:** the benchmark extended to 200 tasks (seeds 100000-100199) for all 5
variants, plus `--own-map off` variants of no imagination / perfect imagination with balls (the car's map remembers a
ball as a wall where it last saw it, which could hide what imagination adds); then `scripts/slurm/v4_movers_chain.sh`:
dataset v4m (`make_clips.py --v2 --movers 2`: 4,000 clips, seeds 50000+, + 40 held-out, seeds 97000+), Cosmos
fine-tune on v2 + v3 + v4m (40k steps, one RTX PRO 6000), export, and video evals of zero-shot / v2 / v3 / v4m on the
held-out ball clips (+ v4m on the realistic held-out rooms); the benchmark merge runs when its arrays finish
(`outputs/movers_bench/{movers,static}/compare.md`).
**Dodge video (no imagination, task_100001):** the car stops at a gap in a wall while the yellow ball rolls through
it, then goes; reached the backpack in 29.6 s, 155 safety stops (`outputs/movers_videos/reactive_successes/`).

**Result (2026-12-07, 200 seeded tasks, 120 s, same tasks for every condition; paired exact McNemar vs no imagination):**

| | condition | success (95% CI) | collisions (with a ball; car stopped) | timeouts | vs no imagination |
|---|---|---|---|---|---|
| static | no imagination | 84/200 = 42% (35-49%) | 32 | 84 | - |
| static | perfect imagination, now 0.5 s | 85/200 = 42% (36-49%) | 29 | 86 | 9 vs 8 tasks, p = 1.0 |
| balls | no imagination | 31/200 = 16% (11-21%) | 109 (76; 13) | 60 | - |
| balls | perfect imagination | 35/200 = 18% (13-23%) | 101 (70; 19) | 64 | 12 vs 8, p = 0.50 |
| balls | perfect imagination, now 0.5 s | 36/200 = 18% (13-24%) | 100 (69; 17) | 64 | 13 vs 8, p = 0.38 |
| balls | no imagination, own map off | 42/200 = 21% (16-27%) | 122 (95; 19) | 36 | 30 vs 19, p = 0.15 |
| balls | perfect imagination, own map off | **52/200 = 26% (20-32%)** | 108 (90; 23) | 40 | **39 vs 18, p = 0.008** |

Paired, both without the own map: perfect imagination 29 tasks vs 19 for no imagination, p = 0.19.
- **Static rooms: imagination adds nothing** (42% vs 42%, 9 vs 8 tasks): as expected, the future is the same room.
- **With balls, perfect imagination helps a little but not significantly** (18% vs 16%; 70 vs 76 ball hits). Its
  clearest win: task_100005 (video below).
- **The car's own map hurts in a moving world**: it remembers each ball as a wall where it last saw it; turning it off
  lifts both (16 -> 21%, 18 -> 26%). Imagination without the map is the best condition and the only one significantly
  better than the default car (p = 0.008), but against no imagination *also* without the map the gain (29 vs 19 tasks)
  is not significant at 200 tasks.
- Collisions dominate (about half the drives, ~35-45% with a ball, 13-23 of them the ball running into a stopped
  car): even a perfect picture of the future leaves the planner (12 candidates, 2 s, replan every 0.5 s) too slow
  to get out of the way. Next: map that forgets / ignores moving things; more candidates or faster replanning; the
  Cosmos v4m fine-tune on ball clips (chain re-run after BUGS #21).
- **Dodge video (task_100005):** same task, same ball: no imagination drives into the gap as the yellow ball rolls
  through it and hits it at 10.3 s; perfect imagination sees the ball arriving in its imagined futures, holds back,
  and reaches the backpack at 41.8 s (`outputs/movers_videos/task_100005/` on the cluster).

**Does Cosmos predict where a ball goes? Baselines (2026-12-07; 40 held-out ball clips, seeds 97000+, made like the
v4m training clips).** Whole-frame PSNR at 1 / 3 / 6 s (frozen 18.0 / 15.1 / 15.2): zero-shot 18.3 / 14.7 / 14.3, v2
23.9 / 20.7 / 19.3, v3 23.1 / 19.2 / 17.3. But whole frames are dominated by the room and the car's own motion, so
`scripts/ball_eval.py` scores only the balls: for each predicted frame, the true view and the same view with the balls
frozen where they started are rendered from the car's true pose; in the ball pixels, is the prediction closer to the
truth? (motion score: 1 = always puts the ball where it goes, 0 = always leaves it where it was)

| model | 0-1 s | 1-3 s | 3-6 s |
|---|---|---|---|
| perfect (real frames) | 1.00 | 1.00 | 1.00 |
| copy frame 0 (gets nothing right) | 0.34 | 0.42 | 0.52 |
| zero-shot | 0.26 | 0.47 | 0.56 |
| v2 | **0.03** | 0.15 | 0.45 |
| v3 | **0.05** | 0.19 | 0.50 |

(204 / 303 / 414 frames with a visibly moved ball.) **v2 and v3 freeze the ball**: they move the room correctly with the
car but leave the ball where it started in 95-97% of first-second frames: they learned a static world. Zero-shot is
no better than copying the first frame. Past ~3 s every model drifts toward 0.5 (the scenes have diverged; noise).
The bar for v4m (trained on 4,000 clips with rolling balls): clearly above 0.05 at 0-1 s and 0.19 at 1-3 s.

**v4m results (2026-12-08; fine-tune on v2 + v3 + 4,000 ball clips, 40k steps on one RTX PRO 6000, 7.0 h; checkpoints
at 10k / 20k also scored):**

| model | 0-1 s | 1-3 s | 3-6 s | PSNR 1 / 3 / 6 s (ball clips) |
|---|---|---|---|---|
| v3 | 0.05 | 0.19 | 0.50 | 23.1 / 19.2 / 17.3 |
| v4m @ 10k | 0.10 | 0.20 | 0.55 | 20.8 / 17.3 / 16.4 |
| v4m @ 20k | 0.36 | 0.35 | 0.52 | 21.5 / 18.6 / 17.3 |
| **v4m @ 40k** | **0.40** | **0.35** | **0.61** | **23.6 / 19.7 / 18.6** |
| copy frame 0 | 0.34 | 0.42 | 0.52 | |

- v4m no longer freezes the ball (0.05 -> 0.40), but it is only at the "gets nothing right" level (copy frame 0: 0.34 /
  0.42), i.e. **no evidence yet that it predicts where the ball goes**. Frames checked by eye (clips 97003, 97004):
  in 97003 it lets the ball leave the view as the real one does (v3 keeps it on screen), with some smearing around the
  pillar; in 97004 it keeps the approaching ball small and in place (frozen) while the real one grows toward the car.
  Mixed, not a pass. The score is per frame over ~40 clips (no per-clip CI yet), so 0.40 vs 0.34 is not a real gap.
- Whole-frame quality is fine: ball clips 23.6 / 19.7 / 18.6 (best of all models at 3 / 6 s); unseen realistic rooms
  21.6 / 19.3 / 18.4 vs v3 21.8 / 19.5 / 18.6: **adding ball data cost no realism**.
- Conclusion: 4,000 ball clips mixed into the v2 + v3 data (2 balls per clip, small in the frame) teach Cosmos that
  the ball may move, not where it goes. The bar above is not met.

---

## 16. Stronger statistics, and less weight on the current frame

**Proposed by:** the user (2026-12-06): "we need yeah greater statistical testing, we need to reduce the weight given
to the current state."
**Problem it targets:** (1) 6 rooms x 1 seed can't separate conditions (5/6 vs 5/6); (2) in the imagination
conditions the obstacles seen in the *current* frame count for the whole 2 s plan, so they dominate and the imagined
futures barely matter, although the present goes stale as the car moves.
**Change (options; defaults unchanged):**
- `camera_only.py --tasks N [--task-seed 100000]`: seeded benchmark of N freshly generated random rooms, the red
  backpack at a random reachable spot >= 2 m away, no other red object; every condition drives the same tasks.
- `scripts/compare_runs.py`: success / collisions / timeouts with Wilson 95% intervals, and paired exact McNemar tests
  against a baseline on the shared tasks.
- `--now-horizon S` (Cosmos, perfect imagination, the distilled student): current-frame obstacles only count for the
  plan's first S seconds; the imagined frames decide the rest (`reactive.plan_clearance`).
- Distillation controls: `train_student.py --blind` (no plan input: does the student use the future?) and
  `--max-starts N` (data-scaling curves, fixed validation views: is Cosmos as good a teacher as the truth at every
  data size?).
**Run / Result:** benchmark pending.
- Blind student (first pass, job 14124688, `--blind`, Cosmos v2 teacher): ray error 0.46 m vs 0.32 m for the student
  that sees the plan, front error 0.12 vs 0.089 m, crash recall 0.66 vs 0.76, false alarms 0.08 vs 0.16, accuracy
  0.87 vs 0.82. So the plan input clearly matters for *what* the student predicts, but a blind student that calls
  fewer crashes scores higher plain accuracy. Not a clean comparison yet: the blind run loaded 1,045 views (v2
  shards 8-15 were still being written), so its validation views differ. Fair rerun queued: `--blind --max-starts
  1850` on the full 2,000 views, against the 1,850-view sighted student of the scaling curve (jobs 14126588, 14124695).
- **Fair rerun (same 1,850 training views, same 150 validation views):** blind ray error 0.445 m vs sighted 0.288 m,
  crash recall 0.65 vs 0.75, false alarms 0.08 vs 0.11, accuracy 0.86 vs 0.86. The student does use the plan: it
  predicts distances and catches crashes much better when it sees the plan.
- **Data scaling (Cosmos v2 teacher vs ground truth, same validation views):**

| training views | Cosmos-taught rays / recall / accuracy | truth-taught rays / recall / accuracy |
|---|---|---|
| 250 | 0.347 m / 0.73 / 0.85 | 0.304 m / 0.77 / 0.84 |
| 500 | 0.320 m / 0.75 / 0.85 | 0.272 m / 0.78 / 0.83 |
| 1,000 | 0.299 m / 0.76 / 0.85 | 0.246 m / 0.78 / 0.85 |
| 1,850 | 0.288 m / 0.75 / 0.86 | 0.227 m / 0.79 / 0.86 |

  Both improve with data; crash accuracy is equal at every size, the truth-taught student keeps a ~5 cm edge in ray
  error and ~0.03 in recall: Cosmos is nearly as good a teacher, with a small fixed gap from its imagination errors.

---

## 15. Distill Cosmos into a small, fast future-obstacle predictor

**Proposed by:** the user (2026-12-06), after the discussion of Cosmos's speed (~10 s per plan even optimized):
"lets do distillation I like that."
**Research question it serves:** does imagining the future help when the car only sees part of the world? Cosmos is
the imagination; distillation makes it usable live, and checks whether Cosmos's counterfactual futures are good
enough to learn from (on a real car there is no ground truth for "what if I had turned left").
**Plan (as options; nothing replaces the current models):**
- Teacher data: start frames from the clip sets (v2 cartoon + v3 realistic) x K candidate action sequences each
  (good, random, deliberately bad); Cosmos (4 steps) imagines each 2 s future; the probe reads 9 rays + front
  clearance from every imagined frame. ~1.6 s per future on an RTX PRO 6000 (#14).
- Student: small CNN (current frame 160x96 + 20 action rows) -> predicted probe readings at each future frame;
  plugs in as a DynamicsModel (`DistilledDynamics`), planner unchanged; target: hundreds of candidates in ms.
- Control: the same student trained on the sim's ground-truth futures. Cosmos-taught vs ground-truth-taught student
  on held-out rooms = how good Cosmos is as a teacher.
- Later: distill OWLv2 into a small detector (Apache-licensed RT-DETR / YOLOX, not Ultralytics) for the goal object.
**Run:** `MODEL=<v2 export_iter_000010000/planner> sbatch --array=0-7 scripts/slurm/distill_teacher.sbatch`
(1,000 start views x 12 plans, Cosmos v2 at 4 steps), then `TAG=v2 TARGET=teacher|gt sbatch
scripts/slurm/train_student.sbatch` (40 epochs).
**Result (2026-12-06): validation on 150 held-out start views x 12 plans = 1,800 plans (23% of them crash).**

| who reads the future | ray error | front error | crash recall | false alarms | accuracy | time for 64 plans |
|---|---|---|---|---|---|---|
| exact readings (ceiling) | 0 | 0 | 0.86 | 0.03 | 0.95 | - |
| Cosmos v2 imagined frames + probe (teacher) | 0.23 m | 0.086 m | 0.80 | 0.07 | 0.90 | ~100 s |
| **student taught by Cosmos** | 0.32 m | 0.089 m | 0.76 | 0.16 | 0.82 | **3.5 ms** (A5000) |
| student taught by ground truth (control) | 0.28 m | 0.058 m | 0.78 | 0.17 | 0.82 | 3.4 ms |

**Takeaway:** the Cosmos-taught student is as good as the one taught by ground truth (accuracy 0.82 vs 0.82, crash
recall 0.76 vs 0.78): **Cosmos is as good a teacher as the truth** for this student, which is what makes it useful
where no ground truth exists (a real car). Both students trail Cosmos itself (0.90): the student's limit is its own
size / 1,000 training views, not the teacher. ~30,000x faster than Cosmos. Next: more teacher data (cheap now), the
student driving closed-loop (`DistilledDynamics`), and a realistic-room teacher (v3).

**Student driving (2026-12-06, laptop, `camera_only.py --conditions camera_distilled --goal object --seconds 120`,
student taught by Cosmos v2): 3/6, 0 crashes** (doorway 20.4 s, corridor 39.4 s, living_room 19.3 s; corner,
dead_end, hallway timeouts), ~20-130 s of laptop time per drive vs ~1 h of A5000 time for Cosmos. Same sandbox rooms:
no imagination 5/6 (0 crashes), Cosmos v1 / v2 5/6 (1 crash each, hallway). The student is weaker than its teacher,
as its crash-detection accuracy predicted (0.82 vs 0.90); more teacher data is the cheap fix.
Realistic-room student (Cosmos v3 teacher on start views rendered in the 10 training rooms, `--views-root ...
--keep-imagined`, re-read with the realistic probe via `scripts/distill_relabel.py`): in progress.

---

## 14. Faster Cosmos imagination: fewer denoising steps, batched candidates, faster GPU

**Proposed by:** the user (2026-12-06): "how would we speed this up on inference", then "run" for the no-retraining
options.
**Problem it targets:** driving with fine-tuned Cosmos costs ~60 s of A5000 time per plan (6 imagined 2 s futures at
~10 s each); real time at 2 replans/s needs ~100x.
**Change:** measurement first, no planner change: `scripts/cosmos_speed.py` on held-out clips (new random rooms),
2 s planner-sized windows: seconds per candidate, coarse PSNR at 1 / 2 s, and the probe's ray / front-clearance
error on imagined vs real frames (what the planner reads), for 30 / 16 / 8 / 4 denoising steps, one candidate per
call vs 6 batched, on an RTX PRO 6000 and an A5000. Planned options after it (defaults unchanged): `--cosmos-steps`,
batched generation in `CosmosDynamics`.
**Run:** `MODEL=<export_iter_000007500/planner> sbatch scripts/slurm/cosmos_speed.sbatch` (+ `--gres=gpu:a5000:1`).
**Result (2026-12-06, fine-tuned v1 7,500 steps, 41 moving 2 s windows from 16 held-out clips; parked windows
dropped, BUGS #18):**

| denoising steps | s / candidate (RTX PRO 6000) | s / candidate (A5000) | coarse PSNR 1 s / 2 s | probe ray / front error |
|---|---|---|---|---|
| 30 | 2.85 | 9.12 | 28.0 / 24.6 | 0.174 / 0.054 m |
| 16 | 2.18 | 6.48 | 28.0 / 24.6 | 0.174 / 0.053 m |
| 8 | 1.79 | | 28.1 / 24.8 | 0.168 / 0.052 m |
| **4** | **1.59** | | **29.0 / 25.7** | **0.143 / 0.053 m** |

(frozen frame: 18.7 / 17.2 dB.) **Takeaway:** 4 steps is 1.8x faster and no less accurate (slightly better: fewer
steps hallucinate less detail); ~1.3 s per call is fixed overhead (frame/prompt encoding, VAE decode), so steps
alone can't go further. The RTX PRO 6000 is 3.2x faster than an A5000. Batching different action sequences in one
call isn't supported by this diffusers pipeline (`'list' object has no attribute 'mode'`). Option added:
`camera_only.py --cosmos-steps` (default 30).

---

## 13. Realistic Blender rooms as the world Cosmos drives in (not display renders)

**Proposed by:** the user (2026-12-05): "i was more saying blender for a more realistic model of a room, so that we can
test cosmos on it." (Clarifies the render work, docs/RENDER.md: the point is realistic test worlds, not pretty
replays; the procedural car render was dropped from the README.)

**Problem it targets:** our raycaster rooms are flat-colored boxes and cylinders. Cosmos was trained on real video, so
it is far out of distribution here (zero-shot it turns the corridor into an outdoor road within 3 s), and a real
detector can't recognize a "backpack" that is a red cylinder (#11). NuRec gives realistic *streets*, but only near the
recorded path and with no indoor rooms.

**Plan (as options; the raycaster stays the default world):**
- Room source: a realistic indoor scene dataset (HSSD, 3D-FRONT, or procedural Infinigen indoors; R4-R6 in
  RENDER.md), licenses checked and recorded before download, gated datasets never bypassed.
- Camera: render the car's camera (832x480, same mount height and field of view as the sim) in Blender headless on the
  cluster, one frame per control step (Eevee for speed; measure frames/s first).
- Physics and evaluation: the car still moves with the bicycle model; collisions and success come from a floor-plan
  slice of the room's meshes, used only by the referee, never by the car.
- Goals are real objects in the scene ("backpack", "chair"), so OWLv2 does actual object recognition (#11).
- Then: the #9/#11 comparison (no imagination / perfect imagination / Cosmos zero-shot / Cosmos fine-tuned) in these
  rooms, and fine-tuning clips rendered there (dataset v2 in realistic rooms).

**Step 1 (2026-12-05): feasibility + first room. Done.** Details and commands in `docs/RENDER.md`.
- Licenses (`docs/DATASETS.md`): Infinigen BSD-3-Clause (used); HSSD CC BY-NC 4.0 behind a click-through (user must
  accept on Hugging Face); 3D-FRONT by application (user must apply). Nothing gated was downloaded.
- Infinigen 1.26.0 installed headless under `/usr/xtmp/asm159/infinigen`; one living room in 21 s (peak 3.2 GB).
- Referee floor plan from the meshes (0.02-0.15 m slab, 5 cm cells): matches the top-down render by eye.
- Car camera renders at 4 collision-free poses look like a real room from 12 cm up (Cycles); Eevee is flatter.
- Speed: Cycles 27.7 s/frame, Eevee 61-84 s/frame on an A5000. Too slow to drive in yet.

**Step 2 (2026-12-05): prerender everything (the user's call: no live Blender while driving). Done.** Details,
commands and tables in `docs/RENDER.md` (step 2).
- 2a batch renderer: Cycles persistent data + 16 samples + OptiX denoiser = **0.87 s/frame** steady on an A5000
  (step 1: 27.7 s); 16 vs 64 samples 38-40 dB PSNR, visually identical; CPU nodes 18.7 s/frame (not worth it).
- 2b dataset v3 pilot: `FloorplanRoom` adapter (floor plan -> `Room`) runs the v2 sources unchanged; 100 clips (v2
  mix) in the living room, 1.45 A5000-hours, packed and prepped into the exact `ft_data` format; **41 MB per clip**
  (realistic textures). Contact sheets: crash / near-miss / recovery frames match the poses.
- 2c driving-test grid (estimate): 10 cm x 15 deg = 24.5k frames = 5.9 A5000-hours per room; nearest-pose lookup as
  a `PrerenderedCamera` for `RCCarEnv`.

**Recommendation for the full v3:** 4,000 clips (v2's size) over 40 Infinigen rooms (living, bed, dining, kitchen,
bath x 8 seeds, 100 clips each): 244k frames = **~59 A5000-hours** (~15 h on 4 A5000s), ~164 GB of `ft_data` (keep
it, delete `frames/` and `clips/` after prep). Start with 10 rooms x 100 clips (~15 A5000-hours) and fine-tune on it
next to v2 before scaling; hold out 2-3 rooms for driving tests (10 cm x 15 deg grid, ~6 A5000-hours each).

**Dataset v3, stage 1 (2026-12-06). Done.** (table and commands in `docs/RENDER.md`)
- 18 candidate Infinigen rooms -> 10 training rooms (3 living, 3 bedroom, 3 dining, 1 kitchen) + 2 held out
  (`livingroom_rand_3`, `bedroom_rand_2`). Bathrooms and 2 kitchens dropped: too small, or no free-standing object for
  the near-miss source.
- 100 v2-mix clips per training room (seeds 80000+), 28-40% with contact per room; 61,000 frames in 35.1 A5000-hours
  (2.3x the estimate: 1.3-2.6 s/frame in these rooms); `ft_data_v3` = 1,000 clips, 27 GB, v1/v2 format.
- Next: driving grids + `PrerenderedCamera` for the held-out rooms; a probe trained on realistic frames.

**First closed-loop drive in a realistic room (2026-12-06).** `livingroom_rand_3` (held out), goal = the room's real
sofa (`goal.json`: OWLv2 query "sofa", start 4.9 m away facing it), camera = the coarse prerendered grid (20 cm x
15 deg, 7,223 frames, 4.1 A5000-hours, 1.8 s/frame), referee = the floor plan.
`ROOM=outputs/blender_rooms/v3/livingroom_rand_3 sbatch scripts/slurm/room_drive.sbatch` (= `camera_only.py --room-dir
... --grid grid20 --conditions camera_reactive --goal object --detector owl --seconds 120 --video`).
- Result: **COLLIDED at 113 s, 4.43 m from the sofa, 2,194 safety stops** (204 s wall on an A5000). Video:
  `outputs/blender_rooms/v3/drives/livingroom_rand_3_grid20/camera_reactive_livingroom_rand_3.mp4`.
- Why: the raycaster-trained probe can't read realistic frames. On the start frame it says rays 0.11-0.44 m and front
  clearance 0.007 m; the truth is rays 1.8-3 m and 0.45 m. So the safety brake fires on almost every step, the car
  only shuffles in place, and it eventually backs into the diagonal corner wall behind it.
- The detector side works: OWLv2 finds the sofa from the start at 0.53 ("couch" 0.51), but its box also covers the
  low shelf in front, so the floor-contact estimate lands at the shelf (1.7 m short of the sofa).
- Next: the realistic probe (training rooms only), then re-drive.

**Realistic probe (2026-12-07).** `train_probe.py` on 30,000 frames from the 10 training rooms' probe renders + the
raycaster frames (job 14125393, 15 epochs, 152 s on one GPU), `models/probe_real.pt`. On the **2 held-out rooms**
(never trained on): ray error 18.9 cm, front-clearance error 11.3 cm (6.7 cm near walls), danger recall 0.69, false
alarms 0.16. The old probe on the living-room start frame read 0.007 m front clearance where the truth was 0.45 m.

**Does fine-tuning make Cosmos imagine realistic rooms? (2026-12-07)** `cosmos_zero_shot.py --clip-dir
outputs/cosmos/clips_realistic_heldout` on 40 clips in the 2 held-out rooms (20 each, seeds 90000+/91000+), 30
steps, one A5000 each (`outputs/cosmos/eval_realistic/{zero_shot,v2,v3}`, side-by-side GIFs). Mean PSNR (dB):

| model | trained on | full res 1 s / 3 s / 6 s | coarse 1 s / 3 s / 6 s |
|---|---|---|---|
| frozen frame (repeat frame 0) | - | 17.6 / 15.4 / 15.4 | 18.4 / 15.9 / 15.8 |
| zero-shot Cosmos3-Edge | real AV video | 18.6 / 15.2 / 14.3 | 19.8 / 15.7 / 14.7 |
| fine-tuned v2 (10k steps) | 4,000 cartoon sim clips | 16.1 / 14.3 / 12.8 | 16.6 / 14.5 / 12.9 |
| **fine-tuned v3 (40k steps)** | v2 + 1,000 realistic clips (x2) | **21.8 / 19.5 / 18.6** | **23.7 / 20.2 / 19.1** |

Takeaway: yes, Cosmos has to be fine-tuned on realistic rooms. v3 is the only model that beats standing still, by
+4.2 dB at 1 s and +3.2 dB at 6 s (full res), in rooms it never saw. The cartoon-only v2 is *worse* than zero-shot
here (it learned the flat-color look), and zero-shot only matches the frozen frame.

**Re-drive with the realistic probe (2026-12-07), no imagination, same task** (`room_drive.sbatch`, `PROBE=
models/probe_real.pt`; videos in `outputs/drives_v3/` on the cluster):
- `living_reactive`: timeout, never left the start pose, 2,384 safety stops: the probe's front head false-alarmed and
  the brake held the parked car forever (BUGS #19).
- `living_reactive_confirm` (`--brake-confirm-rays 0.2`): drives off at once, finds the sofa, **COLLIDED at 37.5 s**
  (55 safety stops), 1.71 m from the sofa. It hit the low storage shelf (0.5 m tall, `storage_cell_shelf`, 1 m in
  front of the sofa) that sits between the start and the sofa: OWLv2's "sofa" box includes the shelf, so the
  floor-contact estimate puts the goal on the shelf, and the car drives in under the shelf's top board toward it.
  So this task can't be solved by any condition until the goal is placed better (the sofa's base is hidden behind
  the shelf from the start; its left half is reachable around the shelf). Open: occlusion-aware goal ranging, and
  more start/goal tasks per held-out room once the 10 cm grids finish (living room 18.3k / 30.4k frames, bedroom
  6.4k / 26.6k).

---

## 12. Dataset v2: fine-tuning clips that include crashes, near-misses, recovery and looking around

**Proposed by:** the user (2026-12-05: "now we just need a really good training set, where it can tackle many
situations"; "lets do dataset v2 for sure").

**Problem it targets:** v1 fine-tuning clips (`make_clips.py`, 2,000 clips) are all the map-oracle MPPI driving well.
Cosmos never sees a crash, so it imagines bad plans as fine; #9/#11 ask it to judge exactly those (random candidates,
exploration turns, getting close to the goal object).

**Change (option; v1 stays the default):** `sandbox/data/clips_v2.py`, `scripts/make_clips.py --v2 [--mix ...]
[--vary-appearance]`. Same clip format as v1 (61 frames 832x480 at 10 fps + 121 states at 20 Hz; `Clip` gains
`source` and `contact_steps`), so `cosmos_ft_prepare.py` and the fine-tuning recipe are unchanged. Seeds 40000+.
Sources and the default mix:

| source | share | what |
|---|---|---|
| expert | 20% | the v1 generator itself (identical clips for the same seed) |
| noisy_expert | 10% | expert + command noise (std 0.15-0.35) + random bursts |
| random | 10% | smooth random steering/throttle (Ornstein-Uhlenbeck), incl. reverse |
| crash | 15% | drive at a wall or object, keep pushing after contact |
| near_miss | 10% | straight pass beside an object with a 3-15 cm gap, then the expert drives on |
| recovery | 10% | drive into something, back away with the wheels turned, then the expert drives off |
| look_around | 10% | K-turns and slow sweeps in open space (the #11 explorer's turning-to-look motion) |
| approach_object | 15% | the expert drives up to a colored object and stops 5-20 cm from it |

Contact: the env runs with `terminate_on_collision=False`, which bumps the car back to its last free pose and stops
it, so a crash clip shows the car driving up to the wall and staying there (checked on contact sheets), not passing
through or ending early. Rooms: 2 of 3 clips in random rooms, 1 of 3 in the config rooms. `--vary-appearance` (floor
colors, tile size, ceiling) exists but is off: inference renders the default look.
Tests: `tests/test_clips_v2.py` (v1 format for every source, expert = v1, exact mix counts, crash clips touch a solid
and stop, near-misses pass close without touching, metadata round trip, v1 files unchanged).

**Run:** `python scripts/make_clips.py --v2 --n 4000 --workers 16 --out outputs/cosmos/train_clips_v2`, then
`python scripts/cosmos_ft_prepare.py --clips outputs/cosmos/train_clips_v2 --out outputs/cosmos/ft_data_v2`
(cluster: `N=4000 sbatch scripts/slurm/make_clips_v2.sbatch`).

**Result (smoke run, laptop, 200 clips, default mix, 2026-12-05):** 59 s on 8 workers (~2.4 CPU-s per clip), 87 MB
(0.43 MB per clip); 34% of clips contain contact. First version's near-misses all collided (aimed beside a point on
the object's surface, not beside the whole object); fixed before this run.

| source | clips | with contact | mean speed (m/s) | reversing (share of states) |
|---|---|---|---|---|
| expert | 40 | 0% | 0.54 | 45% |
| noisy_expert | 20 | 0% | 0.41 | 43% |
| random | 20 | 60% | 0.22 | 12% |
| crash | 30 | 100% | 0.21 | 0% |
| near_miss | 20 | 0% | 0.58 | 10% |
| recovery | 20 | 100% | 0.45 | 36% |
| look_around | 20 | 30% | 0.25 | 25% |
| approach_object | 30 | 0% | 0.39 | 36% |

Note: the v1 expert reverses a lot (45% of states moving backward): starts have random headings and MPPI backs up to
turn around. That is what v1 trained on too.

**Status:** built, not yet trained. **Next:** generate 4,000 clips on the cluster, fine-tune with the same recipe
(DATASET_PATH -> `outputs/cosmos/ft_data_v2`), compare v1 vs v2 checkpoints on decision accuracy and in #9/#11.

---

## 11. Find the goal object with the camera, map as you go, explore the unknown (no goal coordinates, no GPS)

**Proposed by:** the user (2026-12-05): "we cannot hand it GPS waypoint. It needs to understand object. Im thinking
maybe add a Yolo Model to it" and "use the camera to create a map of where it is, and what is left undefined in the
map, and go towards that."

**Problem it targets:** in #9 the camera-only car still gets two things for free: the goal's (x, y) coordinates
(straight-line goal cost) and its own true position from the sim. A real car told "go to the red backpack" has
neither.

**User decisions (2026-12-05):** position is *calculated* from the car's own sensors, never handed over; once the
object is found, go to it and ignore everything else, otherwise explore (including into broken NuRec views later);
the user suggested YOLO.

**Detector and licenses (checked 2026-12-05 on the Hugging Face model cards / GitHub LICENSE files):**
Ultralytics YOLOv8 / YOLO11 are AGPL-3.0, which this public MIT repo can't take as a dependency. Permissive options:
OWLv2, OWL-ViT, Grounding DINO, OmDet-Turbo (open vocabulary, Apache-2.0); RT-DETRv2, D-FINE (fast, YOLO-like, 80 COCO
classes, Apache-2.0); YOLOX (Apache-2.0). Chosen: **OWLv2** (`google/owlv2-base-patch16-ensemble`) via transformers
(Apache-2.0), because any text query works ("red backpack", "stop sign").
Zero-shot on sim frames (832x480, `outputs/detector_test/`): OWLv2 finds the sim "backpack" only as **"red object"**
(0.87 near, 0.70 at 2.8 m, 0.50 half out of view, nothing when out of view; "backpack" never fires: it's a red
cylinder). Grounding DINO tiny scores ~0.2 on everything, including empty views: unusable. ~7 s per frame on a
laptop CPU. So in the sim a fast `ColorDetector` (largest red blob) stands in during development; it is *not*
object understanding, and real objects come with NuRec / Blender scenes.

**Change (as options; `--goal coords` = #9 stays the default):** `scripts/camera_only.py --goal object
[--detector color|owl] [--query "red object"]` wraps the camera-only agent in
`sandbox/planner/explore.py: ObjectSeekingAgent`:
- `sandbox/perception/odometry.py`: simulated wheel encoder (3% scale error, noise) + gyro (bias, noise) ->
  dead reckoning from (0, 0, 0) = wherever the car started. The planner's observation state is replaced by this
  estimate, so paths, obstacle points and goals all live in the car's own start frame.
- `sandbox/perception/occupancy.py`: the car's own map (log-odds grid, 0.1 m) from the probe's 9 rays, with the wedge
  between rays filled conservatively; hits trusted only within 2.2 m (the probe reports spurious hits near its 3 m
  range); frontiers = free cells next to unknown; shortest paths by Dijkstra with unknown cells passable (x1.5 cost)
  and extra cost near known obstacles (through the middle of a gap).
- `sandbox/perception/detector.py`: the detector, and `locate()`: the box's bottom edge is where the object meets the
  floor, so ground-plane geometry gives its position (depth = f x camera height / pixels below the horizon).
- Behavior: found -> path to a stop point 0.15 m + half a car short of the object; not found -> path to the nearest
  frontier (distance + turning), dropping it after 6 s without progress or 3 s without moving. The planner gets a
  waypoint 0.8 m along the path. Safety brake (probe) on throughout.
- Tasks: the goal is always `red_backpack`; corridor and dead_end get one placed at their old goal point.
- Tests: `tests/test_explore.py` (odometry vs. the true path, ground-plane locate, own map / frontiers / paths
  around walls, the agent never touches the floor plan or the object's true position).

**Run (v1, sim, no imagination, color detector, 120 s):**
`python scripts/camera_only.py --conditions camera_reactive --goal object --rooms <room> --seconds 120`

**Result v1 (2026-12-05): 3/6, 0 collisions.**

| room | outcome | sim time | safety stops | notes |
|---|---|---|---|---|
| corner | reached | 12.4 s | 2 | |
| living_room | reached | 19.3 s | 0 | seen at ~10 s; estimate of the backpack within ~2 cm (in the start frame) |
| corridor | reached | 71.2 s | 0 | found by exploring |
| doorway | timeout | 120 s | 2123 | saw the backpack *through the door* at t = 1 s (estimate within ~10 cm), then pinned at the door jamb |
| hallway_rooms | timeout | 120 s | 146 | explored the first room in loops; never reached the second |
| dead_end | timeout | 120 s | 38 | |

Doorway root cause: false emergency stops. At the stuck pose (3.70, 2.29, +0.50) the probe's front clearance reads
-0.05 m while the truth is +0.16 m; near the jamb the probe is off by up to 0.2 m. The exploration logic is right;
the camera collision sense isn't accurate enough at door edges (dataset v2 / a depth model).
Odometry drift in these runs: ~0.05 rad heading over 60 s.

**Result v2 (2026-12-06, BUGS #17: plans also checked against the car's own map; the centerline stays in seen or
driven space), same command + `--own-map always` (now the default): 5/6, 0 collisions.** corridor 23.3 s, corner
19.4 s, doorway 20.8 s, dead_end 50.6 s, living_room 19.3 s; hallway_rooms timeout. (`--own-map reverse`: 4/6 with a
side-swipe crash in the hallway.) Doorway and dead_end were never solved camera-only before.

**Fine-tuned Cosmos (7,500 steps, top-6 imagination, before BUGS #17, cluster A5000):** corner 64.2 s, corridor
20.8 s, doorway 24.7 s reached; hallway_rooms and living_room crashed (blind reversing, BUGS #17); dead_end hit the
12 h Slurm limit before its 120 s drive ended. Re-run with the fix pending.

**Next:** better frontier choice (fewer loops), recovery when pinned, the probe at door edges, then the same with
imagination (`camera_imagine_sim`, then Cosmos) and OWLv2 on the cluster GPU.

---

## 10. Cosmos policy mode: the model picks the motion, and its own predicted video checks it

**Proposed by:** the user (2026-12-01): "why didn't we use the policy mode? ... we can try that and predicted
futures."

**Problem it targets:** in #9 the candidates are random command sequences and Cosmos only imagines their video
(forward dynamics). Policy mode generates the motion itself from the current frame and a language goal, *and* returns
the video it expects that motion to produce, so it can propose good candidates (fewer needed) and each comes with its
own imagined future to check.

**Change (planned, as options):** `DiffusersBackend.policy(image, prompt)` (done; needs Cosmos3-Nano, 16B: Edge has
no AV policy). Then two conditions for `scripts/camera_only.py`:
- `camera_cosmos_policy`: follow Nano's predicted path for 0.5 s, replan (pure policy, the goal only as text).
- `camera_cosmos_policy_check`: sample several policy rollouts, score each by its own predicted video (same ray
  checker as #9) + the straight-line goal, execute the best.

**Run:** step 1, zero-shot sanity check on a sandbox frame and a NuRec street frame, 3 prompts x 2 seeds:
`sbatch scripts/slurm/cosmos_policy_smoke.sbatch` -> `outputs/cosmos/policy_smoke/` (paths plot, GIFs, timings).

**Result, step 1 (2026-12-01, Cosmos3-Nano, zero-shot, 4 s chunks, 30 steps, guidance 1.0):**
- Speed / memory: 13 s per 4-second chunk (motion + video), peak 35 GiB on one RTX PRO 6000.
- Real street (NuRec frame at the RC mount, x10): very realistic video, driving under the overpass and through the
  intersection; it goes straight 37-46 m in 4 s (~10 m/s, a normal car speed) and stays within 0.5 m of its lane.
  But **the instruction is ignored**: "left", "right" and "straight" give the same path for a given seed (the seed
  changes more than the prompt).
- Sandbox corridor: useless zero-shot. Within a second the brown wall turns into an outdoor highway, and the
  predicted motion runs 30-104 m forward with up to 12 m of sideways drift (the corridor is 1 m wide, 10 m at x10).
- Takeaway: zero-shot Nano is a plausible "keep driving down the road" policy in real scenes, not a goal-directed
  one, and not usable in the rooms. Next to try: the cookbook's exact prompts and a guidance scale > 1 (the prompt
  may need classifier-free guidance to matter), then the propose-and-check loop on the NuRec street, where the goal
  (a straight-line destination) can pick among seeds even if the prompt can't.

---

## 9. Camera-only driving: no floor plan, Cosmos imagines each candidate's future

**Proposed by:** the user (2026-12-01), on learning that every planner so far used the room map: "we need to do
camera plus Cosmos imagining futures based on actions ... the map would be redundant because a self-driving car
doesn't have access to floor plans."

**Problem it targets:** MPPI's 100% used the exact room geometry for collisions and the floor plan's drivable
route for the goal, plus a perfect state. Cosmos's imagined video could not add anything the map didn't already
know, so no result so far could show whether imagining in pixels helps.

**Change (all options; defaults unchanged, `evaluate.py` still 100% / 100%):**
- `ScoreWeights(goal_source="euclidean")`: straight-line distance to the destination point (a GPS-like waypoint),
  no floor plan; with `collision_source="probe"` the scorer never touches the room.
- `SafetyConfig(clearance_source="probe")` + `Agent(safety_probe=...)`: brake forward motion when the probe on the
  *current* camera frame says the front is < 5 cm from something.
- `sandbox/dynamics/reactive.py`: camera, no imagination (paths checked against the obstacles the probe sees now).
- `scripts/camera_only.py`: same rooms and planner for map_oracle / map_straight / camera_reactive /
  camera_imagine_sim (perfect video model) / camera_cosmos. Tests: `tests/test_camera_only.py` (a room that fails if
  the map is touched).
- Still given to the car: its exact state (odometry is perfect for now) and the destination's coordinates.

**Run:** `python scripts/camera_only.py` (laptop, first four conditions); `--conditions camera_cosmos` on the cluster.

**First run (2026-12-01), discarded as confounded:** map_oracle 6/6, map_straight 4/6, camera_reactive 2/6 (0
collisions, 4 timeouts with hundreds of safety stops), camera_imagine_sim 1/6, camera_cosmos (zero-shot) crashed in
`corner` after 1.5 s. Two problems made the imagination numbers meaningless:
(1) the conditions used different collision checkers: camera_reactive checked the whole car outline against obstacle
points from the probe's rays, while the imagination conditions used the probe's *front-only* clearance number per
frame (blind to the sides and rear). Fixed: `CosmosDynamics(clearance_mode="rays")` (now the default in this script)
uses the same ray checker and only adds the points seen from the imagined viewpoints.
(2) object goals pulled the straight-line planner into the object (BUGS #13).

**Result (re-run with both fixes, 2026-12-01, laptop, 6 config rooms, 40 s limit, same planner settings:
12 candidates, 2 s horizon, replan every 0.5 s):**

| condition | corner | corridor | dead_end | doorway | hallway | living_room | success | collisions | safety stops (total) |
|---|---|---|---|---|---|---|---|---|---|
| map_oracle | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 6/6 | 0 | 0 |
| map_straight | ✓ | ✓ | stuck | ✓ | stuck | ✓ | 4/6 | 0 | 0 |
| camera_reactive (no imagination) | ✓ | ✓ | stuck | stuck | stuck | stuck | 2/6 | 0 | 1,394 |
| camera_imagine_sim (perfect imagination) | ✓ | ✓ | stuck | stuck | **crash** | ✓ | 3/6 | 1 | 8 |

- Imagination got through the living room, where reacting stalled (653 safety stops), and drove far more smoothly
  overall (8 safety stops vs 1,394): it sees the obstacle it will meet *after* turning, so it stops planning into
  things and braking.
- It also crashed once (hallway_rooms, 26 s): the checker only knows what the imagined views show, so a side or rear
  obstacle out of view still counts as free.
- Without the floor plan, dead_end stays unsolved by every camera condition (it needs memory or exploration), and
  doorway too (3 m from the goal, no thrashing, just never finds the door).
- Video of the living-room run (camera + perfect imagination, reaches the backpack in 27.7 s, no map):
  `media/camera_only_imagination_living_room.mp4` (left: map for display only, with candidate plans; right: the
  camera and the imagined futures). Re-make: `python scripts/camera_only.py --conditions camera_imagine_sim
  --rooms living_room --video`.
- 6 rooms, one seed each: suggestive, not conclusive (a one-room difference). Next: the same comparison on ~50 seeded
  random tasks (CPU array on the cluster), and camera_cosmos (cluster GPU, running) to see where Cosmos falls between
  reactive and perfect imagination.

**Result, camera_cosmos (zero-shot Cosmos3-Edge, cluster, 2026-12-02; jobs 14012299_0 RTX PRO 6000, 14012544_[1-5]
A5000; `outputs/camera_only_cluster/<room>/results.json`): 1/6, 0 collisions.**

| room | outcome | final distance | safety stops | wall time for 40 s of driving |
|---|---|---|---|---|
| corridor | ✓ 27.8 s | 0.23 m | 0 | 106 min |
| corner | stuck | 3.27 m | 654 | 47 min (RTX PRO 6000) |
| dead_end | stuck | 1.81 m | 0 | 143 min |
| doorway | stuck | 2.98 m | 693 | 145 min |
| hallway_rooms | stuck | 2.37 m | 589 | 145 min |
| living_room | stuck | 2.75 m | 718 | 143 min |

So untrained Cosmos (1/6) is *below* reacting to the current frame (2/6) and far below perfect imagination (3/6):
it imagines the scene staying almost frozen, so its futures add nothing, and the safety brake does the steering
(hundreds of stops). Also far too slow: ~2 h of A5000 time per 40 s of driving (~9 s per imagined candidate). Next:
the fine-tuned checkpoint (4 GPUs x 7,500 steps, training loss 0.61 -> 0.28; exporting to diffusers), and only
imagining the few best candidates.

---

## 8. Train the virtual RC car to drive a real NuRec street (imitation + recovery views)

**Proposed by:** the user (2026-12-01): "can we train a virtual RC car"; chose imitation with recovery
views over PPO and zero-shot Cosmos, and to build it themselves with guidance.

**Problem it targets:** a policy trained only on the recorded drive never sees itself off the path, so
small steering errors compound (covariate shift). NuRec can render the camera off the path, so recovery
examples are free (NVIDIA PilotNet's side-camera trick, but with any offset).

**Change (in progress, `sandbox/nurec/imitation.py`):** teacher = pure-pursuit steering toward the
recorded path; dataset = NuRec renders at sampled lateral/heading offsets labeled by the teacher;
student = small CNN camera -> steering; closed loop = RC-car bicycle model at x10 driving the scene.
Ablation: the student trained on on-path views only.

**Run:** pending. **Result:** pending (metrics: mean/max lateral error, distance before > 2 m off path).

---

## 7. Cosmos drives the RC car in a real reconstructed scene (NuRec), choosing actions

**Proposed by:** the user (2026-12-01): "right now it's just in a made-up world, I want to test it with
high-resolution cameras ... predict the next action ... using Cosmos data ... let's do NuRec, and RC
car still ... I want to make Cosmos drive in a real scene." Also: eventually see a non-bicycle
vehicle model in a 3D visualization.

**Problem it targets:** the sandbox rooms are flat-shaded and nothing like Cosmos's training data, so
zero-shot Cosmos invents scenery (#5). Real camera views are where Cosmos should be strong.

**Change (planned):**
- Scenes: NVIDIA's `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`, real drives rebuilt as 3D scenes
  that can be rendered from new camera poses, so the car can leave the recorded path (closed loop).
- Cosmos in *policy* mode (camera frame -> next actions) instead of forward dynamics only; the
  sandbox's safety filter and/or the forward-dynamics world model still check its choices.
- The RC car stays: its dynamics drive a full-size scene through world scale x10 (same trick as #5).
- Later: a non-bicycle vehicle model and a 3D Rerun view of the scene + car.
- Kept as a new option/backend; the sandbox rooms stay the default.

**Run:** pending; plan and sourced facts in docs/NUREC.md. Needs the user's Hugging Face license acceptance.

**Result:** pending.

---

## 6. Collisions from a camera-frame probe instead of the map

**Proposed by:** the spec (Cosmos stage, frame-to-state probe step): a video model predicts pictures, so the scorer needs a
frame-to-state probe. Chose "front-of-car clearance" as the probe's target (no map needed for safety).

**Change:** `sandbox/probe.py` (CNN: one 160x96 frame -> 9 ray distances + front clearance), model in
`models/probe.pt`; `ScoreWeights.collision_source = "probe"` takes hits/proximity from the probe on each
imagined frame (default stays `"map"`). Goal progress still uses the map.

**Probe accuracy** (3k held-out frames, new rooms/poses; `models/probe_history.json`): ray MAE 5.5 cm,
front-clearance MAE 8.3 cm, flags 78% of poses within 2 cm of a solid, 1% false alarms when > 15 cm clear.
Command: `python -m sandbox.probe --frames 30000 --epochs 15` (20 min on an M4).

**Planning result** with the sim-render stand-in as the video model (12 candidates, 2 s horizon, replan every
0.5 s, one run per room, seed 0, `python scripts/run_cosmos_mpc.py --backend sim --room R --collision C`):

| room | probe | map |
|---|---|---|
| living_room | reached, 14.1 s | reached, 13.2 s |
| doorway | not reached in 40 s (hovered beside the divider, no crash) | reached, 15.7 s |
| dead_end | reached, 16.6 s | reached, 20.4 s |

The safety filter (bicycle + map) made 0 emergency stops in every run, so the probe alone avoided crashes.

**Takeaway:** probe-only collision checking works in open rooms; at the doorway it is too cautious (door
edges in view read as 14-30 cm clearance, so plans through the gap look risky). Next: more probe data near
gaps, or `collision_source="both"`. One seed per room, so treat as a first look.

---

## 5. World scale for Cosmos's AV actions

**Proposed by:** Claude, while mapping the sandbox to Cosmos 3's AV action format (docs/COSMOS.md).

**Problem it targets:** Cosmos's AV domain was trained on real cars: camera ~1.5 m up, moving several
m/s. Our 1/10-scale car's camera is 0.12 m up and moves ~0.5 m/s. Camera images don't change if the
whole world is scaled up, so the same pictures are equally consistent with "a full-size car in a 10x
room". Reporting translations x10 should put our motion in the range the model knows.

**Change:** `states_to_av_actions(..., world_scale=10)` (default in the Cosmos code); `world_scale=1`
means true meters.

**Run:** on the cluster, the same 8 clips with both settings:
`sbatch scripts/slurm/cosmos_zero_shot.sbatch` and
`ARGS="--world-scale 1 --out outputs/cosmos/zero_shot_ws1" sbatch scripts/slurm/cosmos_zero_shot.sbatch`

**Result** (Cosmos3-Edge zero-shot, the same 8 clips, coarse 104x60 PSNR in dB vs the real frames,
higher is better; "frozen" = repeating frame 0):

| | 1 s | 3 s | 6 s |
|---|---|---|---|
| world_scale 10 | 17.3 | 14.4 | 13.5 |
| world_scale 1 | 17.9 | 14.7 | 14.0 |
| frozen frame 0 | 17.6 | 14.3 | 13.9 |

**Fine-tuned (2026-12-05, world scale 10, same clips):** 2,500 / 5,000 / 7,500 steps: 21.2 / 22.4 / **24.5** dB at
1 s, 16.8 / 17.0 / **18.5** at 3 s, 16.5 / 16.6 / **17.0** at 6 s. Fine-tuning fixes what zero-shot couldn't.
**Unseen rooms (24 clips in new random rooms, `--held-out`):** fine-tuned 24.3 / 18.4 / 17.6 dB vs zero-shot
18.7 / 14.6 / 14.2 vs frozen 18.1 / 15.2 / 14.8: it generalizes to new layouts of the same style.

**Takeaway:** no real difference: both scales are within ~0.5 dB of just repeating the first frame,
so zero-shot quality doesn't depend on the scale. The GIFs show why: the camera turns the right way,
but the model doesn't keep the room's look (it invents walls, a figure, even an outdoor road in the
corridor). World scale stays 10 for fine-tuning (motion in the range of the AV data); revisit if the
fine-tuned model struggles with speed.

---

## 4. Give PPO the map's which-way hint

**Why:** test whether the lidar policy fails the doorway for lack of *information* (where is the
door?) rather than exploration or reward. The MPC scorer has the whole map; this gives PPO the
same knowledge in compact form.

**Change:** `NavObsConfig(nav_hint=True)`: the observation adds the direction of steepest descent
of the geodesic cost-to-go (in the car frame) and its value. Inside the dead-end trap facing the
goal, the hint points back out of the trap.

**Run:** `python -m sandbox.rl.train_ppo --name lidar_map --nav-hint`

**Result** (40 doorway tasks, no epsilon):

| policy | goal through the door (31) | same room (9) |
|---|---|---|
| lidar only, 2M steps | 9 reached, 9 crash, 13 stuck | 7 reached |
| lidar + map hint, 1.5M steps | **29 reached, 2 crash, 0 stuck** | **9 reached** |

**Takeaway:** the doorway failure was missing information. 50-task eval: 82% success, 18%
collision, 0% timeout (final policy; doorway 28/31 through the door).

---

## 3. Exponential no-progress penalty + wall-clearance penalty

**Proposed by:** the user: "exponentially increasing function for time spent at the same spot, and
distance between car perimeter and wall detected".

**Problem it targets:** (a) idea 2's constant penalty charges a careful 3-point turn the same per
step as a 10 s stall; an exponential keeps short pauses nearly free and makes long stalls costly.
(b) the policy only learns about walls from the -10 at impact; a clearance penalty gives a dense
warning signal before it.

**Change (`EXP_PROX_REWARD` in `sandbox/rl/nav_env.py`):**
- No-progress penalty per step = 0.003 x (2^(k/50) - 1) for k steps past the 2 s grace period
  (doubles every 2.5 s); episode still ends after 15 s without progress.
- Safeguard: an exponential eventually beats any fixed crash penalty, which would make crashing
  on purpose the cheapest escape. With the 15 s cutoff the worst-case total is 8.3 < 10 collision
  (`RewardConfig.worst_stuck_total()`, checked by a test).
- Clearance: distance from 16 points on the car's outline (the rectangle perimeter) to the nearest
  solid; penalty 0.05 x ((0.15 - clearance) / 0.15)^2 per step when closer than 15 cm. The doorway
  leaves ~25 cm per side, so driving through it is free.
- Stuck timer in the observation (as in idea 2).

**Run:** `python -m sandbox.rl.train_ppo --name lidar_exp_prox --reward exp_prox`

**Result** (2M steps, same 50 eval tasks; doorway test on the same 40 tasks as idea 1):

| policy | success | collision | timeout | doorway: through the door / same room |
|---|---|---|---|---|
| lidar, original reward | 52% | 20% | 28% | 9/31, 7/9 |
| + lingering penalty (idea 2) | 64% | 24% | 12% | 20/31, 7/9 |
| **+ exp. stuck & wall clearance (this)** | **76%** | 20% | **4%** | 19/31, **9/9** |

**Takeaway:** best lidar-only policy. The exponential no-progress penalty nearly eliminates
timeouts (28% -> 4%). The wall-clearance penalty did *not* reduce collisions (still ~20%); a
next step would be to also give the policy the clearance as an input, or a larger weight, or a
safety filter like MPC's. One training seed per variant: differences under ~10 points are within
noise.

---

## 2. Penalize lingering in the same spot (no-progress penalty)

**Proposed by:** the user, after watching the lidar PPO policy circle on the wrong side of the
doorway divider for minutes instead of trying the door.

**Problem it targets:** the original reward pays for geodesic progress and charges only 0.005 per
step. Circling for 30 s without progress costs ~3 in total, less than a collision (5), so
hovering in place is a "safe" strategy the policy learned to prefer over trying something new.

**Change (`RewardConfig` / `STUCK_REWARD` in `sandbox/rl/nav_env.py`):**
- "Stuck" = the car hasn't beaten its best geodesic distance to the goal by 5 cm. Moving around
  without getting closer counts as stuck, which is what was observed.
- After 2 s stuck, every further step costs an extra 0.02.
- After 15 s stuck, the episode ends.
- Collision penalty raised from 5 to 10, so the most the stuck penalty can add up to
  (260 steps x 0.025 = 6.5) is always less than crashing. Otherwise crashing on purpose would be
  the cheapest way out.
- Observation gains a stuck timer (time since last progress), so the policy can tell "just got
  here" from "been circling for 10 s" and learn to switch behavior. Without it the penalty would
  depend on something the policy can't see.

**Run:** `python -m sandbox.rl.train_ppo --name lidar_stuck --stuck` (2M steps), then the doorway
split test (goal through the door vs. same room) and the 50-task eval.

**Result** (2M steps, same 50 eval tasks): success 52% -> **64%** (peak 78% at 1.25M steps),
timeouts 28% -> 12%, collisions 20% -> 24%. Doorway test: through the door 9/31 -> **20/31**, stuck
13 -> 6. The doorway showcase GIF reaches the goal at every checkpoint (the original reward's
final policy crashes into the divider).

**Takeaway:** the idea worked: making hovering expensive (and letting the policy see how long it
has been stuck) more than doubled doorway success with the same lidar-only sensing. Led to idea 3.

---

## 1. Epsilon-greedy for the PPO policy

**Proposed by:** the user ("need it to be greedy then, have an epsilon"), after the lidar PPO policy
got stuck against the doorway divider.

**Change (`PPOAgent(epsilon=..., burst=10)`):** at run time the policy is greedy (deterministic). With
probability epsilon per step it instead holds one random command for 10 steps (0.5 s); a single
random 50 ms step barely moves the car. Only at run time: adding epsilon-greedy to PPO *training*
would make it learn from actions it didn't choose, which breaks PPO's update (PPO already
explores during training by sampling from its own action distribution).

**Result** (lidar policy, 2M steps, 40 doorway tasks, eval noise on):

| epsilon | goal through the door (31) | same room (9) |
|---|---|---|
| 0 | 9 reached, 9 crash, 13 stuck | 7 reached |
| 0.02 | 9 reached, 14 crash, 8 stuck | 7 reached |
| 0.05 | 11 reached, 8 crash, 12 stuck | 8 reached |
| 0.1 | 6 reached, 17 crash, 8 stuck | 4 reached |
| 0.2 | 0 reached, 25 crash, 6 stuck | 1 reached |

**Takeaway:** random bursts turn "stuck" into "crash" (no safety filter on PPO, and the policy still
doesn't know where the door is). 0.05 is the best setting but within noise of 0. The bottleneck is
information (where is the door?) and the reward (hovering was cheap), not exploration at run time;
that led to idea 2 and the map-hint variant.

---

## Template

```markdown
## N. <idea>

**Proposed by:** who, and what prompted it.
**Problem it targets:** why the current behavior happens.
**Change:** what was added and where (as an option, default unchanged).
**Run:** the exact command(s).
**Result:** numbers, before vs. after, same tasks.
**Takeaway:** what it tells us, what to try next.
```
