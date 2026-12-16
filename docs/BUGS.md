# Bug log

Every bug found and fixed in this repo, newest first. Each entry records what was seen, why it
happened, what changed, and how the fix was checked, so the same mistake isn't made twice
when the dynamics model is swapped (learned MLP, Cosmos 3, real car).

Add an entry for every fix. Template at the bottom.

| # | Date | Area | Bug | Commit |
|---|---|---|---|---|
| 22 | 2026-12-16 | Cosmos | Cosmos was shown one still frame, so it could never know how fast a ball rolls | (this commit) |
| 21 | 2026-12-07 | data / clips | Moving-ball clip generation crashed on expert clips (`Task` has no `seed`) | (this commit) |
| 20 | 2026-12-07 | camera-only / imagination | Perfect imagination drew the view from the wrong place when the car plans in its odometry frame | (this commit) |
| 19 | 2026-12-07 | safety / camera-only | Car never moved in the realistic living room: the probe's front head false-alarmed and the brake held it forever | (this commit) |
| 18 | 2026-12-06 | Cosmos eval | Speed sweep PSNR inflated by parked windows (frozen = inf) | (this commit) |
| 17 | 2026-12-06 | planner / camera-only | Camera-only car backed (and turned) into obstacles it couldn't see | (this commit) |
| 16 | 2026-12-05 | Cosmos | Fine-tuned Cosmos crashed on the first denoising step (converter wrote the wrong backbone config) | (this commit) |
| 15 | 2026-12-05 | cluster / Cosmos | Diffusers conversion refused the Edge checkpoint (old diffusers in the framework venv) | (this commit) |
| 14 | 2026-12-05 | cluster / Cosmos | Exporting the fine-tuned checkpoint failed: `Missing key _type` | (this commit) |
| 13 | 2026-12-01 | planner / camera-only | Straight-line goal drove the car into the goal object | `7a68f1d` |
| 12 | 2026-12-01 | cluster / NuRec | Renderer container pull OOM-killed; uv builds fail on NFS home too | `6eff166` |
| 11 | 2026-12-01 | cluster / fine-tuning | 10k-step fine-tune crashed at step 1000 (LR schedule ran out) | `0180cb7` |
| 10 | 2026-12-01 | cluster / fine-tuning | Fine-tune smoke test segfaulted in NCCL before step 1 | `f9da10d` |
| 9 | 2026-12-01 | cluster / fine-tuning | Fine-tune setup died: framework couldn't find `uv` | `894ee55` |
| 8 | 2026-11-30 | eval / learning | Open-loop reference model used the wrong top speed | `841f06a` |
| 7 | 2026-11-30 | planner / cost-to-go | Car parks on the wrong side of a thin wall from the goal | `37f4f50` |
| 6 | 2026-11-30 | planner / goals | Car parks forever short of a goal clicked inside or against a wall | `4b8db6e` |
| 5 | 2026-11-30 | planner / scorer | Car freezes when it starts inside the collision safety margin | `d8ca768` |
| 4 | 2026-11-30 | planner | Planner ignores the one-step actuation delay, clips obstacles | `aed3104` |
| 3 | 2026-11-30 | viz | `run_manual.py` crashes: Rerun viewer not found | `86cbe83` |
| 2 | 2026-11-30 | env / camera | Overflow warning from shading columns where the ray hits nothing | `fd192f5` |
| 1 | 2026-11-30 | configs | `hallway_rooms` doorway overlaps a dividing wall | `fc3f4b8` |

---

## 22. Cosmos was shown one still frame, so it could never know how fast a ball rolls

**Symptom:** after three fine-tunes, imagined balls were drawn well but ended up in the wrong place. v4m, trained on
moving balls for 40,000 steps, moved a ball no better than repeating the last frame (EXPERIMENTS #17).
**Cause:** both NVIDIA's training recipe (`build_sequence_plan_from_mode`: `condition_frame_indexes_vision = [0]`) and
diffusers' `prepare_latents` (`vision_condition_frames = [0]`) give the model exactly one clean frame in forward dynamics.
A still picture has no speed in it, so no amount of training could teach where the ball goes; the best answer was a guess.
The model itself accepts any clean prefix.
**Also wrong:** only 1,670 of v4m's 4,000 "ball" clips have a window with a ball in view (`scripts/mover_windows.py`), so
most of its training showed nothing moving.
**Fix:** `cosmos.allow_history` + `DiffusersBackend.generate(past frames)` at inference; `HISTORY` and `WINDOWS` options in
`cosmos_ft/av_clip_dataset.py` for training. One frame stays the default everywhere, so old results are comparable.
**Verification:** EXPERIMENTS #20. After retraining with 9 past frames, the ball is drawn where it really goes in 72% of frames
0-1 s ahead (v4m: 31%; same retrained model shown one picture: 36%). Past frames without retraining don't help (34%).
**Regression tests:** `tests/test_world_model.py::test_allow_history_gives_the_model_all_past_frames`,
`::test_training_shows_past_frames`, `::test_cosmos_history_must_fill_whole_latents`.
**Lesson:** before training a model to predict X, check that its input contains the information X depends on.

## 21. Moving-ball clip generation crashed on expert clips (`Task` has no `seed`)

**Symptom:** the overnight v4m chain (EXPERIMENTS #17) stopped at its first job: `make_clips.py --v2 --movers 2` died
after 18 s with `AttributeError: 'Task' object has no attribute 'seed'` (job 14127629), so the fine-tune, export and
evals behind it never ran.
**Cause:** the movers option for the expert source (`clips.make_clip`) rebuilt the task as `Task(task.seed, ...)`;
the field is `idx`. The test only generated a `crash` clip, which takes the other code path (`clips_v2._episode`).
**Fix:** `dataclasses.replace(task, room=room)`.
**Verification:** pytest; the chain re-run.
**Regression test:** `tests/test_movers.py::test_training_clips_can_show_balls_rolling_across_the_route` now also
makes expert clips with balls.

## 20. Perfect imagination drew the view from the wrong place when the car plans in its odometry frame

**Symptom:** smoke run of the moving-obstacle benchmark (EXPERIMENTS #17), task_100003: the perfect-imagination car
(`camera_imagine_sim`) drove into the west wall at 2.9 s, with and without the balls, while the no-imagination car
didn't. In the video the chosen plan's imagined frames show the open room while the real camera faces the wall.
**Cause:** since EXPERIMENTS #11 the object-seeking car plans in its own odometry frame (its start is the origin).
`SimRenderBackend` (the oracle that renders the true room) took that state as a true room pose, so it drew every
imagined future from somewhere else in the room. Cosmos is unaffected (it only uses the current image + each plan's
relative motion). #9's perfect-imagination numbers are unaffected (the car was given its exact state then); no
object-mode perfect-imagination results had been reported.
**Fix:** `SimRenderBackend.true_state`: an oracle hook for the car's true pose; each plan's relative motion is applied
to it. `camera_only.py` sets it for `camera_imagine_sim`. Default None = the old behavior for callers whose state is
already a room pose (`distill_teacher.py` sim views).
**Verification:** task_100003 re-run on the cluster (below, EXPERIMENTS #17).
**Regression test:** `tests/test_movers.py::test_perfect_imagination_draws_from_the_true_pose_when_the_car_plans_in_its_odometry_frame`.

## 19. Car never moved in the realistic living room: the probe's front head false-alarmed and the brake held it forever

**Symptom:** with the realistic probe (`models/probe_real.pt`), the no-imagination explorer in the held-out
`livingroom_rand_3` found the sofa at once ("FOUND: going to it") but sat at its start pose for the full 120 s: timeout,
2,384 safety stops, 4.20 m from the goal (`outputs/drives_v3/living_reactive/` on the cluster; job 14126587).
**Cause:** reproduced headlessly at the start pose (`outputs/diag_start.py`): the probe's rays are right (1.4-3 m vs
truth 1.8-3 m) but its front-clearance head reads -0.01 m where the truth is 0.45 m. The probe safety brake fires
when that head is < 5 cm, so every forward command is cut; the car doesn't move, so the prerendered frame doesn't
change, so the reading never changes: a deadlock. On 2,000 frames from the 2 held-out rooms the head brakes on 15% of
frames with >= 30 cm of room (25% of all safe frames). (The old raycaster probe brakes on all of them.)
**Fix:** `SafetyConfig.probe_confirm_rays_m` / `camera_only.py --brake-confirm-rays M`: brake only if the head says
< 5 cm *and* the probe's own 9 rays put an obstacle within M of the car's front outline
(`safety.ray_front_clearance`). On the same held-out frames, M = 0.2: false brakes with >= 30 cm of room 15% -> 0%,
all false brakes 25% -> 9%; catches 52% of true contacts instead of 67% (many are beside the car, outside the view,
which the own-map check of BUGS #17 covers). Default None = the original behavior, so the sandbox results stand.
**Verification:** re-drive of the living room with `--brake-confirm-rays 0.2` (EXPERIMENTS #13).
**Regression test:** `tests/test_camera_only.py::test_brake_needs_the_rays_to_agree_when_confirm_is_on`.

## 18. Speed sweep PSNR inflated by parked windows (frozen = inf)

**Symptom:** the first `cosmos_speed.py` runs printed "frozen inf/inf" and coarse PSNR ~31-32 dB at every step count,
far above the 24 dB the full-clip eval measured.
**Cause:** clips hold the car still after it reaches its goal (`make_clip`), so some 2 s windows are parked: the real
frames never change, the frozen frame is a perfect prediction (PSNR = inf), and an easy static window inflates the
model's mean. Timing numbers were unaffected.
**Fix:** `windows()` drops windows where the car moves < 0.3 m and turns < 0.3 rad; means skip non-finite values;
16 held-out clips by default so enough moving windows remain.
**Verification:** re-run of the sweep (EXPERIMENTS #14). **Regression test:** `tests/test_cosmos_speed.py::test_parked_windows_are_dropped`.

## 17. Camera-only car backed (and turned) into obstacles it couldn't see

**Symptom:** fine-tuned Cosmos on the object-goal task (#11) crashed in living_room at 37.7 s with 0 safety stops.
The replay with `--video` reproduced it exactly (`outputs/crash_replay/`, slow motion in `crash_slowmo.mp4`): nose
against the green box, the car chose a plan that backs away; the imagined futures were *right* (the green box
shrinks), but the brown table was behind the car and it reversed into the table's corner. After the first fix, the
no-imagination explorer side-swiped the yellow crate in hallway_rooms while turning right around it.
**Cause:** collisions came only from the forward camera (the probe on the current / imagined frames). Anything behind
or beside the car counts as free, and the safety brake only guards forward throttle. The car's own map (#11) had
the table, but was only used for routing, never for collision checks.
**Fix:** `sandbox/planner/explore.py: OwnMapClearance` wraps the planner's models (incl. the top-k prefilter) for the
object-seeking agent: each candidate's clearance = min(model clearance, own-map clearance): the disc cover's distance
to obstacles the car has seen, and the car's centerline must stay in space it has seen or driven over
(`OccupancyGrid.mark_driven` marks its own footprint every step). Option `--own-map off|reverse|always` (default
always: also during forward turns; `reverse` only when backing up; `off` = #11 v1).
**Verification:** no-imagination explorer, 6 rooms, 120 s (laptop): off 3/6, 0 crashes; reverse 4/6, 1 crash
(hallway side-swipe); **always 5/6, 0 crashes** (corridor 23.3 s, corner 19.4 s, doorway 20.8 s, dead_end 50.6 s,
living_room 19.3 s; hallway timeout). pytest + evaluate.py unchanged (the map-based agents don't use this).
**Regression tests:** `tests/test_explore.py::test_reversing_into_an_obstacle_seen_earlier_is_a_collision`,
`::test_reversing_only_into_space_seen_or_driven_over`, `::test_turning_never_sweeps_the_body_through_unseen_space`.

## 16. Fine-tuned Cosmos crashed on the first denoising step (converter wrote the wrong backbone config)

**Symptom:** the converted checkpoints (iter 2500 / 5000 / 7500) loaded, then every generation died at step 0/30 with
`CUDA error: device-side assert triggered` / `vectorized gather kernel index out of bounds` in
`transformer_cosmos3.py: hidden_states[text_indexes] = packed_text_embedding` (jobs 14080244-6).
**Cause:** the converted `transformer/config.json` differs from the official Cosmos3-Edge release: no
`backbone_type: cosmos3_edge_nemotron_dense`, no `temporal_compression_factor`, and `rope_scaling` = plain RoPE instead
of M-RoPE `[24, 20, 20]`, so diffusers builds a different backbone around the Edge weights. The weights are fine: same
549 tensors, names, shapes and dtypes as the release; text/understanding weights unchanged (0.0 relative change),
generation weights moved ~7-9% (sampled).
**Fix:** `cosmos_ft/assemble_diffusers.py`: the official release folder (symlinked) with only the transformer weight
shards + index replaced by the fine-tuned ones; refuses if the tensor layout differs. `cosmos_export.sbatch` writes
it to `export_<iter>/planner/`, which is what the planner loads.
**Verification:** the video-prediction evals on the 8 held-out clips (EXPERIMENTS #9 / COSMOS.md).
**Regression test:** `tests/test_cosmos_assemble.py`.

## 15. Diffusers conversion refused the Edge checkpoint (old diffusers in the framework venv)

**Symptom:** after the export step worked (7.3 GB safetensors per checkpoint), `convert_model_to_diffusers` stopped
with `RuntimeError: This Diffusers build cannot convert a Cosmos3 Edge checkpoint: its Cosmos3OmniTransformer does not
accept ... ['hidden_act', 'qk_norm_for_text']` (jobs 14079826-8).
**Cause:** the cosmos-framework venv pins `diffusers>=0.39.0` (installed 0.39.0), which predates Cosmos3-Edge support.
The AVSandbox venv's diffusers from git (0.44.0.dev0) has it, but needs huggingface_hub 2.x, transformers 5.x,
tokenizers 0.23, httpx2/httpcore2 and truststore; swapping one package at a time fails on the next import.
**Fix:** `cosmos_ft/diffusers_overlay.py` links exactly those packages (with their dist-info) from the AVSandbox venv
into `/usr/xtmp/$USER/diffusers_overlay`, which goes first on PYTHONPATH for the conversion step only. Neither venv is
changed (training keeps its pinned versions). `cosmos_export.sbatch` builds the overlay and gains `CONVERT_ONLY=1`.
**Then:** the converter stopped fetching the Wan2.2 VAE weights (`couldn't connect to 'https://huggingface.co'`, then a 404 on the `.bin` fallback); only the VAE's config was cached. Fix: cache the VAE and the pinned Cosmos3-Edge revision once from the login node (commands in `cosmos_export.sbatch`) and run the conversion with `HF_HUB_OFFLINE=1`.
**Verification:** the converter's imports pass with the overlay (`IMPORT OK 0.44.0.dev0 2.5.0`); conversions of iter
2500 / 5000 / 7500 (EXPERIMENTS #9).
**Regression test:** `tests/test_slurm.py::test_conversion_uses_the_newer_diffusers_overlay`.

## 14. Exporting the fine-tuned checkpoint failed: `Missing key _type`

**Symptom:** `RUN=outputs/cosmos/ft_runs/iters_7500_gpus_4 sbatch scripts/slurm/cosmos_export.sbatch` (job 14079417)
died after 41 s in `export_model` with `omegaconf.errors.ConfigKeyError: Missing key _type`, before loading weights.
**Cause:** for Cosmos3-Edge action models the exporter loads the *full* training config (to write the action-policy
metadata) via `structure_config()`, which needs a root `_type` key. The SFT-TOML training run's `config.yaml` has no
`_type` (it's the inspection dump). The run's `config.pkl` is the same finalized config and loads as a `Config`.
**Fix:** `cosmos_ft/export_with_pkl.py` runs NVIDIA's `export_model` unchanged, but redirects its full-config load
to `config.pkl`; `cosmos_export.sbatch` uses it. The framework itself is untouched.
**Second failure:** with config.pkl, the Edge action-policy metadata lookup then died with `Key 'dataloaders' is not in struct`: it only looks at `dataloader_train.dataloaders.action_data...`, while our run nests the dataset under `dataloader_train.dataloader.datasets.<name>`. The wrapper also supplies that metadata (chunk 20 from the config; 10 fps and domain "av", which `cosmos_ft/av_clip_dataset.py` gives every sample).
**Verification:** export jobs for iter 2500 / 5000 / 7500 (see EXPERIMENTS #9).
**Regression test:** `tests/test_slurm.py::test_export_loads_the_pickled_training_config`.

## 13. Straight-line goal drove the car into the goal object

**Seen:** EXPERIMENTS #9 first run, `camera_imagine_sim` in `living_room`: the car collided 0.02 m from the goal.
The goal there is an object ("near red_backpack").

**Cause:** `goal_source="euclidean"` (new, camera-only) measured the distance to the goal object's *center*.
The geodesic field (the map planner) seeds the goal region around the object's surface; the straight-line cost
has its minimum inside the object, so the best-scoring plan drives into it.

**Fix:** for object targets the straight-line distance is reduced by half a car length + an assumed object radius
(`ScoreWeights.goal_standoff_m = 0.25`) and clipped at 0: anywhere within that stand-off counts as "there". Point
targets are unchanged.

**Verified:** re-run of EXPERIMENTS #9 (see its result).

**Regression test:** `tests/test_camera_only.py::test_object_goal_stops_short_instead_of_driving_into_the_object`.

**Lesson:** a new goal cost needs the same "where is the goal satisfied" rule as the env's success check.

---

## 12. Renderer container pull OOM-killed; uv builds fail on NFS home too

**Seen:** (a) `nre_pull.sbatch` (job 13987819, 32 GB) died in `mksquashfs` with "Detected 1 oom_kill
event" while turning NVIDIA's 14 GB NRE image into a `.sif`. (b) Installing the new `nurec` extra
in `~/AVSandbox` failed: `error: [Errno 39] Directory not empty: ~/.cache/uv/builds-v0/...egg-info`.

**Cause:** (a) Apptainer's build directory was `/tmp`, which on the compute nodes is a RAM disk
(tmpfs), so the unpacked image counted against the job's memory. (b) home is NFS like xtmp (#9's
neighbor in COMPUTE.md); uv's temporary build folder can't always be deleted there.

**Fix:** (a) `APPTAINER_TMPDIR=/usr/xtmp/$USER/nurec/apptainer-tmp` (removed at exit), 64 GB.
(b) install with `UV_CACHE_DIR=/tmp/$USER-uv UV_LINK_MODE=copy` (node-local), in `night.sh` and
COMPUTE.md.

**Verified:** (b) the install succeeded and `sandbox.nurec.client` compiles its protos on the
cluster. (a) the re-queued pull (job 13987834) built the 14 GB image in 23 min.

**Regression test:** `tests/test_slurm.py::test_apptainer_build_does_not_use_the_tmpfs_tmp`.

**Lesson:** on this cluster, `/tmp` is memory and home/xtmp are NFS; pick the disk by file size and
by whether the tool deletes as it goes.

---

## 11. 10k-step fine-tune crashed at step 1000 (LR schedule ran out)

**Seen:** `ITERS=10000` fine-tune (job 13987564) trained normally (0.61 s/step, loss ~0.3) and then
died right after step 1000 with `omegaconf.errors.KeyValidationError: ListConfig indices must be
integers or slices, not NoneType`, raised from `lr_scheduler.py: schedule` <- `optimizer.step`.

**Cause:** `cosmos_ft/action_fd_av_edge.py` sets `scheduler.cycle_lengths=[1000]` (copied from the
pilot). The job overrode `trainer.max_iter` but not the schedule, so at step 1001 the scheduler's
`find_in_interval` finds no cycle and returns None. The 1000-step pilot never reached that point.

**Fix:** `cosmos_ft.sbatch` passes `scheduler.cycle_lengths=[$ITERS]` with `trainer.max_iter=$ITERS`,
so warm-up + linear decay always spans the whole run. Re-queued the 10k run.

**Verified:** the re-queued run (job 13987641) went past step 1000 and finished all 10,000 steps.

**Regression test:** `tests/test_slurm.py::test_finetune_job_stretches_the_lr_schedule_to_the_run_length`.

**Lesson:** when a run-length knob is overridden, check every config value derived from it
(LR cycle, warm-up, checkpoint spacing).

---

## 10. Fine-tune smoke test segfaulted in NCCL before step 1

**Seen:** the 10-step smoke test (job 13987334, RTX PRO 6000 on compsci-cluster-fitz-49) died with
`Signal 11 (SIGSEGV)` right after the config was saved, before any training step. The stack is in
`ncclNetPluginInit` <- `ncclCommInitRankConfig` <- `ProcessGroupNCCL::barrier`.

**Cause:** even a one-GPU torchrun creates an NCCL communicator, and NCCL's network plugin
initialization crashes on these nodes (the plugin/InfiniBand probe, not our code or the model).

**Fix:** `cosmos_ft.sbatch` sets `NCCL_NET_PLUGIN=none NCCL_IB_DISABLE=1`. One GPU needs no network
transport. Re-queued smoke -> pilot.

**Verified:** a 1-GPU torchrun barrier + all_reduce on an RTX PRO 6000 node (`srun`, the framework's
venv): with the defaults it never printed OK; with only `NCCL_NET_PLUGIN=none` it also didn't; with
both variables it printed `OK none 1.0`.

**Regression test:** `tests/test_slurm.py::test_finetune_job_disables_the_nccl_net_plugin`.

**Lesson:** on a new cluster, run a 1-minute NCCL barrier test before a long distributed job.

---

## 9. Fine-tune setup died: framework couldn't find `uv`

**Seen:** `cosmos_ft_setup.sbatch` (job 13987299) installed cosmos-framework fine, then failed at
the Edge -> DCP conversion with `FileNotFoundError: [Errno 2] No such file or directory: 'uv'`.
The smoke and pilot jobs depended on it (`afterok`), so they could never start.

**Cause:** cosmos-framework downloads checkpoints by running `uv run --project ... hf download`
as a subprocess (`cosmos_framework/utils/checkpoint_db.py`). Our job installs the pinned uv to
`~/.local/uv-0.11.29` but called it by full path, so `uv` wasn't on the job's PATH.

**Fix:** both fine-tune jobs `export PATH="$HOME/.local/uv-0.11.29:$PATH"`. Cancelled the stuck
smoke/pilot jobs and queued setup -> smoke -> pilot again.

**Verified:** the re-queued setup (job 13987333) converted the checkpoint (6.4 GB) and finished.

**Regression test:** `tests/test_slurm.py` checks both fine-tune job scripts put the pinned uv on PATH.

**Lesson:** a job that installs a tool for a framework should also make it findable the way the
framework calls it. Also: an `afterok` chain stalls silently when an early job fails; check `squeue`
for `DependencyNeverSatisfied`.

---

## 8. Open-loop reference model used the wrong top speed

**Seen:** First open-loop report for the learned MLP: the learned MLP (6.4 cm error at 2 s) looked *better*
than the ground-truth bicycle model (7.7 cm). A learned approximation shouldn't beat the true
physics that generated the data.

**Cause:** `collect_data.py` randomizes each episode's top speed (0.8-1.3 m/s) so the model sees
a range of speeds, but the reference was a single `BicycleDynamics()` with the default 1.0 m/s
for every episode. The reference was simulating the wrong car on most episodes.

**Fix:** `open_loop_errors()` accepts a function episode -> model; `train_dynamics.py` and
`data_scaling.py` build the reference from each episode's own `meta.json` car parameters
(noise removed, since noise can't be predicted).

**Verified:** Reference error dropped to 0.9 / 1.4 / 2.5 cm at 0.5 / 1 / 2 s, below the MLP's
1.4 / 2.9 / 6.4 cm, as it should be.

**Lesson:** When a baseline "loses" to an approximation of itself, check that the baseline is
configured like the data. Same trap later for Cosmos vs. the raycaster camera settings.

---

## 7. Car parks on the wrong side of a thin wall from the goal

**Seen:** In `run_mpc.py --click` (dead_end), a goal clicked just inside the U-trap, under
its top arm. The car drove to the spot directly *above* the arm and stopped there, on the
other side of the wall from the goal (user screenshot).

**Cause:** `GoalField` (the geodesic cost-to-go in `planner/costmap.py`) is built by seeding
cells near the goal and then flooding outward through drivable space. The seed step gave
*every* free cell within 0.5 m of the goal its straight-line distance, without checking
whether a wall was in between. The cell above the 10 cm wall was 0.57 m from the goal in a
straight line (inside the seed radius), so it was seeded with ~0.6 m, while the real drive
around the trap is ~3 m. The planner saw that spot as "basically at the goal" and parked.

**Fix:** Seed cells must have line of sight to the goal: sample the segment from the cell
to the goal and require it to be clear of every solid (the target object itself excluded
for object goals). Also, the outward extension into near-wall cells (too close for the
car's center) no longer passes through solids, so it can't carry values across a wall.

**Verified:** The spot above the wall now reads 3.0 m (was 0.59). The screenshot scenario
reaches the goal in 6.6 s. 90 clicked goals within 30 cm of walls/objects across all 6 rooms:
90/90 reached, no collisions. 50-run eval unchanged (100% / 100%).

**Regression test:** `tests/test_planner.py::test_goal_field_does_not_leak_through_walls`

**Lesson:** Any "near the goal, use straight-line distance" shortcut needs a visibility
check. Thin walls are exactly where straight-line and drivable distance disagree most.

---

## 6. Car parks forever short of a goal clicked inside or against a wall

**Seen:** In `run_mpc.py --click`, clicking near a wall (or inside a solid, e.g. the corner
room's inner block) made the car drive close and then sit still. Simulated: 62/72 random
clicks reached.

**Cause:** Those goals can't be satisfied. The car is 20 cm wide, so its body center can't
get within the 0.3 m tolerance of a point a few cm from a wall, and a point inside a solid
is unreachable outright. Every candidate that got closer was a predicted collision (huge
cost) or paid the proximity cost, so standing still had the lowest total cost. The planner
was doing the right thing given an impossible goal.

**Fix:** `snap_goal()` in `planner/costmap.py`. A point goal is moved to the nearest grid
cell where the car (a) fits at any heading (body center at least disc radius + 0.13 m from
every solid) and (b) is connected to the car through drivable space. Goals already in such
a spot are left exactly as given. `run_mpc.py` applies it to clicks and `--goal`, draws the
original click as a gray X with a line to the moved goal, and logs how far it moved.

**Verified:** 72/72 random clicks reached (was 62/72).

**Regression test:** `tests/test_planner.py::test_snap_goal_makes_unreachable_clicks_reachable`
(inside a solid, 6 cm from a wall, touching a box) and `test_snap_goal_leaves_open_goals_alone`.

**Lesson:** Validate goals against what the car can physically do before handing them to
the planner. Language goals (future work) will need the same treatment for object/relation goals.

---

## 5. Car freezes when it starts inside the collision safety margin

**Seen:** One of the 50 eval tasks (task 29, corridor) failed for *both* planners at the
same moment: the car never moved, then noise drifted it into the blue bin.

**Cause:** The scorer checks collisions with a conservative 3-disc cover of the car (discs
contain the body rectangle, so they stick out ~2 cm at the corners). The sampled start pose
had the car crosswise in the corridor, 1.4 cm inside that disc margin of the bin but not
actually touching it. Every candidate was therefore "colliding" from step 0, all plans had
the same huge collision cost, and the planner had no signal for which way was out.

**Fix (two parts):**
1. Scorer: if the car already starts inside the margin, a future only counts as a collision
   if it goes *deeper* than the starting clearance (`Scorer.score(..., start_state=...)`).
   Noise can push the car into the margin mid-run too, so this matters beyond this one task.
2. `sample_start_goal()`: starts must clear the disc cover by 3 cm, so eval tasks don't
   begin in a pose the planner considers invalid.

**Verified:** Eval went from 98% / 98% to 100% / 100%. The original bad start (before the
sampler change) now succeeds with the scorer fix alone.

**Regression test:** `tests/test_planner.py::test_escapes_when_starting_inside_margin`

**Lesson:** Conservative collision checks need an "already violating" mode, or the
optimizer loses its gradient exactly when it's in trouble. The safety filter got the same
rule (only intervene if the action makes clearance worse).

---

## 4. Planner ignores the one-step actuation delay, clips obstacles

**Seen:** Random-shooting MPC hit the blue bin in `corridor` at ~0.9 m/s even though its
chosen plans were predicted collision-free a step earlier. The emergency stop fired three
times but too late.

**Cause:** The env applies each command one step late (`CarParams.delay_steps = 1`, like a
real RC car's latency). The planner imagined its first action taking effect immediately, so
every imagined future was one step off from what actually happened. Plans that skimmed
obstacles were really slightly closer than predicted.

**Fix:** Delay compensation in the planner, not in the dynamics model (so it works for any
model, including Cosmos and the real car). `MPCPlanner` keeps the commands already sent but
not yet applied (`pending`) and prepends them to every candidate before imagining
(`MPCPlanner.imagine`). The safety filter's emergency check does the same.

**Verified:** Both planners went from failing corridor to 18/18 (6 rooms x 3 seeds). With
noise off, the imagined future of a candidate matches the env's actual trajectory exactly.

**Regression test:** `tests/test_planner.py::test_delay_compensation_predicts_true_future`

**Lesson:** When imagined futures and reality disagree, check timing alignment before
blaming the model. This will matter again with learned models and Cosmos (frame timing).

---

## 3. `run_manual.py` crashes: Rerun viewer not found

**Seen:** `RuntimeError: Failed to find Rerun Viewer executable in PATH` when running
`.venv/bin/python scripts/run_manual.py` without activating the venv.

**Cause:** `rerun-sdk` installs the viewer binary at `.venv/bin/rerun`, which is only on
PATH when the venv is activated. `rr.init(..., spawn=True)` looks it up on PATH.

**Fix:** `RerunViz` spawns the viewer with an explicit `executable_path` pointing next to
the running interpreter (`Path(sys.executable).parent / "rerun"`) when it exists.

**Verified:** Launched from an unactivated shell; viewer and driver both start.

---

## 2. Overflow warning from shading columns where the ray hits nothing

**Seen:** `RuntimeWarning: overflow encountered in multiply` from `camera.py` during rendering.

**Cause:** For pixel columns where a ray hit no circle, the hit distance was `inf`, so the
hit point and surface normal became inf/NaN; `nan_to_num` turned that into ~1e308 shading
values, which overflowed when multiplied by colors. Those columns were masked out, so the
image was fine, but the arithmetic wasn't.

**Fix:** Compute circle hit points only where the hit is finite, and replace invalid
distances with a dummy value before computing depth/fog.

**Verified:** Renders with warnings promoted to errors (`python -W error`).

---

## 1. `hallway_rooms` doorway overlaps a dividing wall

**Seen:** While writing the layout: the second doorway (x 5.2–6.1) straddled the room
divider at x = 6.0, leaving a 0.75 m door into one room and a 5 cm sliver into the next.

**Cause:** Hand-placed wall coordinates in `configs/rooms/hallway_rooms.yaml`.

**Fix:** Re-placed the hallway wall segments so each door (~0.85–0.95 m) opens into exactly
one room; door spans are commented in the YAML.

**Regression test:** `tests/test_rooms_drivable.py` drives every room start-to-goal with an
A* + pure-pursuit tracker and zero collisions, so a broken layout fails CI.

---

## Template

```markdown
## N. <one-line symptom>

**Seen:** what happened, where, how it was noticed.
**Cause:** the actual root cause (not the symptom).
**Fix:** what changed and where (files / functions).
**Verified:** numbers before -> after, scenarios run.
**Regression test:** `tests/...::test_name` (every fix should have one).
**Lesson:** (optional) what to watch for elsewhere.
```
