# 3D renders of the RC car (isometric demo videos)

Rendering is a separate layer: Blender only *replays* logged episodes and room files. It does no physics or
planning, and nothing here changes the planner, scorer, safety filter or dynamics models. Blender runs headless
(`blender -b`), never the UI. Build plan: R1 headless Blender, R2 procedural RC car, R3 episode replay with planner
overlay (MPPI, plus PPO for comparison), R4 HSSD rooms, R5 3D-FRONT, R6 Infinigen, R7 first-person camera.

## R1: headless Blender on the cluster (done 2026-12-01)

```bash
bash scripts/render/install_blender.sh          # once, login node: Blender 4.5.17 LTS -> /usr/xtmp/$USER/blender (checksum-verified)
sbatch scripts/slurm/render.sbatch              # smoke test: isometric cube -> outputs/render/smoke.png (Cycles, GPU)
SCRIPT=scripts/render/smoke_test.py ARGS="--engine eevee --out outputs/render/smoke_eevee.png" sbatch scripts/slurm/render.sbatch
```

- Version: Blender **4.5.17 LTS** (4.5 is the current LTS line; 5.x releases are not LTS). Portable tarball, no root.
- Isometric camera: orthographic, rotation (54.736°, 0°, 45°); a cube renders as a regular hexagon.
- Measured on an RTX PRO 6000 (Blackwell) node, 960x720, first render of the job (includes kernel/shader compile):

  | engine | device | time |
  |---|---|---|
  | Cycles, 32 samples, denoised | OptiX (GPU) | 4.4 s |
  | Eevee Next | GPU via EGL, headless | 13.9 s |

- The job keeps Blender's temp/cache files in node-local `/tmp/$USER-blender-<job>` (small; `/tmp` is a RAM disk,
  BUGS #12) and deletes them at exit.

## R2: procedural RC car (done 2026-12-01)

```bash
SCRIPT=scripts/render/car_still.py ARGS="--out outputs/render/car_steer --quality pretty" sbatch scripts/slurm/render.sbatch
```

- `scripts/render/rc_car.py` builds the car from code (no modeling): chassis plate, bumpers, beveled orange shell,
  glass cab, rear wing, forward camera at the sim's mount (0.28 m ahead of the rear axle, 0.12 m up), lidar puck
  with a glowing ring, 4 wheels (tire + hex rim + a coloured bar so spin shows).
- Origin = rear-axle center on the floor, +x forward: a sim state (x, y, heading) is the root at (x, y, 0) rotated
  `heading` about z. Front wheels sit on steer pivots (rotation z = the logged *actual* steer angle, + = left);
  every wheel spins about y by distance / radius (`sandbox/render/geometry.py`, tested in
  `tests/test_render_geometry.py`, including that the 3D body box equals the sim's collision rectangle).
- Render-only sizes (not in the physics): wheel radius 0.05 m, wheel width 0.04 m, track 0.16 m, so the outer wheel
  faces sit exactly on the 0.20 m collision width.
- Still render: three cars at -0.5 / 0 / +0.5 rad, isometric + top views, Cycles OptiX 64 samples, 1280x720:
  9.4 s for both views.

## Realistic rooms for Cosmos (EXPERIMENTS #13, step 1 done 2026-12-05)

**What and why:** realistic indoor rooms for the car to drive in, so Cosmos is tested on images like the real video it
was trained on (our raycaster rooms are flat-colored boxes; zero-shot Cosmos turns them into an outdoor road), and so a
real detector can recognize real objects. Rooms come from **Infinigen** (Princeton, BSD-3-Clause, procedural: no
downloaded assets; licenses of the alternatives in `docs/DATASETS.md`). The car still moves with the bicycle model; a
floor-plan slice of the room's meshes is the **referee** (collisions, success) and is never shown to the car.

```bash
srun -p compsci -c 8 --mem 32G -t 1:00:00 bash scripts/render/install_infinigen.sh   # once: infinigen==1.26.0 -> /usr/xtmp/$USER/infinigen
sbatch scripts/slurm/infinigen_room.sbatch                                          # one living room (CPU) -> outputs/blender_rooms/room_livingroom_rand_0/
R=outputs/blender_rooms/room_livingroom_rand_0
SCRIPT=scripts/render/room_camera.py ARGS="--blend $R/infinigen/scene.blend --out $R/camera --poses 4" \
  sbatch --gres=gpu:a5000:1 scripts/slurm/render.sbatch                             # floor plan + car camera (Eevee, Cycles) + top view
python scripts/render/plot_floorplan.py $R/camera/floorplan.npz                     # floor plan PNG (laptop)
```

- Install: Python-module Infinigen (bundles `bpy 4.2.0`), Python 3.11 via uv, all under `/usr/xtmp/$USER/infinigen`.
  The rooms are opened and rendered by our Blender 4.5.17 (reads the 4.2 `.blend`).
- Room (`room_livingroom_rand`, seed 0, 4 CPUs): **21 s** to generate (TV + cabinet, rug + coffee table, wall shelves,
  bookcase, tall cabinet, plant, window, door); Infinigen's own 960x540 Cycles overview on CPU took 6.7 min more; job
  total 7 min 21 s, **peak 3.2 GB**. (Infinigen's camera needs an integer sensor width, so 832x480 fails there; the
  car camera is set up by our script.)
- Floor plan (`sandbox/render/room_slice.py`, tests in `tests/test_room_slice.py`): 981k triangles from 72 objects
  -> floor at z = 0, room 20.9 m2 (4.2 x 6.4 m), 4.2 m2 of it blocked in the car's 0.02-0.15 m slab, 7.5 m2 with
  >= 0.3 m clearance; 22 s in Blender's Python. Checked by eye against the straight-down render: TV cabinet, wall
  cabinet, coffee-table legs (the top is above the car), bench, plant pot and the diagonal corner wall all line up.
- Car camera (832x480, 90 deg, 0.12 m up, 0.28 m ahead of the axle), 4 poses, RTX A5000:

  | engine | per frame | look |
  |---|---|---|
  | Cycles (OptiX), 64 samples, denoised | 27.7 s (first 29.4 s) | photographic: soft shadows, real colors |
  | Eevee Next, 16 samples | 61-84 s (first 315 s) | flatter, washed-out colors |

  Both are far too slow for driving (a 40 s drive at 20 Hz is 800 frames; Cosmos needs a frame every 0.1 s of
  imagined time). Most of it is likely per-render scene sync of ~1M triangles, not sampling; step 2 starts there
  (Cycles persistent data, fewer samples + denoising, render only at the 10 Hz Cosmos rate).

### Step 2: prerender everything (done 2026-12-05)

No live Blender during driving: frames are rendered ahead of time, in batch, at the poses the car will be in.

**2a. Batch renderer.** `scripts/render/room_batch_render.py`: one Blender process loads the room once and renders a
chunk of a pose file (`poses.npz`: rear-axle x, y, heading in the scene + floor height); frame i ->
`f_<i:06d>.png`, done frames skipped, so a chunk can be re-run anywhere. `scripts/slurm/room_render.sbatch` runs it as
a Slurm array (task k = chunk k). The speed-up over step 1 is **Cycles persistent data**: the room's BVH (~1M
triangles) is built once per job (the first frame costs ~40 s) and reused while only the camera moves.

| setting (832x480, RTX A5000 unless noted) | steady s/frame | PSNR vs 64 samples (3 poses) |
|---|---|---|
| Cycles 16 samples + OptiX denoiser | **0.87** (60-frame median; full pilot 0.75-0.86) | 38.0 / 39.3 / 40.5 dB |
| Cycles 32 samples + OptiX denoiser | 1.62 | 39.4 / 40.9 / 42.0 dB |
| Cycles 64 samples + OptiX denoiser | 2.7 (was 27.7 s/frame in step 1, without persistent data) | reference |
| Cycles 16 samples, CPU node (16 cores) + OpenImageDenoise | 18.7 | (not competitive) |

16 samples is visually the same as 64 (side by side with 2x crops:
`outputs/blender_rooms/room_livingroom_rand_0/compare/compare_16_32_64.png`); its 38-40 dB error is far below Cosmos's
own prediction error (17-25 dB), so **16 samples is the default**.

**2b. Dataset v3 pilot (100 clips in the living room).** The v2 driving (same 8 sources and mix,
`sandbox/data/clips_v2.py`) in the realistic room, frames from 2a, then the unchanged fine-tuning prep:

```bash
R=outputs/blender_rooms/room_livingroom_rand_0; D=$R/v3_pilot
python scripts/make_room_clips.py plan --floorplan $R/camera/floorplan.npz --n 100 --out $D     # trajectories + poses (laptop: 9 s)
BLEND=$R/infinigen/scene.blend POSES=$D/poses.npz FRAMES=$D/frames sbatch --array=0-3 scripts/slurm/room_render.sbatch
python scripts/make_room_clips.py pack --out $D                                                 # frames + states -> Clip files
python scripts/cosmos_ft_prepare.py --clips $D/clips --out $D/ft_data                           # unchanged
python scripts/render/room_contact_sheet.py $D/clips/clip_00005.npz --floorplan $R/camera/floorplan.npz
```

- The room comes from `sandbox/render/floorplan_room.py`: `floorplan.npz` -> a regular `Room` (blocked cells merged
  into rectangles: 65 wall + 28 furniture boxes, 7 furniture pieces; `sdf` from a distance transform). Env collisions,
  MPC's geodesic field, start/goal sampling and every v2 source run on it unchanged. Tests: `tests/test_floorplan_room.py`.
- Pilot: 100 clips = 6,100 frames. Plan 9 s (laptop, 8 workers); render 4 A5000 chunks x ~22 min = **1.45 GPU-hours**
  (0.86 s/frame including the per-job warm-up); pack 6.4 min + prep 5.4 min (4 CPUs).
- Sources behave as in v2: crash and recovery 100% contact, random 70%, noisy expert 10%, expert / near-miss /
  look-around / approach 0%; 33% of clips with contact overall.
- Format matches v1/v2 `ft_data` exactly: video (61, 480, 832, 3) uint8, action (60, 9) float32.
- **Size: 41 MB per clip** in `ft_data` (and again in `clips/`), vs ~0.5 MB for raycaster clips: real textures barely
  compress. Frames: 0.55 MB per PNG (3.3 GB for the pilot).
- Checked by eye (contact sheets in `outputs/blender_rooms/room_livingroom_rand_0/v3_pilot/clips/*.sheet.png`): a crash
  into the north-west corner ends frozen on the two walls' wallpapers; a crash into the low bookcase ends looking
  under its bottom shelf; a near-miss slides past the rug's floor cushions; a recovery touches the plant pot, backs off
  and turns to the coffee table. Frames match the poses.

**2c. Driving-test grid (estimate only, not rendered).** For closed-loop tests the car needs a frame at any pose it
reaches: prerender a pose grid over the drivable space and answer `render(state)` with the nearest grid pose
(`sandbox/render/batch.py: pose_grid, nearest_pose`). Plugging in: a `PrerenderedCamera` with the raycaster `Camera`'s
`render(state) -> image` interface (lookup + PNG/npz load), assigned to `RCCarEnv.camera`, so `scripts/camera_only.py`
runs unchanged; the env's referee is the `FloorplanRoom`. Living room (20.9 m2), collision-free poses only, 0.87 s/frame,
0.55 MB/frame:

| grid | positions | headings | frames | A5000-hours | disk | worst snap error |
|---|---|---|---|---|---|---|
| 20 cm x 15 deg | 303 | 24 | 6,145 | 1.5 | 3.4 GB | 14 cm, 7.5 deg |
| 10 cm x 15 deg | 1,217 | 24 | 24,526 | 5.9 | 13.5 GB | 7 cm, 7.5 deg |
| 10 cm x 10 deg | 1,218 | 36 | 36,725 | 8.9 | 20 GB | 7 cm, 5 deg |
| 5 cm x 10 deg | 5,068 | 36 | 150,571 | 36.4 | 83 GB | 3.5 cm, 5 deg |

**More rooms.** An Infinigen room is ~21 s of CPU to generate (skip its own 6.7 min overview render at scale), the
floor-plan slice 22 s, the render warm-up ~40 s per job: rooms are almost free; frames are the cost
(0.87 s x 61 = 53 s of A5000 per 6 s clip). 100 clips per room = 1.5 A5000-hours.

### Dataset v3, stage 1: 10 training rooms + 2 held-out rooms (done 2026-12-06)

```bash
# 18 candidate rooms on CPU nodes (Infinigen + floor plan; no overview render): 20 s - 5.5 min each, peak 0.5-2 GB
ROOMS="room_livingroom_rand:1 ... room_bathroom_rand:3" OUT_ROOT=outputs/blender_rooms/v3 sbatch --array=0-17 scripts/slurm/infinigen_room.sbatch
python scripts/render/v3_manifest.py --root outputs/blender_rooms/v3 --train 10 --heldout 2     # pick rooms -> manifest.json
bash scripts/render/v3_plan_all.sh outputs/blender_rooms/v3 <python>                           # 100 v2-mix clips per room
LIST=outputs/blender_rooms/v3/render_list.txt CHUNKS=4 sbatch --array=0-39%4 scripts/slurm/room_render_multi.sbatch
FT=/usr/xtmp/$USER/outputs_cosmos/ft_data_v3 sbatch --array=0-9 scripts/slurm/v3_finish.sbatch   # pack + sheets + prep
bash scripts/render/v3_finish.sh outputs/blender_rooms/v3 $FT <python> verify                    # then ... cleanup
```

- Selection (`manifest.json`): a room is usable if it has >= 3 m2 of floor >= 0.3 m from anything in the car's band
  **and every v2 source can produce an episode in it**. That second rule removed all 3 bathrooms (2.2 / 2.8 m2 free;
  bathroom 2 had 3.3 m2 but no near-miss line) and 2 of 3 kitchens (counters along the walls: nothing free-standing
  to pass). Held out (largest of their type, for driving tests): `livingroom_rand_3` (9.4 m2 free), `bedroom_rand_2`
  (9.3 m2). Training: 3 living, 3 bedrooms, 3 dining rooms, 1 kitchen. Clip seeds 80000 + 1000 k + (0..99).

| training room | type | free floor | clips | contact | render (A5000-h) | steady s/frame |
|---|---|---|---|---|---|---|
| kitchen_rand_2 | kitchen (open plan, 57 m2, 17M triangles) | 16.8 m2 | 100 | 0.36 | 5.16 | 2.3-2.6 (11 min warm-up per job) |
| diningroom_rand_2 | dining | 12.4 m2 | 100 | 0.28 | 3.54 | 2.0 |
| bedroom_rand_3 | bedroom | 8.0 m2 | 100 | 0.36 | 3.26 | 1.8-1.9 |
| livingroom_rand_2 | living | 5.4 m2 | 100 | 0.37 | 3.10 | 1.6-1.7 |
| diningroom_rand_3 | dining | 5.3 m2 | 100 | 0.40 | 3.05 | 1.7 |
| diningroom_rand_4 | dining (14M triangles) | 4.9 m2 | 100 | 0.31 | 4.36 | 2.5-2.6 |
| livingroom_rand_1 | living | 4.7 m2 | 100 | 0.37 | 2.70 | 1.5-1.6 |
| bedroom_rand_1 | bedroom | 4.5 m2 | 100 | 0.38 | 2.29 | 1.3-1.4 |
| livingroom_rand_4 | living | 3.8 m2 | 100 | 0.40 | 3.79 | 2.2-2.3 |
| bedroom_rand_4 | bedroom | 3.7 m2 | 100 | 0.38 | 3.85 | 2.3 |

- Rendering: 61,000 frames, **35.1 A5000-hours** (2.07 s/frame including warm-up), ~9 h wall clock at <= 4 A5000s.
  That's 2.3x the step-2 estimate: these rooms render at 1.3-2.6 s/frame (the pilot room 0.87), and the two heaviest
  scenes need up to 11 min of BVH/shader build per job. Budget ~2 s/frame for new Infinigen rooms.
- Pack + prep: 13-18 min per room on 2 CPUs (10 rooms in parallel). `ft_data_v3`: **1,000 clips, 27 GB** (27 MB per
  clip), seeds 80000-89099, format identical to v1/v2 (spot-checked). Path:
  `/usr/xtmp/asm159/outputs_cosmos/ft_data_v3` (= `~/AVSandbox/outputs/cosmos/ft_data_v3`). Frames and Clip files
  (52 GB) deleted after the check; 40 contact sheets kept in `outputs/blender_rooms/v3/sheets/`.
- Contact sheets checked by eye in every room type: kitchen crash into the island's cabinet base; dining near-miss
  threading between chair legs; living-room crash into a side table's leg; bedroom recovery that noses under the bed
  frame (dark frames: the camera is 12 cm up, under the overhang) and backs out.

