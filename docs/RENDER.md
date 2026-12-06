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
