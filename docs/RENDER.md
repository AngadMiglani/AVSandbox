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
