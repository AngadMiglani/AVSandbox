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
