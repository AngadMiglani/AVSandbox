# NuRec: driving in real reconstructed scenes (EXPERIMENTS #7)

Goal: Cosmos drives the RC car closed-loop in a real road scene. Each step: render the camera at the
car's pose from a NuRec reconstruction, the policy picks an action, our vehicle model moves the car,
repeat. Facts below were gathered 2026-12-01 from primary sources (URLs inline); nothing here has been
run on our GPUs yet unless marked **verified**.

## Data: `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec` (Hugging Face, gated: accept license)

- One scene = ~20 s of real driving as one `.usdz` (reconstruction checkpoint, ground mesh, map,
  per-camera videos). Releases: 26.01 (~916 scenes, ~2.0 GB/scene), 26.04 (1,607 scenes, 6 cameras),
  26.10 (1,601 scenes, ~1.1 GB/scene, 7 cameras incl. 120° front-wide).
- **License** (NVIDIA AV Dataset License): "solely for your internal development of autonomous
  vehicles ... using NVIDIA technology", 12 months, no derivative works, no redistribution. Don't
  commit scenes or renders of them to the repo or publish them; check fit for university research.
- One scene only: `snapshot_download(repo_type="dataset", revision="26.01",
  allow_patterns="sample_set/26.01_release/<uuid>/*")` with a token. AlpaSim's tutorial scene:
  `026d6a39-bd8f-4175-bc61-fe50ed0403a3`.

## Renderer: NRE container (`nvcr.io/nvidia/nre/nre-ga:26.04.01`)

- `serve-grpc` serves `render_rgb(sensor_pose, camera_intrinsics)`: any pose, any intrinsics
  (pinhole/fisheye/ftheta), any resolution. Needs CUDA >= 12.8, driver R580+, >= 24 GB VRAM;
  Blackwell (GB202, our RTX PRO 6000) supported. https://docs.nvidia.com/nurec/api/grpc_api_guide.html
- Docker-only officially; pulls anonymously (14.3 GB). We run it with Apptainer
  (`scripts/slurm/nre_pull.sbatch`); untested until that job reports.
- **Verified 2026-12-01:** `apptainer pull` of the image works (23 min, built on xtmp: BUGS #12).
  Under Apptainer the image is read-only and NRE writes a ptx cache to
  `/app/run.runfiles/_main/libs/nrend/ptx_cache` (`[Errno 30] Read-only file system` otherwise): bind a
  writable folder there and add `--writable-tmpfs` (scripts/slurm/nurec_render_test.sbatch).
- Client protos: AlpaSim's `src/grpc/alpasim_grpc/v0/sensorsim.proto`.
- Fallback renderer: `nv-tlabs/3dgrut` (pip/uv, no root) has a NuRec USD importer, but 26.10 scenes
  lack the `volume.nurec` it reads; fidelity on AV scenes unverified.

## AlpaSim (`github.com/NVlabs/alpasim`): NVIDIA's closed-loop AV simulator on NuRec

gRPC microservices (runtime, driver, renderer=NRE, controller/physics, traffic, eval); Docker Compose or
Slurm+enroot (we have Apptainer, not enroot); a `topology=1gpu` config exists. Custom policies plug in
via `BaseTrajectoryModel`; custom vehicle dynamics means implementing `controller.proto`. Ships
Alpamayo-R1/1.5/2 policies (Alpamayo 2 Edge is built on Cosmos3-Edge, 6 cameras, 64 waypoints / 6.4 s).
We'll reuse its protos and maybe its eval, and run our own loop first (fewer moving parts).

## Camera height and novel views

- NuRec docs: lateral shifts of 1-4 m from the recorded path are typical; larger shifts degrade.
  Nothing documents a different camera *height*.
- Recorded rig ~1.5 m up. Our RC car's camera is 0.12 m up, i.e. **1.2 m at world scale x10**, so the
  RC car drives the full-size scene at x10 (same trick as EXPERIMENTS #5) and stays close to the
  recorded viewpoint.

## Cosmos as the driver (policy mode)

- Cosmos 3 action modes: forward_dynamics (what we use), policy (image (+ goal text) -> [60, 9]
  future pose deltas at 10 Hz + 61-frame rollout), inverse_dynamics.
- The framework's NIM cookbook has AV policy examples (`av_policy_left/right`) and says AV policy needs
  the general-purpose **Nano** (16B); "Edge has no general-purpose Generator". Nano in bf16 fits the
  96 GB card.
- Our AV actions are the same 9D pose rows as forward dynamics, so policy output -> path -> car commands
  reuses `sandbox/dynamics/cosmos_actions.py` (poses back to states, then track with the car model).

## Plan

1. Pull NRE (running), start `serve-grpc` on one scene on an RTX PRO 6000, render a frame at a logged
   pose and at 1-3 m lateral offsets; look at the images.
2. Python client in `sandbox/nurec/`: car state (x10) -> camera pose -> render.
3. Cosmos3-Nano policy mode on rendered frames -> pose deltas -> commands for the RC car model
   (bicycle now; a non-bicycle model later) -> step -> render (closed loop). Safety: distance to the
   scene's lane/road from `map.xodr` or the ground mesh.
4. Metrics: route progress, off-road / collision events, deviation from the logged path; GIFs.
5. Later: 3D Rerun view of the scene + car; non-bicycle vehicle model.
