"""Prerender the RC car's camera in a realistic room, in batch (EXPERIMENTS #13 step 2a).

    blender -b --factory-startup -P scripts/render/room_batch_render.py -- --blend <scene.blend> --poses <poses.npz> \
        --frames <dir> [--chunk k --chunks n] [--samples 16] [--device gpu|cpu] [--no-denoise] [--limit N]

One Blender process loads the room once and renders chunk k of n of the pose file (sandbox/render/batch.py):
frame i -> <frames>/f_<i:06d>.png, already-rendered frames skipped. Camera = step 1's car camera (832x480, 90 deg,
0.12 m up, 0.28 m ahead of the rear axle; sandbox/render/room_slice.car_camera_pose). Speed: Cycles with persistent
data (the scene's BVH is built once and reused while only the camera moves), adaptive sampling, a denoiser (OptiX on
NVIDIA GPUs, OpenImageDenoise on CPU). Writes <frames>/timings_<k>.json with every frame's seconds.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_common import script_args, use_gpu_for_cycles  # noqa: E402
from sandbox.render.batch import chunk_bounds, frame_name  # noqa: E402
from sandbox.render.room_slice import car_camera_pose  # noqa: E402

W, H, HFOV_DEG = 832, 480, 90.0


def setup(scene, samples: int, device: str, denoise: bool) -> str:
    scene.render.engine = "CYCLES"
    dev = use_gpu_for_cycles(scene) if device == "gpu" else "CPU"
    if device == "cpu":
        scene.cycles.device = "CPU"
        scene.render.threads_mode = "FIXED"
        scene.render.threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = denoise
    if denoise:
        scene.cycles.denoiser = "OPTIX" if dev == "OPTIX" else "OPENIMAGEDENOISE"
    scene.render.use_persistent_data = True  # keep the BVH between frames: only the camera moves
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = W, H, 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    return f"Cycles ({dev}), {samples} samples, " + (f"denoised ({scene.cycles.denoiser})" if denoise else "no denoise")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="render at most this many frames of the chunk (benchmarks)")
    a = script_args(ap)

    poses = np.load(a.poses)
    world, floor_z = poses["world"], float(poses["floor_z"])
    lo, hi = chunk_bounds(len(world), a.chunks, a.chunk)
    if a.limit:
        hi = min(hi, lo + a.limit)
    frames = Path(a.frames)
    frames.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=a.blend)
    scene = bpy.context.scene
    desc = setup(scene, a.samples, a.device, not a.no_denoise)
    cam = bpy.data.objects.new("rc_car_camera", bpy.data.cameras.new("rc_car_camera"))
    cam.data.sensor_fit, cam.data.lens_unit = "HORIZONTAL", "FOV"
    cam.data.angle = np.radians(HFOV_DEG)
    cam.data.clip_start = 0.01
    scene.collection.objects.link(cam)
    scene.camera = cam
    load_s = time.perf_counter() - t0
    print(f"BATCH: {desc}; chunk {a.chunk}/{a.chunks}: frames {lo}..{hi - 1}; loaded in {load_s:.1f} s", flush=True)

    times, done = [], 0
    for i in range(lo, hi):
        out = frames / frame_name(i)
        if out.exists():
            continue
        loc, eul = car_camera_pose(*world[i], floor_z)
        cam.location, cam.rotation_euler = tuple(loc), tuple(eul)
        scene.render.filepath = str(out)
        t = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        times.append(time.perf_counter() - t)
        done += 1
        if done <= 3 or done % 25 == 0:
            print(f"  frame {i}: {times[-1]:.2f} s", flush=True)
    steady = float(np.median(times[2:])) if len(times) > 3 else (float(np.median(times)) if times else None)
    info = dict(engine=desc, chunk=a.chunk, chunks=a.chunks, lo=lo, hi=hi, rendered=done, load_s=load_s,
                seconds=times, first_s=times[0] if times else None, steady_median_s=steady,
                node=os.uname().nodename, cpus=os.environ.get("SLURM_CPUS_PER_TASK"))
    (frames / f"timings_{a.chunk}.json").write_text(json.dumps(info, indent=1))
    print(f"BATCH OK: {done} frames, steady {steady} s/frame, total {time.perf_counter() - t0:.0f} s", flush=True)


main()
