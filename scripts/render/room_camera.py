"""EXPERIMENTS #13 step 1: the RC car's camera inside a realistic (Infinigen) room, plus the referee's floor plan.

    blender -b --factory-startup -P scripts/render/room_camera.py -- --blend <scene.blend> --out <dir> [--poses 4]

1. Opens the room and collects every rendered mesh triangle in world coordinates (instances included).
2. Floor height, the room's inside (floor cells) and the referee's floor plan: geometry in the car's height slab
   (0.02-0.15 m above the floor) on a 0.05 m grid (sandbox/render/room_slice.py). The car never sees this.
3. Picks collision-free car poses (>= 0.3 m clear) spread over the room, facing its middle.
4. Renders the car's forward camera at each pose: 832x480, 90 deg horizontal FOV, 0.12 m above the floor, level,
   0.28 m ahead of the rear axle (= CameraParams / COSMOS_CAMERA), with Eevee and with Cycles; times every frame.
5. Renders a straight-down orthographic view of the room (ceiling-level objects hidden) on the same extent as the
   floor plan, to check the two line up.
Writes <out>/floorplan.npz, <out>/{eevee,cycles}_pose<k>.png, <out>/top.png, <out>/timings.json.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_common import script_args, use_gpu_for_cycles  # noqa: E402
from sandbox.render.room_slice import (CAR_SLAB, Grid, car_camera_pose, drivable, estimate_floor_z,  # noqa: E402
                                       floor_mask, pick_poses, slab_occupancy)

W, H, HFOV_DEG = 832, 480, 90.0


def scene_triangles() -> tuple[np.ndarray, list[str]]:
    """(N, 3, 3) world-space triangles of every rendered mesh (instances included), and the object names."""
    dg = bpy.context.evaluated_depsgraph_get()
    out, names = [], set()
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type != "MESH" or getattr(ob.original, "hide_render", False):
            continue
        try:
            me = ob.to_mesh()
        except RuntimeError:
            continue
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        if n:
            co = np.empty(len(me.vertices) * 3, np.float64)
            me.vertices.foreach_get("co", co)
            idx = np.empty(n * 3, np.int64)
            me.loop_triangles.foreach_get("vertices", idx)
            M = np.array(inst.matrix_world)
            w = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            out.append(w[idx.reshape(-1, 3)])
            names.add(ob.original.name)
        ob.to_mesh_clear()
    return np.concatenate(out), sorted(names)


def set_engine(scene, engine: str, samples: int) -> str:
    if engine == "cycles":
        scene.render.engine = "CYCLES"
        dev = use_gpu_for_cycles(scene)
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
        return f"Cycles ({dev}), {samples} samples, denoised"
    names = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in names else "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = samples
    return f"Eevee, {samples} samples"


def render_to(scene, path: Path) -> float:
    scene.render.filepath = str(path)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--poses", type=int, default=4)
    ap.add_argument("--engines", nargs="+", default=["eevee", "cycles"])
    ap.add_argument("--eevee-samples", type=int, default=16)
    ap.add_argument("--cycles-samples", type=int, default=64)
    ap.add_argument("--clearance", type=float, default=0.3)
    ap.add_argument("--floorplan-only", action="store_true",
                    help="slice the floor plan and pick poses, render nothing (CPU nodes; dataset v3 room setup)")
    a = script_args(ap)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = {}

    t0 = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=a.blend)
    scene = bpy.context.scene
    info["open_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    tris, names = scene_triangles()
    floor_z = estimate_floor_z(tris)
    fsel = np.abs(tris[..., 2] - floor_z).max(1) <= 0.02
    g = Grid.around(tris[fsel][..., :2].reshape(-1, 2).min(0), tris[fsel][..., :2].reshape(-1, 2).max(0), 0.05)
    inside = floor_mask(tris, g, floor_z)
    occ = slab_occupancy(tris, g, floor_z + CAR_SLAB[0], floor_z + CAR_SLAB[1])
    free = drivable(occ, inside, g, a.clearance)
    poses = pick_poses(free, g, a.poses)
    info.update(slice_s=time.perf_counter() - t0, n_triangles=int(len(tris)), n_objects=len(names), floor_z=floor_z,
                grid=dict(x0=g.x0, y0=g.y0, nx=g.nx, ny=g.ny, res=g.res), inside_m2=float(inside.sum() * g.res ** 2),
                occupied_in_slab_m2=float((occ & inside).sum() * g.res ** 2), free_m2=float(free.sum() * g.res ** 2),
                poses=poses.tolist(), objects=names[:200])
    np.savez_compressed(out / "floorplan.npz", occupied=occ, inside=inside, free=free, poses=poses,
                        grid=np.array([g.x0, g.y0, g.nx, g.ny, g.res]), floor_z=floor_z, slab=np.array(CAR_SLAB))
    print(f"ROOM: {len(tris)} triangles, {len(names)} objects, floor z {floor_z:.3f}, inside "
          f"{info['inside_m2']:.1f} m2, free {info['free_m2']:.1f} m2, {len(poses)} poses", flush=True)

    if a.floorplan_only:
        (out / "timings.json").write_text(json.dumps(info, indent=1))
        print(f"FLOORPLAN OK: {out}", flush=True)
        return

    # the car's camera
    cam = bpy.data.objects.new("rc_car_camera", bpy.data.cameras.new("rc_car_camera"))
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.lens_unit = "FOV"
    cam.data.angle = math.radians(HFOV_DEG)
    cam.data.clip_start = 0.01
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = W, H, 100
    scene.render.image_settings.file_format = "PNG"

    timings = {}
    for engine in a.engines:
        samples = a.eevee_samples if engine == "eevee" else a.cycles_samples
        desc = set_engine(scene, engine, samples)
        ts = []
        for k, (x, y, h) in enumerate(poses):
            loc, eul = car_camera_pose(x, y, h, floor_z)
            cam.location, cam.rotation_euler = tuple(loc), tuple(eul)
            ts.append(render_to(scene, out / f"{engine}_pose{k}.png"))
            print(f"  {engine} pose {k}: {ts[-1]:.2f} s", flush=True)
        timings[engine] = dict(engine=desc, seconds=ts, first_s=ts[0] if ts else None,
                               rest_mean_s=float(np.mean(ts[1:])) if len(ts) > 1 else None)

    # straight-down view on the floor plan's extent, ceiling-level things hidden
    top = bpy.data.objects.new("top", bpy.data.cameras.new("top"))
    top.data.type = "ORTHO"
    ext = np.array([g.nx, g.ny]) * g.res
    top.data.ortho_scale = float(ext.max())
    top.location = (g.x0 + ext[0] / 2, g.y0 + ext[1] / 2, floor_z + 20.0)
    top.rotation_euler = (0.0, 0.0, 0.0)
    top.data.clip_end = 100.0
    scene.collection.objects.link(top)
    scene.camera = top
    for ob in scene.objects:
        if ob.type == "MESH":
            zs = [(ob.matrix_world @ v.co).z for v in ob.data.vertices[:2000]] if len(ob.data.vertices) else [0]
            if min(zs) > floor_z + 1.8:  # ceiling, ceiling lights
                ob.hide_render = True
    side = int(round(800 * ext.max() / ext.max()))
    scene.render.resolution_x = int(round(800 * ext[0] / ext.max()))
    scene.render.resolution_y = int(round(800 * ext[1] / ext.max()))
    set_engine(scene, "eevee" if "eevee" in a.engines else "cycles", 16)
    world = scene.world
    if world is not None and world.use_nodes and "Background" in world.node_tree.nodes:  # light the open-top room
        world.node_tree.nodes["Background"].inputs["Strength"].default_value = max(
            world.node_tree.nodes["Background"].inputs["Strength"].default_value, 1.0)
    timings["top_s"] = render_to(scene, out / "top.png")
    info["timings"] = timings
    (out / "timings.json").write_text(json.dumps(info, indent=1))
    print(f"ROOM CAMERA OK: {out}  (side {side})", flush=True)


main()
