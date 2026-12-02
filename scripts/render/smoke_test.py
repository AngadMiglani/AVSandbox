"""R1 smoke test: render a cube with an isometric orthographic camera to PNG, headless.

Run inside Blender (never the UI):
    blender -b --factory-startup -P scripts/render/smoke_test.py -- --out outputs/render/smoke.png --engine cycles
Engines: cycles (GPU via OptiX, else CUDA, else CPU) or eevee. Prints the device used and the render time.
"""

import argparse
import math
import sys
import time

import bpy
from mathutils import Vector

ISO_ROTATION_DEG = (54.736, 0.0, 45.0)  # isometric: camera tilted arctan(sqrt(2)) from vertical, 45° around z


def args_after_dashes():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/render/smoke.png")
    ap.add_argument("--engine", choices=["cycles", "eevee"], default="cycles")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--size", type=int, nargs=2, default=[960, 720])
    return ap.parse_args(argv)


def use_gpu_for_cycles() -> str:
    """Pick the best GPU backend Cycles can see; fall back to CPU. Returns what it chose."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            bpy.context.scene.cycles.device = "GPU"
            return f"{backend}: " + ", ".join(d.name for d in gpus)
    bpy.context.scene.cycles.device = "CPU"
    return "CPU"


def main():
    a = args_after_dashes()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
    mat = bpy.data.materials.new("cube")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.1, 0.35, 0.8, 1)
    bpy.context.object.data.materials.append(mat)
    bpy.ops.mesh.primitive_plane_add(size=6.0)

    cam_data = bpy.data.cameras.new("iso")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 4.0
    cam = bpy.data.objects.new("iso", cam_data)
    cam.rotation_euler = tuple(math.radians(v) for v in ISO_ROTATION_DEG)
    view_dir = cam.rotation_euler.to_matrix() @ Vector((0, 0, -1))  # a camera looks down its local -z
    cam.location = -10 * view_dir  # 10 m back from the origin along the view axis
    scene.collection.objects.link(cam)
    scene.camera = cam

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(40), 0, math.radians(30))
    scene.collection.objects.link(sun)
    scene.world = bpy.data.worlds.new("world")
    scene.world.color = (0.8, 0.8, 0.82)

    if a.engine == "cycles":
        scene.render.engine = "CYCLES"
        device = use_gpu_for_cycles()
        scene.cycles.samples = a.samples
        scene.cycles.use_denoising = True
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in {
            e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} else "BLENDER_EEVEE"
        device = "GPU (OpenGL/EGL)"
    scene.render.resolution_x, scene.render.resolution_y = a.size
    scene.render.filepath = a.out
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    print(f"SMOKE OK: Blender {bpy.app.version_string}, {scene.render.engine} on {device}, "
          f"{a.size[0]}x{a.size[1]} in {time.perf_counter() - t0:.2f}s -> {a.out}", flush=True)


main()
