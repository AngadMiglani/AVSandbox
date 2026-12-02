"""Shared Blender helpers for the render scripts (runs inside Blender's Python; docs/RENDER.md)."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # so render scripts can import sandbox.* (numpy-only modules)
    sys.path.insert(0, str(REPO))

ISO_ROTATION_DEG = (54.736, 0.0, 45.0)  # orthographic isometric view


def script_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Parse the arguments after Blender's `--`."""
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return parser.parse_args(argv)


def empty_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def material(name: str, color, roughness: float = 0.5, metallic: float = 0.0, emission: float = 0.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission
    mat.diffuse_color = (*color, 1.0)  # viewport / Workbench colour
    return mat


def use_gpu_for_cycles(scene) -> str:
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
            scene.cycles.device = "GPU"
            return backend
    scene.cycles.device = "CPU"
    return "CPU"


def setup_render(scene, quality: str = "fast", size=(1280, 720)) -> str:
    """fast = Eevee, low samples; pretty = Cycles on the GPU, denoised. Returns a description."""
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.film_transparent = False
    if quality == "pretty":
        scene.render.engine = "CYCLES"
        dev = use_gpu_for_cycles(scene)
        scene.cycles.samples = 64
        scene.cycles.use_denoising = True
        return f"Cycles ({dev}), 64 samples, denoised"
    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    return "Eevee, 16 samples"


def studio_light(scene, strength: float = 1.0):
    """Soft world light + a key sun with soft shadows."""
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.75, 0.77, 0.8, 1.0)
    bg.inputs["Strength"].default_value = 0.35 * strength
    scene.world = world
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.5 * strength
    sun.data.angle = math.radians(8)  # soft shadow edge
    sun.rotation_euler = (math.radians(35), math.radians(10), math.radians(-30))
    scene.collection.objects.link(sun)


def ortho_camera(scene, target, ortho_scale: float, rotation_deg=ISO_ROTATION_DEG, distance: float = 20.0,
                 name: str = "iso"):
    cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = ortho_scale
    cam.data.clip_end = distance * 4
    cam.rotation_euler = tuple(math.radians(v) for v in rotation_deg)
    view = cam.rotation_euler.to_matrix() @ Vector((0, 0, -1))
    cam.location = Vector(target) - distance * view
    scene.collection.objects.link(cam)
    return cam


def text_label(scene, words: str, location, size: float = 0.05, color=(0.08, 0.08, 0.1), rotation_z: float = 0.0):
    curve = bpy.data.curves.new(f"label_{words}", "FONT")
    curve.body = words
    curve.size = size
    curve.align_x = "CENTER"
    obj = bpy.data.objects.new(f"label_{words}", curve)
    obj.location = location
    obj.rotation_euler = (0, 0, rotation_z)
    obj.data.materials.append(material(f"label_{color}", color, roughness=0.9))
    scene.collection.objects.link(obj)
    return obj
