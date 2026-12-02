"""Procedural 1/10-scale self-driving RC car for Blender (R2, docs/RENDER.md). No manual modeling.

Object tree (origin at the rear-axle center on the floor, +x forward, matching the sim state):
  rc_car (empty)                 <- location (x, y, 0), rotation z = heading
    chassis, body, cab, bumpers, spoiler, camera, lidar   (static parts)
    steer_front_left / _right (empties at the front wheel centers)   <- rotation z = steer angle (+ = left)
      wheel_front_left / _right (empties)                            <- rotation y = spin
    wheel_rear_left / _right (empties)                               <- rotation y = spin
  each wheel empty holds a tire, a rim and a coloured bar on the rim so the spin is visible.
Dimensions come from sandbox.render.geometry.RenderDims (= the sim's CarParams + render-only wheel sizes).
"""

from __future__ import annotations

import math

import bpy

from blender_common import material
from sandbox.render.geometry import RenderDims, wheel_centers

PAINT = (0.95, 0.42, 0.08)  # orange shell


def _smooth():
    """Smooth curved faces, keep hard edges crisp (Blender 4.1+: shade by angle)."""
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))
    except AttributeError:
        bpy.ops.object.shade_smooth()


def _box(name, parent, x0, x1, y0, y1, z0, z1, mat, bevel: float = 0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (x1 - x0, y1 - y0, z1 - z0)
    bpy.ops.object.transform_apply(scale=True)
    obj.location = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    if bevel:
        mod = obj.modifiers.new("bevel", "BEVEL")
        mod.width, mod.segments = bevel, 4
        _smooth()
    obj.data.materials.append(mat)
    obj.parent = parent
    return obj


def _cylinder(name, parent, radius, depth, location, mat, axis: str = "y", vertices: int = 48):
    rot = {"y": (math.pi / 2, 0, 0), "x": (0, math.pi / 2, 0), "z": (0, 0, 0)}[axis]
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.transform_apply(rotation=True)
    obj.location = location
    _smooth()
    obj.data.materials.append(mat)
    obj.parent = parent
    return obj


def _empty(name, parent, location=(0, 0, 0)):
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_size = 0.03
    obj.location = location
    obj.parent = parent
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _wheel(name, parent, d: RenderDims, side: float, mats):
    """Wheel empty at its parent's origin; tire + rim + spin bar as children. side = +1 left, -1 right."""
    w = _empty(name, parent)
    r, width = d.wheel_radius, d.wheel_width
    _cylinder(f"{name}_tire", w, r, width, (0, 0, 0), mats["tire"])
    _cylinder(f"{name}_rim", w, 0.62 * r, width + 0.002, (0, 0, 0), mats["rim"], vertices=6)
    face = side * (width / 2 + 0.0015)  # outer face of the rim
    _box(f"{name}_bar", w, -0.55 * r, 0.55 * r, face - 0.001, face + 0.001, -0.08 * r, 0.08 * r, mats["paint"])
    return w


def build_rc_car(d: RenderDims | None = None, name: str = "rc_car", paint=PAINT) -> dict:
    """Build the car; returns {'root', 'steer': [left, right], 'wheels': [4 spin empties]}."""
    d = d or RenderDims.from_car()
    mats = dict(paint=material(f"{name}_paint", paint, roughness=0.35),
                chassis=material(f"{name}_chassis", (0.06, 0.06, 0.07), roughness=0.6),
                tire=material(f"{name}_tire", (0.02, 0.02, 0.02), roughness=0.95),
                rim=material(f"{name}_rim", (0.85, 0.85, 0.88), roughness=0.3, metallic=0.6),
                glass=material(f"{name}_glass", (0.03, 0.05, 0.08), roughness=0.08),
                sensor=material(f"{name}_sensor", (0.02, 0.02, 0.025), roughness=0.2),
                led=material(f"{name}_led", (0.1, 0.8, 1.0), emission=6.0))
    root = _empty(name, None)
    root.empty_display_size = 0.1
    hw = d.width / 2
    # chassis plate between the axles and the bumpers
    _box(f"{name}_chassis", root, d.rear_x + 0.012, d.front_x - 0.012, -0.075, 0.075, 0.022, 0.034, mats["chassis"])
    _box(f"{name}_bumper_front", root, d.front_x - 0.03, d.front_x, -0.07, 0.07, 0.02, 0.045, mats["chassis"], 0.008)
    _box(f"{name}_bumper_rear", root, d.rear_x, d.rear_x + 0.03, -0.07, 0.07, 0.02, 0.045, mats["chassis"], 0.008)
    # body shell over the wheels (slightly narrower than the collision box), cab, rear wing
    _box(f"{name}_body", root, d.rear_x + 0.025, d.front_x - 0.02, -hw + 0.008, hw - 0.008, 0.045, 0.105,
         mats["paint"], 0.022)
    _box(f"{name}_cab", root, 0.03, 0.19, -0.062, 0.062, 0.095, 0.14, mats["glass"], 0.02)
    _box(f"{name}_wing", root, d.rear_x + 0.01, d.rear_x + 0.06, -hw + 0.01, hw - 0.01, 0.145, 0.152, mats["chassis"],
         0.003)
    for s in (-1, 1):
        _box(f"{name}_wing_post_{s}", root, d.rear_x + 0.03, d.rear_x + 0.036, s * 0.05 - 0.003, s * 0.05 + 0.003,
             0.1, 0.146, mats["chassis"])
    # self-driving kit: forward camera at the sim's mount pose, lidar puck on the cab, status LED
    cx, cz = d.camera_forward, d.camera_height
    _box(f"{name}_camera_mast", root, cx - 0.012, cx - 0.004, -0.004, 0.004, 0.1, cz - 0.01, mats["sensor"])
    _box(f"{name}_camera", root, cx - 0.016, cx + 0.004, -0.02, 0.02, cz - 0.012, cz + 0.012, mats["sensor"], 0.003)
    _cylinder(f"{name}_camera_lens", root, 0.008, 0.008, (cx + 0.006, 0, cz), mats["glass"], axis="x", vertices=24)
    _cylinder(f"{name}_lidar", root, 0.024, 0.022, (0.11, 0, 0.152), mats["sensor"], axis="z")
    _cylinder(f"{name}_lidar_ring", root, 0.0245, 0.004, (0.11, 0, 0.152), mats["led"], axis="z")

    centers = wheel_centers(d)
    steer, wheels = [], []
    for corner in ("front_left", "front_right", "rear_left", "rear_right"):
        side = 1.0 if corner.endswith("left") else -1.0
        if corner.startswith("front"):
            pivot = _empty(f"{name}_steer_{corner}", root, centers[corner])
            steer.append(pivot)
            wheels.append(_wheel(f"{name}_wheel_{corner}", pivot, d, side, mats))
        else:
            holder = _empty(f"{name}_axle_{corner}", root, centers[corner])
            wheels.append(_wheel(f"{name}_wheel_{corner}", holder, d, side, mats))
    return dict(root=root, steer=steer, wheels=wheels, dims=d)


def set_car_pose(car: dict, x: float, y: float, heading: float, steer: float = 0.0, spin: float = 0.0,
                 frame: int | None = None):
    """Place the car at a sim state; optionally keyframe it at `frame`."""
    car["root"].location = (x, y, 0.0)
    car["root"].rotation_euler = (0.0, 0.0, heading)
    for p in car["steer"]:
        p.rotation_euler = (0.0, 0.0, steer)
    for w in car["wheels"]:
        w.rotation_euler = (0.0, spin, 0.0)
    if frame is not None:
        car["root"].keyframe_insert("location", frame=frame)
        car["root"].keyframe_insert("rotation_euler", frame=frame)
        for o in car["steer"] + car["wheels"]:
            o.keyframe_insert("rotation_euler", frame=frame)
