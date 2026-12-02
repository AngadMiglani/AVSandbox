"""R2 check: three procedural RC cars with the front wheels at -max, 0 and +max steer (docs/RENDER.md).

    blender -b --factory-startup -P scripts/render/car_still.py -- --out outputs/render/car_steer --quality pretty
Writes <out>_iso.png (isometric) and <out>_top.png (straight down, so the steer angles can be checked by eye).
"""

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy  # noqa: E402

from blender_common import empty_scene, material, ortho_camera, script_args, setup_render, studio_light, text_label  # noqa: E402
from rc_car import build_rc_car, set_car_pose  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/render/car_steer")
    ap.add_argument("--quality", choices=["fast", "pretty"], default="pretty")
    a = script_args(ap)
    scene = empty_scene()
    how = setup_render(scene, a.quality, size=(1280, 720))
    studio_light(scene)

    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.1, 0, 0))
    bpy.context.active_object.data.materials.append(material("floor", (0.62, 0.63, 0.66), roughness=0.8))

    cars = []
    for i, frac in enumerate((-1.0, 0.0, 1.0)):
        car = build_rc_car(name=f"car_{i}")
        steer = frac * car["dims"].max_steer
        y = (1 - i) * 0.32  # top to bottom in the top view: -max (right turn), 0, +max (left turn)
        set_car_pose(car, 0.0, y, 0.0, steer=steer, spin=0.6 * i)
        text_label(scene, f"steer {steer:+.1f} rad", (-0.27, y - 0.012, 0.001), size=0.035)
        cars.append(car)
    text_label(scene, "front (+x) ->", (0.55, 0.0, 0.001), size=0.03)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    # ortho_scale spans the frame's long side (1280 px); the top view must fit 3 cars (~0.85 m) in the 720 px side
    for view, rot, scale, target in [("iso", (54.736, 0.0, 45.0), 1.35, (0.12, 0.0, 0.05)),
                                     ("top", (0.0, 0.0, 0.0), 1.75, (0.15, 0.0, 0.0))]:
        scene.camera = ortho_camera(scene, target, scale, rotation_deg=rot, name=view)
        scene.render.filepath = str(out) + f"_{view}.png"
        bpy.ops.render.render(write_still=True)
    print(f"CAR STILL OK: {how}, 2 views in {time.perf_counter() - t0:.1f}s -> {out}_iso.png, {out}_top.png",
          flush=True)


main()
