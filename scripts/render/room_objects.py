"""List a realistic room's objects with their footprint in the car's height band (EXPERIMENTS #13 driving tests).

    blender -b --factory-startup -P scripts/render/room_objects.py -- --blend <scene.blend> --out <room>/camera/objects.json

For every rendered mesh object (instances included): its name, the xy bounding box of its geometry between 0.02 and
0.15 m above the floor (the part the car can bump into; null if it has none), its full 3D bounding box and its
triangle count. Used to pick a real object as the goal in a held-out room (the goal is that object's footprint box,
`sandbox/render/floorplan_room.add_goal_object`).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_common import script_args  # noqa: E402
from sandbox.render.room_slice import CAR_SLAB, clip_to_slab, estimate_floor_z  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    a = script_args(ap)
    bpy.ops.wm.open_mainfile(filepath=a.blend)
    dg = bpy.context.evaluated_depsgraph_get()
    per_obj = {}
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
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            idx = np.empty(n * 3, np.int64)
            me.loop_triangles.foreach_get("vertices", idx)
            M = np.array(inst.matrix_world)
            w = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            name = ob.original.name if not inst.is_instance else f"{ob.original.name}@{inst.parent.name}"
            per_obj.setdefault(name, []).append(w[idx.reshape(-1, 3)])
        ob.to_mesh_clear()
    all_tris = np.concatenate([t for ts in per_obj.values() for t in ts])
    floor_z = estimate_floor_z(all_tris)
    z0, z1 = floor_z + CAR_SLAB[0], floor_z + CAR_SLAB[1]
    rows = []
    for name, ts in per_obj.items():
        tris = np.concatenate(ts)
        lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
        sel = tris[(tris[..., 2].max(1) >= z0) & (tris[..., 2].min(1) <= z1)]
        pts = [clip_to_slab(t, z0, z1) for t in sel[:200000]]
        pts = np.concatenate([p for p in pts if len(p)]) if any(len(p) for p in pts) else None
        rows.append(dict(name=name, triangles=int(len(tris)), bbox_min=lo.round(3).tolist(), bbox_max=hi.round(3).tolist(),
                         slab_min_xy=None if pts is None else pts[:, :2].min(0).round(3).tolist(),
                         slab_max_xy=None if pts is None else pts[:, :2].max(0).round(3).tolist()))
    rows.sort(key=lambda r: r["name"])
    Path(a.out).write_text(json.dumps(dict(floor_z=floor_z, slab=list(CAR_SLAB), objects=rows), indent=1))
    print(f"OBJECTS OK: {len(rows)} objects, {sum(r['slab_min_xy'] is not None for r in rows)} reach the car's band "
          f"-> {a.out}", flush=True)


main()
