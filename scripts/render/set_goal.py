"""Name a real object of a held-out realistic room as the driving test's goal (EXPERIMENTS #13).

    python scripts/render/set_goal.py outputs/blender_rooms/v3/bedroom_rand_2 --object plant_pot --query "potted plant"

Reads <room>/camera/objects.json (scripts/render/room_objects.py), takes the object's footprint in the car's height
band, picks a start pose (rear axle >= 0.35 m from anything, >= 2.5 m from the goal, facing the room's middle,
heading on the 15 deg grid), writes <room>/goal.json and records it in <root>/manifest.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sandbox.render.floorplan_room import load_floorplan_room  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("room_dir")
    ap.add_argument("--object", required=True)
    ap.add_argument("--query", required=True, help="detector text for the object (OWLv2)")
    ap.add_argument("--min-dist", type=float, default=2.5)
    a = ap.parse_args()
    d = Path(a.room_dir)
    objs = {o["name"]: o for o in json.loads((d / "camera" / "objects.json").read_text())["objects"]}
    o = objs[a.object]
    if o["slab_min_xy"] is None:
        raise SystemExit(f"{a.object} has nothing in the car's height band")
    room = load_floorplan_room(d / "camera" / "floorplan.npz")
    lo = np.array(o["slab_min_xy"]) - room.world_offset
    hi = np.array(o["slab_max_xy"]) - room.world_offset
    center = (lo + hi) / 2
    W, H = room.size
    xs, ys = np.arange(0.05, W, 0.10), np.arange(0.05, H, 0.10)  # = the driving grid's positions (10 cm)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    p = np.stack([gx, gy], -1).reshape(-1, 2)
    ok = (room.sdf(p) > 0.35) & (np.linalg.norm(p - center, axis=1) >= a.min_dist)
    if not ok.any():
        raise SystemExit("no start pose far enough from the goal")
    free = p[room.sdf(p) > 0.35]
    mid = free.mean(0)
    cand = p[ok]
    start_xy = cand[np.argmax(np.linalg.norm(cand - center, axis=1))]  # the farthest clear spot from the goal
    h = np.arctan2(*(mid - start_xy)[::-1])
    h = np.round(h / np.radians(15)) * np.radians(15)
    goal = dict(name=f"goal_{a.object}", object=a.object, query=a.query, slab_min_xy=o["slab_min_xy"],
                slab_max_xy=o["slab_max_xy"], center_room=center.round(3).tolist(),
                start=[round(float(start_xy[0]), 3), round(float(start_xy[1]), 3), round(float(h), 4)],
                start_goal_dist_m=round(float(np.linalg.norm(start_xy - center)), 2))
    (d / "goal.json").write_text(json.dumps(goal, indent=1))
    mpath = d.parent / "manifest.json"
    if mpath.exists():
        m = json.loads(mpath.read_text())
        for r in m["rooms"]:
            if r["id"] == d.name:
                r["goal"] = goal
        mpath.write_text(json.dumps(m, indent=1))
    print(json.dumps(goal))


if __name__ == "__main__":
    main()
