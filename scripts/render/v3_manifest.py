"""Dataset v3 room manifest (EXPERIMENTS #13): pick the rooms and record type, seed, areas and split.

    python scripts/render/v3_manifest.py --root outputs/blender_rooms/v3 --train 10 --heldout 2 [--min-free 3.0]

Reads every <root>/<type>_<seed>/camera/timings.json (from room_camera.py --floorplan-only) and time_v.txt, drops
rooms whose free floor (>= 0.3 m from anything in the car's height band) is under --min-free m2 or where any v2
source can't produce an episode (e.g. no near-miss line in a small bathroom), then picks the held-out rooms first (the largest living room and bedroom, so
driving tests have space) and up to --train training rooms, mixing types round-robin (largest free area first).
Writes <root>/manifest.json and prints a table. Clip seeds: training room k gets 80000 + 1000 k + (0..99).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

V3_BASE_SEED = 80000


def room_info(d: Path) -> dict | None:
    t = d / "camera" / "timings.json"
    if not t.exists():
        return None
    info = json.loads(t.read_text())
    m = re.match(r"(.+)_(\d+)$", d.name)
    tv = (d / "time_v.txt").read_text() if (d / "time_v.txt").exists() else ""
    wall = re.search(r"Elapsed \(wall clock\) time.*: (\S+)", tv)
    mem = re.search(r"Maximum resident set size \(kbytes\): (\d+)", tv)
    return dict(id=d.name, type=m.group(1).removesuffix("_rand"), seed=int(m.group(2)), room_m2=round(info["inside_m2"], 1),
                free_m2=round(info["free_m2"], 1), blocked_m2=round(info["occupied_in_slab_m2"], 1),
                triangles=info["n_triangles"], objects=info["n_objects"], gen_wall=wall.group(1) if wall else None,
                gen_peak_gb=round(int(mem.group(1)) / 2**20, 2) if mem else None, dir=str(d))


def missing_sources(d: Path) -> list[str]:
    """The v2 sources that can't produce an episode in this room (e.g. no near-miss line in a small bathroom)."""
    from sandbox.data.clips_room import room_episode
    from sandbox.data.clips_v2 import SOURCES
    from sandbox.render.floorplan_room import load_floorplan_room

    room = load_floorplan_room(d / "camera" / "floorplan.npz")
    missing = []
    for k, src in enumerate(SOURCES):
        try:
            room_episode(k, src, room, seconds=1.0, base_seed=99000)
        except RuntimeError:
            missing.append(src)
    return missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--train", type=int, default=10)
    ap.add_argument("--heldout", type=int, default=2)
    ap.add_argument("--min-free", type=float, default=3.0)
    a = ap.parse_args()
    rooms = [r for r in (room_info(d) for d in sorted(Path(a.root).iterdir()) if d.is_dir()) if r]
    for r in rooms:
        r["missing_sources"] = missing_sources(Path(r["dir"])) if r["free_m2"] >= a.min_free else ["(too small)"]
        r["usable"] = not r["missing_sources"]
    ok = sorted([r for r in rooms if r["usable"]], key=lambda r: -r["free_m2"])
    held = []
    for t in ("livingroom", "bedroom", "diningroom"):
        c = [r for r in ok if r["type"] == t and r not in held]
        if c and len(held) < a.heldout:
            held.append(c[0])
    by_type = {}
    for r in ok:
        if r not in held:
            by_type.setdefault(r["type"], []).append(r)
    train = []
    while len(train) < a.train and any(by_type.values()):
        for t in sorted(by_type, key=lambda t: -by_type[t][0]["free_m2"] if by_type[t] else 0):
            if by_type[t] and len(train) < a.train:
                train.append(by_type[t].pop(0))
    for k, r in enumerate(train):
        r.update(split="train", clip_seeds=[V3_BASE_SEED + 1000 * k, V3_BASE_SEED + 1000 * k + 99])
    for r in held:
        r["split"] = "heldout"
    for r in rooms:
        r.setdefault("split", "unused" if r["usable"] else "rejected")
    Path(a.root, "manifest.json").write_text(json.dumps(dict(rooms=rooms, min_free_m2=a.min_free), indent=1))
    print(f"{'room':22s} {'split':8s} {'room m2':>7s} {'free m2':>7s} {'gen':>8s} {'peak GB':>7s}")
    for r in sorted(rooms, key=lambda r: (r["split"], r["id"])):
        print(f"{r['id']:22s} {r['split']:8s} {r['room_m2']:7.1f} {r['free_m2']:7.1f} {r['gen_wall'] or '':>8s} "
              f"{r['gen_peak_gb'] or 0:7.2f}  {','.join(r['missing_sources'])}")


if __name__ == "__main__":
    main()
