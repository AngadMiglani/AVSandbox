"""Realistic training / evaluation data for the clearance probe (EXPERIMENTS #13): frames from Infinigen rooms.

The probe (sandbox/probe.py: 9 rays + front clearance from a 160x96 frame) was trained on raycaster frames only.
This makes the same kind of samples in realistic rooms: poses from `sandbox.probe.sample_pose` (near walls and
slightly into them, camera outside any solid), labels from `sandbox.probe.labels` on the room's referee floor plan
(sandbox/render/floorplan_room.py), frames prerendered in Blender at 832x480 and downsampled by `sandbox.probe.prepare`.

    # training rooms only: poses + labels, then render with room_render_multi.sbatch
    python scripts/render/probe_room_data.py plan --root outputs/blender_rooms/v3 --split train --per-room 2000
    # after rendering: frames -> 160x96 + labels in one npz
    python scripts/render/probe_room_data.py pack --root outputs/blender_rooms/v3 --split train --out <probe_train.npz>
    # held-out rooms: labels at already-rendered driving-grid poses (no extra renders)
    python scripts/render/probe_room_data.py grid-eval --root outputs/blender_rooms/v3 --per-room 1500 --out <eval.npz>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sandbox.env.car import CarParams  # noqa: E402
from sandbox.probe import labels, prepare, sample_pose  # noqa: E402
from sandbox.render.batch import frame_name, save_pose_file  # noqa: E402
from sandbox.render.floorplan_room import load_floorplan_room  # noqa: E402

PROBE_SEED = 70000


def rooms(root: Path, split: str) -> list[dict]:
    m = json.loads((root / "manifest.json").read_text())["rooms"]
    return sorted([r for r in m if r["split"] == split], key=lambda r: r["id"])


def plan(a):
    car = CarParams()
    lines = []
    for k, r in enumerate(rooms(Path(a.root), a.split)):
        d = Path(r["dir"])
        room = load_floorplan_room(d / "camera" / "floorplan.npz")
        rng = np.random.default_rng(PROBE_SEED + k)
        states, ys = [], []
        while len(states) < a.per_room:
            s = sample_pose(room, rng, car)
            if s is not None:
                states.append(s)
                ys.append(labels(room, s, car))
        out = d / "probe"
        out.mkdir(exist_ok=True)
        save_pose_file(out / "poses.npz", room.to_world(np.array(states)), room.floor_z)
        np.savez_compressed(out / "labels.npz", states=np.array(states), y=np.array(ys, np.float32))
        lines.append(f"{d / 'scene.blend'} {out / 'poses.npz'} {out / 'frames'}")
        print(f"{r['id']}: {len(states)} poses, front clearance < 5 cm in {np.mean(np.array(ys)[:, -1] < 0.05):.0%}",
              flush=True)
    (Path(a.root) / f"probe_{a.split}_list.txt").write_text("\n".join(lines) + "\n")


def _frames(folder: Path, idx) -> np.ndarray:
    from PIL import Image

    return prepare(np.stack([np.asarray(Image.open(folder / frame_name(int(i))).convert("RGB")) for i in idx]))


def pack(a):
    X, Y, R = [], [], []
    for r in rooms(Path(a.root), a.split):
        p = Path(r["dir"]) / "probe"
        y = np.load(p / "labels.npz")["y"]
        X.append(_frames(p / "frames", range(len(y))))
        Y.append(y)
        R += [r["id"]] * len(y)
        print(r["id"], len(y), flush=True)
    np.savez_compressed(a.out, X=np.concatenate(X), Y=np.concatenate(Y).astype(np.float32), room=np.array(R))
    print(f"{sum(len(y) for y in Y)} samples -> {a.out}")


def grid_eval(a):
    """Held-out rooms: sample rendered driving-grid poses (stratified: half with front clearance < 15 cm) and label them."""
    car = CarParams()
    X, Y, R = [], [], []
    for k, r in enumerate(rooms(Path(a.root), "heldout")):
        d = Path(r["dir"])
        room = load_floorplan_room(d / "camera" / "floorplan.npz")
        g = np.load(d / "grid" / "grid_index.npz")
        ijk = np.argwhere(g["index"] >= 0)
        states = np.column_stack([g["xs"][ijk[:, 0]], g["ys"][ijk[:, 1]], g["hs"][ijk[:, 2]],
                                  np.zeros(len(ijk)), np.zeros(len(ijk))])
        ys = np.array([labels(room, s, car) for s in states], np.float32)
        rng = np.random.default_rng(PROBE_SEED + 100 + k)
        near = np.flatnonzero(ys[:, -1] < 0.15)
        far = np.flatnonzero(ys[:, -1] >= 0.15)
        half = a.per_room // 2
        pick = np.concatenate([rng.choice(near, min(half, len(near)), replace=False),
                               rng.choice(far, a.per_room - min(half, len(near)), replace=False)])
        frames = g["index"][tuple(ijk[pick].T)]
        X.append(_frames(d / "grid" / "frames", frames))
        Y.append(ys[pick])
        R += [r["id"]] * len(pick)
        print(f"{r['id']}: {len(pick)} grid frames ({min(half, len(near))} with front clearance < 15 cm)", flush=True)
    np.savez_compressed(a.out, X=np.concatenate(X), Y=np.concatenate(Y), room=np.array(R))
    print(f"-> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--root", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--per-room", type=int, default=2000)
    k = sub.add_parser("pack")
    k.add_argument("--root", required=True)
    k.add_argument("--split", default="train")
    k.add_argument("--out", required=True)
    e = sub.add_parser("grid-eval")
    e.add_argument("--root", required=True)
    e.add_argument("--per-room", type=int, default=1500)
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    {"plan": plan, "pack": pack, "grid-eval": grid_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
