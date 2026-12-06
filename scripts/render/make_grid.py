"""Pose grid for prerendering a held-out room's driving test (EXPERIMENTS #13).

    python scripts/render/make_grid.py <room dir> [--dxy 0.10 --dh 15]

Every collision-free rear-axle pose on the grid (car disc cover clear of the floor plan) gets a frame. Writes
<room>/grid/poses.npz (Blender-scene poses for room_batch_render.py) and <room>/grid/grid_index.npz (axes + frame
index per grid cell, -1 = not rendered) for sandbox/render/prerendered.PrerenderedCamera.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sandbox.render.batch import pose_grid, save_pose_file  # noqa: E402
from sandbox.render.floorplan_room import load_floorplan_room  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("room_dir")
    ap.add_argument("--dxy", type=float, default=0.10)
    ap.add_argument("--dh", type=float, default=15.0)
    ap.add_argument("--name", default="grid", help="output folder under the room (e.g. grid20 for a coarse grid)")
    a = ap.parse_args()
    d = Path(a.room_dir)
    room = load_floorplan_room(d / "camera" / "floorplan.npz")
    xs, ys, hs, ok = pose_grid(room, a.dxy, a.dh)
    index = np.full(ok.shape, -1, np.int32)
    ijk = np.argwhere(ok)
    index[tuple(ijk.T)] = np.arange(len(ijk))
    states = np.column_stack([xs[ijk[:, 0]], ys[ijk[:, 1]], hs[ijk[:, 2]]])
    out = d / a.name
    out.mkdir(exist_ok=True)
    save_pose_file(out / "poses.npz", room.to_world(states), room.floor_z)
    np.savez_compressed(out / "grid_index.npz", xs=xs, ys=ys, hs=hs, index=index, dxy=a.dxy, dh_deg=a.dh)
    print(f"{d.name}: {len(ijk)} frames ({ok.any(-1).sum()} positions x {len(hs)} headings, collision-free only) -> {out}")


if __name__ == "__main__":
    main()
