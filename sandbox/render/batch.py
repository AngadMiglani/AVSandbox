"""Prerendering in batches (EXPERIMENTS #13 step 2a): split a pose file into chunks for a Slurm array.

A pose file (`poses.npz`) holds `world` (N, 3): x, y, heading in the Blender scene, and `floor_z`; frame i is written
as `<frames>/f_<i:06d>.png`, so chunks can render in any order, on any node, and be re-run safely (done frames are
skipped).
"""

from __future__ import annotations

import numpy as np


def chunk_bounds(n: int, n_chunks: int, k: int) -> tuple[int, int]:
    """[lo, hi) of chunk k when n items are split into n_chunks contiguous chunks as evenly as possible."""
    if not 0 <= k < n_chunks:
        raise ValueError(f"chunk {k} out of range for {n_chunks} chunks")
    base, extra = divmod(n, n_chunks)
    lo = k * base + min(k, extra)
    return lo, lo + base + (1 if k < extra else 0)


def frame_name(i: int) -> str:
    return f"f_{i:06d}.png"


def save_pose_file(path, world: np.ndarray, floor_z: float, **meta):
    np.savez_compressed(path, world=np.asarray(world, float).reshape(-1, 3), floor_z=float(floor_z), **meta)


# ---------------------------------------------------------------------------------------------------- driving grid
def pose_grid(room, dxy: float, dh_deg: float, car=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grid of rear-axle poses for prerendering a driving test (step 2c): positions every `dxy` m over the room and
    headings every `dh_deg`. Returns (xs, ys, headings) and a bool (nx, ny, nh) mask of collision-free poses (the
    car's disc cover clear of the room's sdf); only those need frames."""
    from sandbox.env.car import CarParams, car_discs

    car = car or CarParams()
    W, H = room.size
    xs, ys = np.arange(dxy / 2, W, dxy), np.arange(dxy / 2, H, dxy)
    hs = np.radians(np.arange(0.0, 360.0, dh_deg))
    gx, gy, gh = np.meshgrid(xs, ys, hs, indexing="ij")
    st = np.stack([gx, gy, gh, np.zeros_like(gx), np.zeros_like(gx)], -1)
    c, r = car_discs(st, car)
    return xs, ys, hs, room.sdf(c).min(-1) - r > 0


def nearest_pose(xs: np.ndarray, ys: np.ndarray, hs: np.ndarray, state) -> tuple[int, int, int]:
    """Grid index (i, j, k) of the prerendered pose nearest to a car state (x, y, heading): how a prerendered camera
    would answer `render(state)` (step 2c)."""
    i = int(np.clip(np.rint((state[0] - xs[0]) / (xs[1] - xs[0])), 0, len(xs) - 1))
    j = int(np.clip(np.rint((state[1] - ys[0]) / (ys[1] - ys[0])), 0, len(ys) - 1))
    dh = hs[1] - hs[0]
    k = int(np.rint((state[2] % (2 * np.pi)) / dh)) % len(hs)
    return i, j, k
