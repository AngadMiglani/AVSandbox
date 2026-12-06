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
