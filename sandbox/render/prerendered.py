"""The car's camera in a realistic room, from prerendered frames (EXPERIMENTS #13 driving tests).

A held-out room's drivable space is prerendered on a pose grid (scripts/render/make_grid.py: 10 cm x 15 deg, every
collision-free pose). `PrerenderedCamera.render(state)` returns the frame of the nearest grid pose, so it can replace
the raycaster `Camera` as `RCCarEnv.camera` (and as `SimRenderBackend.camera`: perfect imagination in the realistic
room) with no other change. A state whose nearest pose wasn't rendered (it collides) falls back to the nearest
rendered pose: same heading first, then neighbouring headings. States are in the room frame (FloorplanRoom).

<grid>/grid_index.npz: xs, ys, hs (grid axes, room frame) and index (nx, ny, nh) int32 = frame number or -1.
<grid>/frames/f_<i:06d>.png (scripts/render/room_batch_render.py).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from sandbox.dynamics.cosmos import COSMOS_CAMERA
from sandbox.render.batch import frame_name, nearest_pose


class PrerenderedCamera:
    def __init__(self, grid_dir: str | Path, params=COSMOS_CAMERA, cache: int = 256):
        g = Path(grid_dir)
        d = np.load(g / "grid_index.npz")
        self.xs, self.ys, self.hs, self.index = d["xs"], d["ys"], d["hs"], d["index"]
        self.frames, self.p = g / "frames", params
        self._load = lru_cache(maxsize=cache)(self._read)
        self.misses = 0  # renders that fell back to a non-nearest pose

    def set_room(self, room):  # RCCarEnv calls this on reset; the frames belong to one room
        pass

    @staticmethod
    def _read_png(path: Path) -> np.ndarray:
        from PIL import Image

        return np.asarray(Image.open(path).convert("RGB"))

    def _read(self, i: int) -> np.ndarray:
        return self._read_png(self.frames / frame_name(i))

    def lookup(self, state) -> int:
        s = state.to_array() if hasattr(state, "to_array") else np.asarray(state, float)
        i, j, k = nearest_pose(self.xs, self.ys, self.hs, s)
        f = self.index[i, j, k]
        if f >= 0:
            return int(f)
        self.misses += 1
        nh = len(self.hs)
        for r in range(1, max(self.index.shape[:2])):
            for dk in (0, 1, -1, 2, -2):
                win = self.index[max(i - r, 0): i + r + 1, max(j - r, 0): j + r + 1, (k + dk) % nh]
                ok = np.argwhere(win >= 0)
                if len(ok):
                    ci, cj = ok[np.argmin(np.abs(ok - [min(i, r), min(j, r)]).sum(1))]
                    return int(win[ci, cj])
        raise ValueError("no rendered frames in this grid")

    def render(self, state, return_depth: bool = False) -> np.ndarray:
        if return_depth:
            raise NotImplementedError("prerendered frames carry no depth")
        return self._load(self.lookup(state)).copy()
