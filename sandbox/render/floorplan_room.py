"""A sandbox `Room` built from a realistic room's referee floor plan (EXPERIMENTS #13 step 2b).

`scripts/render/room_camera.py` slices an Infinigen room's meshes into `floorplan.npz`: on a 5 cm grid, which cells
hold geometry in the car's height band (0.02-0.15 m above the floor) and which cells are inside the room. This module
turns that into a regular `Room`, so everything written against `Room` (the env's collision checks, MPC's geodesic
goal field, start/goal sampling, the dataset v2 clip sources) runs here unchanged; only the camera is replaced
(frames are prerendered in Blender, scripts/render/room_batch_render.py):

- Blocked = geometry in the band, or outside the room. Blocked cells are merged into axis-aligned rectangles
  (`Box` solids). Pieces connected to the outside are walls; the rest are named objects (`furniture_<k>`), so
  object-goal and near-miss sources have targets.
- `sdf()` is a signed distance transform of the grid (bilinear between cell centers, boundary half a cell from the
  centers), not the min over hundreds of boxes: fast, and exact to the grid.
- Room frame: the grid's corner is (0, 0) and it spans [0, W] x [0, H]; `world_offset` (+ `floor_z`) maps room-frame
  states back to the Blender scene for rendering (`to_world`).
Used for trajectories and the referee only; the car never sees it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from sandbox.env.car import IX, IY
from sandbox.env.room import Box, Room


def merge_rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Cover the True cells of a 2D mask with disjoint axis-aligned rectangles (i0, j0, i1, j1), exclusive ends.
    Greedy: from each uncovered cell, extend along j as far as possible, then along i while the whole run fits."""
    m = np.asarray(mask, bool)
    used = np.zeros_like(m)
    rects = []
    ni, nj = m.shape
    for i in range(ni):
        j = 0
        while j < nj:
            if not m[i, j] or used[i, j]:
                j += 1
                continue
            j1 = j
            while j1 < nj and m[i, j1] and not used[i, j1]:
                j1 += 1
            i1 = i + 1
            while i1 < ni and m[i1, j:j1].all() and not used[i1, j:j1].any():
                i1 += 1
            used[i:i1, j:j1] = True
            rects.append((i, j, i1, j1))
            j = j1
    return rects


class FloorplanRoom(Room):
    """`Room` whose solids come from a floor-plan grid; see the module docstring."""

    def set_grid(self, blocked: np.ndarray, res: float, world_offset, floor_z: float):
        self.blocked, self.res = np.asarray(blocked, bool), float(res)
        self.world_offset, self.floor_z = np.asarray(world_offset, float), float(floor_z)
        # signed distance at cell centers: + outside solids (to the nearest blocked cell's edge), - inside
        out = ndimage.distance_transform_edt(~self.blocked) * res - res / 2
        inn = ndimage.distance_transform_edt(self.blocked) * res - res / 2
        self._sdf_grid = np.where(self.blocked, -inn, out)
        return self

    def sdf(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, float)
        g = self._sdf_grid
        n = np.array(g.shape)
        u = p / self.res - 0.5  # continuous cell-center coordinates
        uc = np.clip(u, 0, n - 1)
        outside = np.linalg.norm((u - uc) * self.res, axis=-1)  # beyond the grid: further into the outer wall
        i0 = np.clip(np.floor(uc).astype(int), 0, n - 2)
        f = uc - i0
        a, b = i0[..., 0], i0[..., 1]
        fx, fy = f[..., 0], f[..., 1]
        v = (g[a, b] * (1 - fx) * (1 - fy) + g[a + 1, b] * fx * (1 - fy) + g[a, b + 1] * (1 - fx) * fy
             + g[a + 1, b + 1] * fx * fy)
        return v - outside

    def to_world(self, states: np.ndarray) -> np.ndarray:
        """(..., >=3) room-frame states -> (..., 3) Blender-scene (x, y, heading)."""
        s = np.asarray(states, float)
        return np.stack([s[..., IX] + self.world_offset[0], s[..., IY] + self.world_offset[1], s[..., 2]], -1)


def room_from_grid(blocked: np.ndarray, res: float, name: str = "floorplan", world_offset=(0.0, 0.0),
                   floor_z: float = 0.0, object_height: float = 0.5) -> FloorplanRoom:
    blocked = np.asarray(blocked, bool)
    labels, n = ndimage.label(blocked, structure=np.ones((3, 3)))
    edge = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
    walls, objects = [], []
    for k in range(1, n + 1):
        comp = labels == k
        for r, (i0, j0, i1, j1) in enumerate(merge_rectangles(comp)):
            center = ((i0 + i1) / 2 * res, (j0 + j1) / 2 * res)
            size = ((i1 - i0) * res, (j1 - j0) * res)
            if k in edge:
                walls.append(Box(f"wall_{k}_{r}", center, size))
            else:
                objects.append(Box(f"furniture_{k}_{r}", center, size, 0.0, "brown", object_height))
    W, H = blocked.shape[0] * res, blocked.shape[1] * res
    room = FloorplanRoom(name, (W, H), walls, objects)
    return room.set_grid(blocked, res, world_offset, floor_z)


def load_floorplan_room(path: str | Path, name: str | None = None) -> FloorplanRoom:
    """`floorplan.npz` from scripts/render/room_camera.py -> FloorplanRoom (blocked = in the car's band or outside)."""
    d = np.load(path)
    x0, y0, _, _, res = d["grid"]
    blocked = d["occupied"] | ~d["inside"]
    return room_from_grid(blocked, float(res), name or Path(path).parent.parent.name, (float(x0), float(y0)),
                          float(d["floor_z"]))


def add_goal_object(room: FloorplanRoom, name: str, slab_min_xy, slab_max_xy, world: bool = True) -> FloorplanRoom:
    """Name a real object of the room as a goal: a `Box` over its footprint in the car's height band (from
    scripts/render/room_objects.py, Blender-scene coordinates if `world`). Its cells are already blocked in the grid,
    so the referee is unchanged; the box gives `Goal(name)` a target (goal_distance uses the per-solid sdf)."""
    lo, hi = np.asarray(slab_min_xy, float), np.asarray(slab_max_xy, float)
    if world:
        lo, hi = lo - room.world_offset, hi - room.world_offset
    goal = Box(name, tuple((lo + hi) / 2), tuple(np.maximum(hi - lo, room.res)), 0.0, "red", 0.5)
    rebuilt = FloorplanRoom(room.name, room.size, room.walls, list(room.objects) + [goal], room.start, room.goal,
                            room.wall_height)
    return rebuilt.set_grid(room.blocked, room.res, room.world_offset, room.floor_z)
