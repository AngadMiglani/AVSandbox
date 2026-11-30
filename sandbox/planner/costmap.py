"""Cost-to-go field: shortest drivable distance to the goal, around walls and obstacles.

A 2 s MPC horizon is short. With straight-line distance as the goal cost, the car drives
greedily into dead ends (e.g. the U-trap in `dead_end`). Scoring imagined endpoints with the
geodesic distance instead gives the planner a correct "which way is closer" signal everywhere.

This is a property of the map and the goal, not of the dynamics model, so it is reused as-is
when the dynamics model is learned.
"""

from __future__ import annotations

import numpy as np

from sandbox.env.car import CarParams, car_discs
from sandbox.env.room import Room, free_space_grid
from sandbox.goals.geometry import goal_distance_points
from sandbox.goals.schema import Goal

_NEIGHBORS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]


def _relax(dist: np.ndarray, passable: np.ndarray, step_cost: float, max_iters: int = 5000) -> np.ndarray:
    """Wavefront relaxation on an 8-connected grid: dist = min(dist, neighbor + edge cost)."""
    d = dist.copy()
    for _ in range(max_iters):
        new = d.copy()
        for di, dj in _NEIGHBORS:
            c = step_cost * np.hypot(di, dj)
            src = d[max(-di, 0): d.shape[0] - max(di, 0), max(-dj, 0): d.shape[1] - max(dj, 0)]
            dst = new[max(di, 0): d.shape[0] - max(-di, 0), max(dj, 0): d.shape[1] - max(-dj, 0)]
            np.minimum(dst, src + c, out=dst)
        new = np.where(passable, new, dist)
        if np.array_equal(new, d):
            break
        d = new
    return d


class GoalField:
    """Geodesic distance-to-goal sampled on a grid, bilinearly interpolated.

    Evaluated at the car's body center (the same point `goal_distance` uses).
    """

    def __init__(self, room: Room, goal: Goal, car: CarParams, res: float = 0.05, seed_radius: float = 0.5,
                 obstacle_penalty: float = 5.0):
        self.room, self.goal, self.res = room, goal, res
        free, xs, ys = free_space_grid(room, car.width / 2 + 0.02, res)
        self.xs, self.ys = xs, ys
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        euclid = goal_distance_points(np.stack([gx, gy], -1), goal, room, car)

        # 1) seed: free cells near the goal that can *see* it start at their straight-line distance.
        #    Without the line-of-sight check, a cell on the far side of a thin wall gets seeded
        #    with its short straight-line distance, and the car parks behind the wall.
        near = free & (euclid <= seed_radius)
        near &= self._visible(np.stack([gx, gy], -1), room, goal, near)
        seed = np.where(near, euclid, np.inf)
        if not np.isfinite(seed).any():  # goal region fully blocked: fall back to nearest free cells
            near = free & (euclid <= euclid[free].min() + 0.1)
            seed = np.where(near, euclid, np.inf)
        d = _relax(seed, free, res)
        # 2) free cells disconnected from the goal: large but finite
        finite_max = d[np.isfinite(d)].max() if np.isfinite(d).any() else 0.0
        d = np.where(free & ~np.isfinite(d), finite_max + 5.0, d)
        # 3) cells too close to obstacles: extend outward with a steep slope. Never feeds back into
        #    free space, and never passes through solids (so it can't leak across a wall either).
        outside_solids = room.sdf(np.stack([gx, gy], -1)) > 0
        d = _relax(d, ~free & outside_solids, res * obstacle_penalty)
        d[~np.isfinite(d)] = finite_max + 10.0
        self.field = d
        self.free = free

    @staticmethod
    def _visible(grid_pts: np.ndarray, room: Room, goal: Goal, mask: np.ndarray, n_samples: int = 24) -> np.ndarray:
        """True where the straight segment from the cell to the goal crosses no solid (the target
        object itself excluded for object goals)."""
        out = np.zeros(mask.shape, dtype=bool)
        idx = np.argwhere(mask)
        if len(idx) == 0:
            return out
        cells = grid_pts[idx[:, 0], idx[:, 1]]  # (M, 2)
        target = room.goal_point(goal)
        t = np.linspace(0.0, 1.0, n_samples)[None, :, None]
        seg = cells[:, None, :] + t * (target - cells)[:, None, :]  # (M, S, 2)
        sd = room.sdf_per_solid(seg)  # (M, S, n_solids)
        if isinstance(goal.target, str):
            keep = [i for i, s in enumerate(room.solid_order) if s.name != goal.target]
            sd = sd[..., keep]
        out[idx[:, 0], idx[:, 1]] = (sd.min(axis=-1) > 0).all(axis=1)
        return out

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Geodesic distance (...,) at points (..., 2)."""
        p = np.asarray(points, dtype=float)
        fx = np.clip((p[..., 0] - self.xs[0]) / self.res, 0, len(self.xs) - 1 - 1e-9)
        fy = np.clip((p[..., 1] - self.ys[0]) / self.res, 0, len(self.ys) - 1 - 1e-9)
        i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx - i0, fy - j0
        f = self.field
        return ((1 - tx) * (1 - ty) * f[i0, j0] + tx * (1 - ty) * f[i0 + 1, j0]
                + (1 - tx) * ty * f[i0, j0 + 1] + tx * ty * f[i0 + 1, j0 + 1])


def snap_goal(room: Room, point, car: CarParams, from_xy=None, res: float = 0.05) -> tuple[np.ndarray, float]:
    """Move a point goal to the nearest spot the car can actually reach and fit in.

    A clicked/configured point can be inside a solid, or so close to a wall that the car's body
    center can never come within tolerance of it. The planner then parks at the closest safe
    spot forever: every candidate that gets nearer is a (predicted) collision. Snapping makes the
    goal achievable instead.

    "Fits": the body center is at least (disc radius + 0.13 m) from every solid, so the car can
    sit there at any heading. "Reachable": connected to `from_xy` (the car) through drivable space.
    Returns (goal point, distance moved).
    """
    p = np.asarray(point, dtype=float)
    _, radius = car_discs(np.zeros(5), car)
    fit = radius + 0.13
    drivable, xs, ys = free_space_grid(room, car.width / 2 + 0.02, res)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    sdf = room.sdf(np.stack([gx, gy], -1))
    ok = drivable & (sdf >= fit)
    if from_xy is not None:
        f = np.asarray(from_xy, dtype=float)
        cand = np.argwhere(drivable)
        start = tuple(cand[np.argmin((xs[cand[:, 0]] - f[0]) ** 2 + (ys[cand[:, 1]] - f[1]) ** 2)])
        seed = np.full(drivable.shape, np.inf)
        seed[start] = 0.0
        ok &= np.isfinite(_relax(seed, drivable, res))
    if not ok.any():
        return p, 0.0
    if room.sdf(p) >= fit:
        i, j = int(np.clip(p[0] // res, 0, len(xs) - 1)), int(np.clip(p[1] // res, 0, len(ys) - 1))
        if ok[i, j]:
            return p, 0.0
    cells = np.argwhere(ok)
    d2 = (xs[cells[:, 0]] - p[0]) ** 2 + (ys[cells[:, 1]] - p[1]) ** 2
    i, j = cells[np.argmin(d2)]
    q = np.array([xs[i], ys[j]])
    return q, float(np.linalg.norm(q - p))
