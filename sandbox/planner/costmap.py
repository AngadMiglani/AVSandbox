"""Cost-to-go field: shortest drivable distance to the goal, around walls and obstacles.

A 2 s MPC horizon is short. With straight-line distance as the goal cost, the car drives
greedily into dead ends (e.g. the U-trap in `dead_end`). Scoring imagined endpoints with the
geodesic distance instead gives the planner a correct "which way is closer" signal everywhere.

This is a property of the map and the goal, not of the dynamics model, so it is reused as-is
when the dynamics model is learned.
"""

from __future__ import annotations

import numpy as np

from sandbox.env.car import CarParams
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

        # 1) seed: free cells near the goal start at their straight-line goal distance
        seed = np.where(free & (euclid <= seed_radius), euclid, np.inf)
        if not np.isfinite(seed).any():  # goal region fully blocked: fall back to nearest free cells
            near = free & (euclid <= euclid[free].min() + 0.1)
            seed = np.where(near, euclid, np.inf)
        d = _relax(seed, free, res)
        # 2) free cells disconnected from the goal: large but finite
        finite_max = d[np.isfinite(d)].max() if np.isfinite(d).any() else 0.0
        d = np.where(free & ~np.isfinite(d), finite_max + 5.0, d)
        # 3) cells too close to obstacles: extend outward with a steep slope (never feeds back into free space)
        d = _relax(d, ~free, res * obstacle_penalty)
        d[~np.isfinite(d)] = finite_max + 10.0
        self.field = d
        self.free = free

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
