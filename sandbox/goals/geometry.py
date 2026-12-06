"""Batched goal geometry shared by the env (success checks) and the scorer (costs)."""

from __future__ import annotations

import numpy as np

from sandbox.env.car import IH, IX, IY, CarParams
from sandbox.env.room import Room
from sandbox.goals.schema import Goal


def body_centers(states: np.ndarray, car: CarParams) -> np.ndarray:
    """(..., 2) center of the car body for states (..., STATE_DIM)."""
    off = car.body_center_offset
    return np.stack([states[..., IX] + off * np.cos(states[..., IH]),
                     states[..., IY] + off * np.sin(states[..., IH])], axis=-1)


def goal_distance_points(points: np.ndarray, goal: Goal, room: Room, car: CarParams) -> np.ndarray:
    """Distance (...,) from car body-center positions (..., 2) to where the goal is satisfied.

    Point targets: euclidean distance to the point.
    Object targets: gap between the car's bumper and the object's surface (approx: SDF of the
    object at the body center minus half the car length), clipped at 0.
    Relations other than at/near currently use the same distance (to refine with language goals).
    """
    p = np.asarray(points, dtype=float)
    if isinstance(goal.target, str):
        idx = room.solid_order.index(room.object(goal.target))
        return np.maximum(room.sdf_per_solid(p)[..., idx] - car.length / 2, 0.0)
    return np.linalg.norm(p - np.asarray(goal.target), axis=-1)


def goal_distance(states: np.ndarray, goal: Goal, room: Room, car: CarParams) -> np.ndarray:
    """Distance (...,) from car states (..., STATE_DIM) to the goal; see goal_distance_points."""
    return goal_distance_points(body_centers(np.asarray(states, dtype=float), car), goal, room, car)
