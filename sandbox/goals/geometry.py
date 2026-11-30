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


def goal_distance(states: np.ndarray, goal: Goal, room: Room, car: CarParams) -> np.ndarray:
    """Distance (...,) from the car to where the goal is satisfied.

    Point targets: body center to the point.
    Object targets: gap between the car's bumper and the object's surface (approx: SDF of the
    object at the body center minus half the car length), clipped at 0.
    Relations other than at/near are refined in later phases; for now they use the same distance.
    """
    c = body_centers(np.asarray(states, dtype=float), car)
    if isinstance(goal.target, str):
        obj = room.object(goal.target)
        idx = room.solid_order.index(obj)
        d = room.sdf_per_solid(c)[..., idx] - car.length / 2
        return np.maximum(d, 0.0)
    return np.linalg.norm(c - np.asarray(goal.target), axis=-1)
