"""EXPERIMENTS #15: teacher data for distilling Cosmos (here with the sim renderer as a perfect teacher)."""

import importlib.util
from pathlib import Path

import numpy as np

from sandbox.env.car import CarParams

spec = importlib.util.spec_from_file_location("distill_teacher", Path(__file__).resolve().parents[1] / "scripts/distill_teacher.py")
dt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dt)


def test_start_views_are_reproducible_and_collision_free():
    car = CarParams()
    a, b = dt.start_view(70001, car), dt.start_view(70001, car)
    assert a is not None and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    room, s0, frame = a
    assert not room.collides(s0, car) and frame.shape == (480, 832, 3)
