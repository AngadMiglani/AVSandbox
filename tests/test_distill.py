"""EXPERIMENTS #15: teacher data for distilling Cosmos (here with the sim renderer as a perfect teacher)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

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


def test_student_plugs_in_as_a_dynamics_model(tmp_path):
    import torch

    from sandbox.dynamics.base import Observation
    from sandbox.dynamics.distilled import DistilledDynamics, build_student
    from sandbox.env.car import CarState

    torch.save(dict(state_dict=build_student().state_dict(), y_mean=np.full(10, 1.0), y_std=np.ones(10)),
               tmp_path / "s.pt")
    model = DistilledDynamics(tmp_path / "s.pt")
    obs = Observation(state=CarState(1.0, 1.0, 0.3, 0.4), image=np.zeros((480, 832, 3), np.uint8), t=0.0,
                      action_history=np.zeros((1, 2)))
    acts = np.zeros((5, 40, 2))
    acts[:, :, 1] = 0.5
    roll = model.predict(obs, acts)
    assert roll.states.shape == (5, 40, 5)
    assert roll.extras["clearance"].shape == (5, 20) and roll.extras["readings"].shape == (5, 20, 10)
    assert list(roll.extras["frame_steps"]) == list(range(1, 40, 2))


def test_relative_poses_are_in_the_cars_frame():
    from sandbox.dynamics.distilled import relative_poses

    s0 = np.array([2.0, 1.0, np.pi / 2, 0.5, 0.0])
    ahead = np.array([[2.0, 2.0, np.pi / 2, 0.5, 0.0]])  # 1 m in the direction it faces
    assert relative_poses(s0, ahead)[0] == pytest.approx([1.0, 0.0, 0.0, 0.5], abs=1e-9)
