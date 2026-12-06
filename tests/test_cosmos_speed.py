"""EXPERIMENTS #14: the speed sweep cuts planner-sized 2 s windows out of the clips correctly."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

spec = importlib.util.spec_from_file_location("cosmos_speed", Path(__file__).resolve().parents[1] / "scripts/cosmos_speed.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)


def test_windows_are_two_seconds_of_frames_and_twenty_action_rows():
    states = np.zeros((121, 5))
    states[:, 0] = np.linspace(0, 6.0, 121)  # 1 m/s straight ahead
    frames = np.zeros((61, 8, 8, 3), np.uint8)
    frames[:, 0, 0, 0] = np.arange(61)  # frame index stamped in a pixel
    w = cs.windows([SimpleNamespace(states=states, frames=frames)], world_scale=10.0)
    assert len(w) == 3
    for (first, av, real), f0 in zip(w, cs.STARTS):
        assert av.shape == (20, 9) and real.shape[0] == 21
        assert first[0, 0, 0] == f0 and real[-1, 0, 0, 0] == f0 + 20


def test_parked_windows_are_dropped():
    # BUGS #18: clips hold still after reaching their goal; frozen-frame PSNR is then inf and poisons the means
    states = np.zeros((121, 5))
    states[:41, 0] = np.linspace(0, 2.0, 41)  # moves for 2 s, then parks
    states[41:, 0] = 2.0
    frames = np.zeros((61, 8, 8, 3), np.uint8)
    w = cs.windows([SimpleNamespace(states=states, frames=frames)], world_scale=10.0)
    assert len(w) == 1  # only the first window moves
    assert cs.finite_mean([1.0, float("inf"), 3.0]) == 2.0
