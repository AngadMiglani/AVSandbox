"""Tests for the imitation-learning teacher (EXPERIMENTS #8). They skip until the function is written."""

import numpy as np
import pytest

from sandbox.nurec import imitation as im


def call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as e:
        pytest.skip(f"not written yet: {e}")


STRAIGHT = np.stack([np.linspace(0, 100, 201), np.zeros(201)], axis=1)  # along +x, 0.5 m spacing
THETA = np.linspace(0, np.pi, 300)
CIRCLE = np.stack([20 * np.cos(THETA), 20 * np.sin(THETA)], axis=1)  # CCW half circle, radius 20 m


def test_lateral_error_sign_and_size():
    assert call(im.lateral_error, 10.0, 1.5, STRAIGHT) == pytest.approx(1.5, abs=1e-6)   # left = +
    assert call(im.lateral_error, 10.0, -2.0, STRAIGHT) == pytest.approx(-2.0, abs=1e-6)
    assert call(im.lateral_error, 37.3, 0.0, STRAIGHT) == pytest.approx(0.0, abs=1e-6)
    # inside a CCW circle is to the left of travel
    assert call(im.lateral_error, 0.0, 18.0, CIRCLE) == pytest.approx(2.0, abs=0.05)


def test_on_a_straight_path_steer_is_zero_when_aligned():
    assert call(im.pure_pursuit_steer, 10.0, 0.0, 0.0, STRAIGHT) == pytest.approx(0.0, abs=1e-6)


def test_steers_back_toward_the_path():
    left_of_path = call(im.pure_pursuit_steer, 10.0, 1.0, 0.0, STRAIGHT)
    right_of_path = call(im.pure_pursuit_steer, 10.0, -1.0, 0.0, STRAIGHT)
    assert left_of_path < 0 < right_of_path  # left of the path -> steer right (negative)
    assert left_of_path == pytest.approx(-right_of_path, abs=1e-9)  # symmetric
    # pointed away from the path (on it, turned 20° left) -> steer right
    assert call(im.pure_pursuit_steer, 10.0, 0.0, np.radians(20), STRAIGHT) < 0


def test_matches_the_curvature_of_a_circle():
    # on the circle, heading along it: pure pursuit's arc ~ the circle itself -> delta ~ atan(L / R)
    x, y, h = 20 * np.cos(0.5), 20 * np.sin(0.5), 0.5 + np.pi / 2
    want = np.arctan(im.WHEELBASE / 20.0) / im.MAX_STEER
    assert call(im.pure_pursuit_steer, x, y, h, CIRCLE) == pytest.approx(want, rel=0.05)


def test_output_is_clipped():
    # on the path but facing 90° to the left -> needs more than full lock, gets exactly full lock
    s = call(im.pure_pursuit_steer, 10.0, 0.0, np.pi / 2, STRAIGHT)
    assert -1.0 <= s <= 1.0 and abs(s) == pytest.approx(1.0)


def test_path_xy_heading_reads_the_rig_x_axis():
    T = np.tile(np.eye(4), (2, 1, 1))
    c, s = np.cos(0.3), np.sin(0.3)
    T[1, :2, :2] = [[c, -s], [s, c]]
    T[1, :2, 3] = [5.0, 1.0]
    xy, h = im.path_xy_heading(T)
    np.testing.assert_allclose(xy, [[0, 0], [5, 1]])
    np.testing.assert_allclose(h, [0.0, 0.3])
