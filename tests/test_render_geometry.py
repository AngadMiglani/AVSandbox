"""Render-layer geometry (docs/RENDER.md): the 3D car must line up with the sim's state and collision box."""

import numpy as np
import pytest

from sandbox.env.car import CarParams, car_footprint
from sandbox.render.geometry import RenderDims, car_to_world, state_to_pose, wheel_centers, wheel_spin


def test_dims_come_from_the_sim():
    car = CarParams()
    d = RenderDims.from_car(car)
    assert (d.wheelbase, d.length, d.width, d.rear_overhang, d.max_steer) == (
        car.wheelbase, car.length, car.width, car.rear_overhang, car.max_steer)
    assert d.front_x == pytest.approx(0.33) and d.rear_x == pytest.approx(-0.07)


def test_wheels_sit_inside_the_collision_rectangle():
    d = RenderDims.from_car()
    for name, (x, y, z) in wheel_centers(d).items():
        assert d.rear_x <= x - d.wheel_radius and x + d.wheel_radius <= d.front_x, name
        assert abs(y) + d.wheel_width / 2 <= d.width / 2 + 1e-9, name
        assert z == pytest.approx(d.wheel_radius), name  # resting on the floor
    assert wheel_centers(d)["front_left"][0] == pytest.approx(d.wheelbase)
    assert wheel_centers(d)["rear_left"][0] == 0.0  # origin = rear axle center


def test_render_body_matches_the_sim_footprint():
    # the body box drawn in Blender (rear_x..front_x, +-width/2) placed at a state = car_footprint's corners
    d = RenderDims.from_car()
    state = np.array([1.3, 0.7, 0.9, 0.0, 0.0])
    corners = [car_to_world((x, y, 0), *state[:3])[:2] for x, y in
               [(d.front_x, d.width / 2), (d.rear_x, d.width / 2), (d.rear_x, -d.width / 2), (d.front_x, -d.width / 2)]]
    np.testing.assert_allclose(np.array(corners), car_footprint(state, CarParams()), atol=1e-12)


def test_state_to_pose_is_a_yaw_about_z():
    loc, rot = state_to_pose([1.0, 2.0], [3.0, 4.0], [0.5, -1.0])
    np.testing.assert_allclose(loc, [[1, 3, 0], [2, 4, 0]])
    np.testing.assert_allclose(rot, [[0, 0, 0.5], [0, 0, -1.0]])


def test_wheel_spin_is_distance_over_radius():
    spin = wheel_spin(np.array([1.0, 1.0, -0.5, np.nan]), dt=0.05, radius=0.05)
    np.testing.assert_allclose(spin, [0.0, 1.0, 2.0, 1.5])  # 5 cm per step = 1 rad; reverse unwinds
