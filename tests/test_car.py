import numpy as np

from sandbox.env.car import (IH, IV, IX, IY, Car, CarParams, CarState, bicycle_step, car_discs, car_footprint,
                             rollout_states)


def run(p, action, steps, s0=None):
    s = np.zeros(5) if s0 is None else s0
    for _ in range(steps):
        s = bicycle_step(s, np.asarray(action, float), p)
    return s


def test_straight_line_reaches_max_speed():
    p = CarParams()
    s = run(p, [0, 1], 60)
    assert abs(s[IV] - p.max_speed) < 1e-2
    assert abs(s[IY]) < 1e-9 and abs(s[IH]) < 1e-9
    assert s[IX] > 2.0


def test_reverse_is_slower():
    p = CarParams()
    s = run(p, [0, -1], 60)
    assert abs(s[IV] + p.max_reverse_speed) < 1e-2 and s[IX] < 0


def test_turning_radius_matches_bicycle_geometry():
    p = CarParams()
    s = run(p, [1, 0.5], 60)  # reach steady state
    h0, x0, y0 = s[IH], s[IX], s[IY]
    dist = 0.0
    for _ in range(20):
        s2 = bicycle_step(s, np.array([1, 0.5]), p)
        dist += np.hypot(s2[IX] - s[IX], s2[IY] - s[IY])
        s = s2
    dh = (s[IH] - h0 + np.pi) % (2 * np.pi) - np.pi
    radius = dist / dh
    assert dh > 0  # positive steering turns left (counter-clockwise)
    assert abs(radius - p.wheelbase / np.tan(p.max_steer)) < 0.02


def test_rollout_matches_sequential_steps():
    p = CarParams()
    rng = np.random.default_rng(0)
    acts = rng.uniform(-1, 1, (4, 10, 2))
    s0 = np.array([1.0, 2.0, 0.3, 0.2, 0.0])
    out = rollout_states(s0, acts, p)
    for n in range(4):
        s = s0.copy()
        for k in range(10):
            s = bicycle_step(s, acts[n, k], p)
            np.testing.assert_allclose(out[n, k], s)


def test_discs_cover_footprint():
    p = CarParams()
    s = np.array([1.0, 1.0, 0.7, 0, 0])
    corners = car_footprint(s, p)
    centers, r = car_discs(s, p)
    for c in corners:
        assert np.min(np.linalg.norm(centers - c, axis=1)) <= r + 1e-9


def test_car_delay_and_noise():
    p = CarParams(delay_steps=2)
    car = Car(p, CarState())
    car.step([0, 1])
    car.step([0, 1])
    assert car.state.speed == 0.0  # still delayed
    car.step([0, 1])
    assert car.state.speed > 0
    noisy = Car(CarParams(action_noise=0.2), CarState(), np.random.default_rng(1))
    clean = Car(CarParams(), CarState())
    for _ in range(20):
        noisy.step([0, 0.5])
        clean.step([0, 0.5])
    assert noisy.state.to_array()[IY] != clean.state.to_array()[IY]
