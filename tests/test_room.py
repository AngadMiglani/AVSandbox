import numpy as np
import pytest

from sandbox.env.car import CarParams, CarState, car_discs
from sandbox.env.room import Box, Circle, Room, list_rooms, load_room, random_room, reachable
from sandbox.goals.schema import Goal

CAR = CarParams()


def empty_room(objects=(), walls=()):
    return Room("t", (6.0, 4.0), list(walls), list(objects), (1.0, 2.0, 0.0), Goal((5.0, 2.0)))


def test_sdf_box_and_circle():
    r = empty_room([Box("b", (3, 2), (1.0, 0.5)), Circle("c", (1, 3), 0.2)])
    np.testing.assert_allclose(r.sdf_per_solid(np.array([3.0, 3.0]))[4], 0.75)  # above box
    np.testing.assert_allclose(r.sdf_per_solid(np.array([3.0, 2.0]))[4], -0.25)  # box center
    np.testing.assert_allclose(r.sdf_per_solid(np.array([1.5, 3.0]))[5], 0.3)
    # outer walls: room center is 2.0 from north/south walls
    np.testing.assert_allclose(r.sdf(np.array([0.5, 2.0])), 0.5)


def test_sdf_rotated_box():
    r = empty_room([Box("b", (3, 2), (1.0, 0.2), yaw=np.pi / 2)])
    np.testing.assert_allclose(r.sdf_per_solid(np.array([3.0, 3.0]))[4], 0.5)  # long axis now along y
    np.testing.assert_allclose(r.sdf_per_solid(np.array([3.5, 2.0]))[4], 0.4)


def test_exact_collision_box_circle_wall():
    r = empty_room([Box("box", (3, 2), (0.4, 0.4)), Circle("leg", (1.5, 1.0), 0.03)])
    front = CAR.length - CAR.rear_overhang  # nose distance ahead of the rear axle
    # nose just touching box face at x=2.8
    assert r.collisions(CarState(2.8 - front + 0.01, 2.0, 0.0), CAR) == ["box"]
    assert r.collisions(CarState(2.8 - front - 0.01, 2.0, 0.0), CAR) == []
    # rotated car corner clipping the box
    assert r.collides(CarState(2.8 - front + 0.03, 2.15, 0.3), CAR)  # front-right corner pokes in
    assert not r.collides(CarState(2.8 - front + 0.03, 2.25, 0.3), CAR)  # same corner just above the box
    # chair leg under the side of the car
    assert r.collisions(CarState(1.4, 1.0 - CAR.width / 2 - 0.02, 0.0), CAR) == ["leg"]
    assert r.collisions(CarState(1.4, 1.0 - CAR.width / 2 - 0.04, 0.0), CAR) == []
    # wall
    assert "wall_west" in r.collisions(CarState(0.05, 2.0, 0.0), CAR)


def test_discs_are_conservative():
    """If the disc cover is clear of all solids, the exact check must also be clear."""
    r = load_room("living_room")
    rng = np.random.default_rng(0)
    for _ in range(500):
        s = np.array([rng.uniform(0, 6), rng.uniform(0, 5), rng.uniform(-np.pi, np.pi), 0, 0])
        centers, rad = car_discs(s, CAR)
        if r.sdf(centers).min() > rad:
            assert not r.collides(s, CAR)
        if r.collides(s, CAR):
            assert r.sdf(centers).min() <= rad


@pytest.mark.parametrize("name", list_rooms())
def test_room_configs_valid(name):
    r = load_room(name)
    assert not r.collides(CarState(*r.start), CAR), "start pose in collision"
    names = [s.name for s in r.solids]
    assert len(names) == len(set(names)), "object names must be unique"
    g = r.goal_point()
    if isinstance(r.goal.target, str):
        g = g + np.array([0, -(r.object(r.goal.target).radius + 0.3)])  # approach point
    assert reachable(r, np.array(r.start[:2]), g, CAR.width / 2 + 0.05)


def test_at_least_five_rooms():
    assert len(list_rooms()) >= 5


@pytest.mark.parametrize("seed", range(10))
def test_random_rooms_valid(seed):
    r = random_room(np.random.default_rng(seed))
    assert not r.collides(CarState(*r.start), CAR)
    assert r.sdf(np.asarray(r.goal.target)) > CAR.width / 2


def test_raycast_distances():
    r = empty_room([Box("b", (3, 2), (0.4, 0.4)), Circle("c", (1, 3.5), 0.2)])
    d = r.raycast((1.0, 2.0), [0.0, np.pi, np.pi / 2, -np.pi / 2], max_range=10.0)
    np.testing.assert_allclose(d, [1.8, 1.0, 1.3, 2.0], atol=1e-9)  # box face, west wall, circle, south wall
    assert r.raycast((1.0, 2.0), [0.0], max_range=1.0)[0] == 1.0  # clipped at max range
