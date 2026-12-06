"""Realistic rooms (EXPERIMENTS #13): camera pose and the referee's floor-plan slice, on tiny synthetic meshes."""

import numpy as np
import pytest

from sandbox.env.camera import CameraParams
from sandbox.render.room_slice import (CAMERA_FORWARD, CAMERA_HEIGHT, Grid, car_camera_pose, clip_to_slab, drivable,
                                       estimate_floor_z, euler_xyz_matrix, floor_mask, pick_poses, slab_occupancy)


def box_tris(x0, x1, y0, y1, z0, z1):
    """12 triangles of an axis-aligned box."""
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
             (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v[np.array(faces)]


def floor_tris(w, h, z=0.0):
    return np.array([[[0, 0, z], [w, 0, z], [w, h, z]], [[0, 0, z], [w, h, z], [0, h, z]]], float)


def wall_tris(x, y0, y1, height=2.5):
    """A vertical wall (zero thickness) at x, from y0 to y1."""
    return np.array([[[x, y0, 0], [x, y1, 0], [x, y1, height]], [[x, y0, 0], [x, y1, height], [x, y0, height]]], float)


@pytest.mark.parametrize("heading", [0.0, 0.7, -2.0, np.pi])
def test_camera_sits_on_the_car_mount_and_looks_along_the_heading(heading):
    loc, eul = car_camera_pose(1.0, 2.0, heading, floor_z=0.3)
    assert loc == pytest.approx([1 + CAMERA_FORWARD * np.cos(heading), 2 + CAMERA_FORWARD * np.sin(heading),
                                 0.3 + CAMERA_HEIGHT])
    R = euler_xyz_matrix(eul)
    assert R @ [0, 0, -1] == pytest.approx([np.cos(heading), np.sin(heading), 0], abs=1e-12)  # looks along heading
    assert R @ [0, 1, 0] == pytest.approx([0, 0, 1], abs=1e-12)  # level: image up = world up
    assert CAMERA_FORWARD == CameraParams().mount_forward and CAMERA_HEIGHT == CameraParams().mount_height


def test_clip_to_slab_keeps_only_the_part_in_the_height_range():
    tri = np.array([[0, 0, 0.0], [1, 0, 0.0], [0, 0, 1.0]])
    poly = clip_to_slab(tri, 0.02, 0.15)
    assert len(poly) == 4 and poly[:, 2].min() == pytest.approx(0.02) and poly[:, 2].max() == pytest.approx(0.15)
    assert len(clip_to_slab(tri + [0, 0, 2.0], 0.02, 0.15)) == 0


def test_slab_marks_legs_and_walls_but_not_rugs_or_table_tops():
    g = Grid(0.0, 0.0, 80, 60, 0.05)  # 4 x 3 m
    tris = np.concatenate([
        floor_tris(4, 3),
        box_tris(1.0, 2.0, 1.0, 2.0, 0.0, 0.01),  # a rug: below the slab
        box_tris(2.5, 3.5, 0.5, 1.5, 0.70, 0.75),  # a table top: above the slab
        box_tris(2.5, 2.55, 0.5, 0.55, 0.0, 0.70),  # one table leg: inside
        wall_tris(3.9, 0.0, 3.0),  # a zero-thickness wall
    ])
    occ = slab_occupancy(tris, g, 0.02, 0.15)
    assert not occ[g.cell([1.5, 1.5])[0], g.cell([1.5, 1.5])[1]]  # rug
    assert not occ[tuple(g.cell([3.0, 1.0]))]  # under the table top
    assert occ[tuple(g.cell([2.52, 0.52]))]  # the leg
    assert occ[tuple(g.cell([3.9, 2.0]))]  # the wall
    assert occ.sum() < 0.05 * occ.size


def test_floor_height_inside_mask_and_poses_stay_clear():
    tris = np.concatenate([floor_tris(4, 3, z=0.2), floor_tris(4, 3, z=2.7),  # floor + ceiling
                           box_tris(1.8, 2.2, 1.3, 1.7, 0.2, 0.6),  # a box in the middle
                           box_tris(0.5, 0.9, 0.5, 0.9, 0.2, 1.0)])  # a cabinet with a large top
    z = estimate_floor_z(tris)
    assert z == pytest.approx(0.2)
    g = Grid.around([0, 0], [4, 3], 0.05)
    inside = floor_mask(tris, g, z)
    assert inside[tuple(g.cell([3, 2]))] and not inside[tuple(g.cell([-0.1, 1]))]
    occ = slab_occupancy(tris, g, z + 0.02, z + 0.15)
    free = drivable(occ, inside, g, clearance_m=0.25)
    poses = pick_poses(free, g, 4)
    assert poses.shape == (4, 3)
    for x, y, _ in poses:
        assert not (1.55 <= x <= 2.45 and 1.05 <= y <= 1.95)  # >= 0.25 m from the box
        assert 0.25 <= x <= 3.75 and 0.25 <= y <= 2.75  # >= 0.25 m from the room's edge
