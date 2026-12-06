"""EXPERIMENTS #13 step 2: a Room from a realistic room's floor plan, and pose-file chunking."""

import numpy as np
import pytest

from sandbox.env.car import CarParams, CarState
from sandbox.env.room import free_space_grid, sample_start_goal
from sandbox.render.batch import chunk_bounds, nearest_pose, pose_grid
from sandbox.render.floorplan_room import merge_rectangles, room_from_grid


def synthetic(res=0.05):
    """A 4 x 3 m room (outside = 0.25 m border of blocked cells), a 0.5 x 0.5 m table in the middle, a cabinet against
    the east wall."""
    nx, ny = int(4.5 / res), int(3.5 / res)
    blocked = np.zeros((nx, ny), bool)
    b = int(0.25 / res)
    blocked[:b], blocked[-b:], blocked[:, :b], blocked[:, -b:] = True, True, True, True
    i0, j0 = int(2.0 / res), int(1.5 / res)
    blocked[i0:i0 + 10, j0:j0 + 10] = True  # table: x 2.0-2.5, y 1.5-2.0
    blocked[-b - 8:-b, int(1.0 / res):int(2.0 / res)] = True  # cabinet touching the east wall
    return blocked


def test_merge_rectangles_covers_exactly_the_mask():
    rng = np.random.default_rng(0)
    m = rng.random((30, 20)) < 0.4
    cover = np.zeros(m.shape, int)
    for i0, j0, i1, j1 in merge_rectangles(m):
        cover[i0:i1, j0:j1] += 1
    assert (cover == m).all()  # every True cell exactly once, no False cell
    assert len(merge_rectangles(np.ones((10, 7), bool))) == 1


def test_sdf_matches_the_grid_and_the_boxes():
    res = 0.05
    blocked = synthetic(res)
    room = room_from_grid(blocked, res)
    assert room.size == pytest.approx((blocked.shape[0] * res, blocked.shape[1] * res))
    assert room.sdf(np.array([2.25, 1.75])) < 0  # inside the table
    assert room.sdf(np.array([2.25, 1.0])) == pytest.approx(0.5, abs=res)  # 0.5 m south of the table
    assert room.sdf(np.array([1.0, 1.0])) == pytest.approx(0.75, abs=res)  # 0.75 m from the west wall
    assert room.sdf(np.array([-1.0, 1.0])) < -0.9  # beyond the grid: deep in the wall
    pts = np.random.default_rng(1).uniform([0.3, 0.3], [4.2, 3.2], (500, 2))
    box_sdf = room.sdf_per_solid(pts).min(-1)  # the min over the merged boxes (Room's own sdf)
    assert np.abs(room.sdf(pts) - box_sdf).max() < res  # agree to within a cell


def test_collisions_objects_and_walls_from_the_grid():
    res = 0.05
    room = room_from_grid(synthetic(res), res)
    car = CarParams()
    names = {o.name.split("_")[0] for o in room.named_objects}
    assert names == {"furniture"}  # the table is an object; the cabinet touches the wall, so it's wall
    assert len({o.name.split("_")[1] for o in room.named_objects}) == 1
    assert room.collides(CarState(2.0, 1.75, 0.0), car)  # driving into the table
    assert not room.collides(CarState(1.0, 1.0, 0.0), car)
    assert room.collides(CarState(0.3, 1.5, np.pi), car)  # backed into the west wall


def test_start_goal_sampling_and_free_space_work_unchanged():
    res = 0.05
    room = room_from_grid(synthetic(res), res)
    free, xs, ys = free_space_grid(room, 0.2)
    assert free.any() and not free[int(2.25 / 0.05), int(1.75 / 0.05)]
    ss = sample_start_goal(room, np.random.default_rng(0), CarParams())
    assert ss is not None
    (sx, sy, _), (gx, gy) = ss
    assert room.sdf(np.array([sx, sy])) > 0.1 and room.sdf(np.array([gx, gy])) > 0.1


def test_to_world_adds_the_offset():
    room = room_from_grid(synthetic(), 0.05, world_offset=(-1.5, 2.0), floor_z=0.3)
    w = room.to_world(np.array([[1.0, 1.0, 0.5, 0.2, 0.0]]))
    assert w[0] == pytest.approx([-0.5, 3.0, 0.5])


@pytest.mark.parametrize("n,chunks", [(10, 3), (7, 7), (100, 8), (5, 8)])
def test_chunks_cover_every_pose_once(n, chunks):
    seen = []
    for k in range(chunks):
        lo, hi = chunk_bounds(n, chunks, k)
        assert 0 <= lo <= hi <= n
        seen += list(range(lo, hi))
    assert seen == list(range(n))
    sizes = [np.subtract(*chunk_bounds(n, chunks, k)[::-1]) for k in range(chunks)]
    assert max(sizes) - min(sizes) <= 1
    with pytest.raises(ValueError):
        chunk_bounds(n, chunks, chunks)


def test_pose_grid_and_nearest_pose():
    room = room_from_grid(synthetic(), 0.05)
    xs, ys, hs, ok = pose_grid(room, 0.10, 15.0)
    assert ok.shape == (len(xs), len(ys), 24) and 0 < ok.mean() < 1
    i, j = int(2.25 / 0.10), int(1.75 / 0.10)
    assert not ok[i, j].any()  # every heading at the table's center collides
    assert ok[int(1.0 / 0.1), int(1.0 / 0.1)].all()  # open floor: every heading free
    assert nearest_pose(xs, ys, hs, (1.02, 0.98, np.radians(355))) == (10, 9, 0)  # 355 deg wraps to the 0 deg bin
    assert nearest_pose(xs, ys, hs, (-5.0, 99.0, np.radians(-90))) == (0, len(ys) - 1, 18)  # clamped; -90 = 270 deg


def test_goal_object_is_a_named_solid_on_the_real_object():
    from sandbox.env.car import CarParams
    from sandbox.goals.geometry import goal_distance
    from sandbox.goals.schema import Goal
    from sandbox.render.floorplan_room import add_goal_object

    base = room_from_grid(synthetic(), 0.05, world_offset=(-1.0, 2.0))
    # the table (room frame x 2.0-2.5, y 1.5-2.0) named as the goal, given in scene coordinates
    room = add_goal_object(base, "goal_table", (1.0, 3.5), (1.5, 4.0))
    o = room.object("goal_table")
    assert o.center == pytest.approx((2.25, 1.75)) and not o.is_wall
    assert (room.blocked == base.blocked).all()  # the referee's grid is unchanged
    s_far = np.array([0.8, 1.75, 0.0, 0.0, 0.0])
    s_near = np.array([1.5, 1.75, 0.0, 0.0, 0.0])
    g = Goal("goal_table", relation="near", tolerance_m=0.3)
    car = CarParams()
    assert goal_distance(s_near, g, room, car) < goal_distance(s_far, g, room, car)


def test_prerendered_camera_returns_the_nearest_rendered_frame(tmp_path):
    from PIL import Image

    from sandbox.render.batch import frame_name
    from sandbox.render.prerendered import PrerenderedCamera

    room = room_from_grid(synthetic(), 0.05)
    xs, ys, hs, ok = pose_grid(room, 0.25, 90.0)
    index = np.full(ok.shape, -1, np.int32)
    ijk = np.argwhere(ok)
    index[tuple(ijk.T)] = np.arange(len(ijk))
    (tmp_path / "frames").mkdir()
    for f in range(len(ijk)):  # frame f is a solid image whose red channel encodes f
        Image.fromarray(np.full((4, 6, 3), [f % 256, f // 256, 7], np.uint8)).save(tmp_path / "frames" / frame_name(f))
    np.savez(tmp_path / "grid_index.npz", xs=xs, ys=ys, hs=hs, index=index)
    cam = PrerenderedCamera(tmp_path)
    i, j, k = ijk[5]
    img = cam.render(np.array([xs[i] + 0.05, ys[j] - 0.05, hs[k] + 0.2, 0, 0]))  # near grid pose (i, j, k)
    assert img[0, 0, 0] == 5 and cam.misses == 0
    table = np.array([2.25, 1.75, 0.0, 0, 0])  # inside the table: never rendered -> a nearby rendered pose
    f = cam.lookup(table)
    assert f >= 0 and cam.misses == 1
    fi, fj, _ = ijk[f]
    assert abs(xs[fi] - 2.25) < 1.0 and abs(ys[fj] - 1.75) < 1.0


def test_camera_only_runs_in_a_prerendered_room_dir(tmp_path):
    """camera_only.py --room-dir end to end on a synthetic room: floor plan + goal.json + a coarse prerendered grid."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    from PIL import Image

    from sandbox.render.batch import frame_name

    res = 0.05
    blocked = synthetic(res)
    nx, ny = blocked.shape
    cam = tmp_path / "camera"
    cam.mkdir()
    np.savez(cam / "floorplan.npz", occupied=blocked, inside=np.ones_like(blocked), free=~blocked,
             poses=np.zeros((0, 3)), grid=np.array([0.0, 0.0, nx, ny, res]), floor_z=0.0)
    room = room_from_grid(blocked, res)
    xs, ys, hs, ok = pose_grid(room, 0.25, 45.0)
    index = np.full(ok.shape, -1, np.int32)
    ijk = np.argwhere(ok)
    index[tuple(ijk.T)] = np.arange(len(ijk))
    (tmp_path / "grid" / "frames").mkdir(parents=True)
    np.savez(tmp_path / "grid" / "grid_index.npz", xs=xs, ys=ys, hs=hs, index=index)
    img = Image.fromarray(np.full((480, 832, 3), 120, np.uint8))
    for f in range(len(ijk)):
        img.save(tmp_path / "grid" / "frames" / frame_name(f))
    (tmp_path / "goal.json").write_text(json.dumps(dict(name="goal_table", query="table", slab_min_xy=[2.0, 1.5],
                                                        slab_max_xy=[2.5, 2.0], start=[0.8, 0.8, 0.5])))
    repo = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "scripts/camera_only.py", "--room-dir", str(tmp_path), "--conditions",
                        "map_oracle", "camera_reactive", "--seconds", "3", "--out", str(tmp_path / "out")],
                       cwd=repo, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    rows = json.loads((tmp_path / "out" / "results.json").read_text())
    assert [x["condition"] for x in rows] == ["map_oracle", "camera_reactive"]
    assert all(x["room"] == tmp_path.name for x in rows)
