"""Moving obstacles (EXPERIMENTS #17)."""

import numpy as np

from sandbox.dynamics.cosmos import COSMOS_CAMERA, SimRenderBackend
from sandbox.env.car import CarParams, CarState
from sandbox.env.movers import DynamicRoom, Mover, add_crossing_movers
from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import Room


def corridor_with_ball(**kw):
    m = Mover("mover_0", (2.0, 0.3), (2.0, 1.7), radius=0.12, speed=0.5, **kw)
    return DynamicRoom("test", (4.0, 2.0), [], [], (0.5, 1.0, 0.0), None, 0.6, [m])


def test_ball_goes_back_and_forth_along_its_track():
    m = Mover("mover_0", (0.0, 0.0), (1.0, 0.0), speed=0.5)
    assert np.allclose(m.center(0.0), [0, 0]) and np.allclose(m.center(2.0), [1, 0])
    assert np.allclose(m.center(3.0), [0.5, 0]) and np.allclose(m.center(4.0), [0, 0])
    assert np.allclose(Mover("m", (0, 0), (1, 0), speed=0.5, phase=0.5).center(0.0), [1, 0])


def test_room_sees_the_ball_where_it_is_now_and_snapshots_dont_change_it():
    room = corridor_with_ball()
    assert room.sdf(np.array([[2.0, 0.3]]))[0] < 0  # at t = 0 the ball is at the bottom end
    snap = room.at(2.8)  # 1.4 m later: the top end
    assert snap.sdf(np.array([[2.0, 1.7]]))[0] < 0 and snap.sdf(np.array([[2.0, 0.3]]))[0] > 0
    assert room.t == 0.0 and room.sdf(np.array([[2.0, 0.3]]))[0] < 0
    room.set_time(1.4)
    assert room.sdf(np.array([[2.0, 1.0]]))[0] < 0 and room.sdf(np.array([[2.0, 0.3]]))[0] > 0
    assert isinstance(snap, Room) and not isinstance(snap, DynamicRoom)


def test_a_ball_hits_a_stopped_car_in_its_path():
    car = CarParams()
    room = corridor_with_ball()
    room.start = (2.0 - 0.1, 1.0, 0.0)  # parked across the track, 0.7 m up from the ball
    env = RCCarEnv(room, car_params=car, camera_params=COSMOS_CAMERA, max_steps=200)
    env.reset(seed=0)
    for k in range(60):  # 3 s at 20 Hz; the ball needs ~1 s to arrive
        _, _, term, _, info = env.step(np.zeros(2))
        if info["collided"]:
            break
    assert info["collided"] and "mover_0" in info["collision_objects"]
    assert abs(env.last_hit_speed) < 0.05  # the car was standing still: a ball ran into it


def test_perfect_imagination_draws_the_ball_where_it_will_be():
    room = corridor_with_ball()
    backend = SimRenderBackend(room, COSMOS_CAMERA)
    s0 = np.array([0.6, 1.0, 0.0, 0.0, 0.0])
    from sandbox.env.camera import Camera

    first = Camera(room, COSMOS_CAMERA).render(CarState.from_array(s0))
    backend.state0, backend.t0 = s0, 0.0
    still = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0], (20, 1)).astype(float)  # no translation, identity rotation
    frames = backend.generate(first, still)  # standing still: only the ball moves
    later_static = Camera(room.at(0.0), COSMOS_CAMERA).render(CarState.from_array(s0))
    later_true = Camera(room.at(1.4), COSMOS_CAMERA).render(CarState.from_array(s0))
    k = 14  # 1.4 s at 10 fps
    assert np.abs(frames[k].astype(int) - later_true.astype(int)).mean() < np.abs(
        frames[k].astype(int) - later_static.astype(int)).mean()
    assert room.t == 0.0 and backend.camera.room is room  # the env's room is left as it was


def test_crossing_movers_cross_the_route_in_free_space():
    from scripts.camera_only import TARGET, object_task_room

    for seed in range(100000, 100010):
        task = object_task_room(seed)
        start, goal = np.array(task.start[:2]), np.array(task.object(TARGET).center)
        room = add_crossing_movers(task, np.random.default_rng(seed + 7), start, goal, n=2)
        assert isinstance(room, DynamicRoom) and len(room.movers) >= 1
        for m in room.movers:
            assert np.linalg.norm(m.center(0.0) - start) > 0.7
            pts = np.linspace(m.a, m.b, 20)
            static = Room(task.name, task.size, task.walls, task.objects)
            assert (static.sdf(pts) > m.radius).all()  # the track runs through free space


def test_perfect_imagination_draws_from_the_true_pose_when_the_car_plans_in_its_odometry_frame():
    """BUGS #20: the object-seeking car's state is in its own start frame; the oracle renderer drew the true room from
    those coordinates and imagined the view from the wrong place (task_100003: drove into the west wall at 2.9 s)."""
    from sandbox.env.camera import Camera
    from sandbox.env.room import load_room

    room = load_room("living_room")
    true = np.array([room.start[0], room.start[1], room.start[2], 0.3, 0.0])
    est = np.array([0.0, 0.0, 0.0, 0.3, 0.0])  # the same pose in the car's odometry frame
    first = Camera(room, COSMOS_CAMERA).render(CarState.from_array(true))
    fwd = np.tile([0.05, 0, 0, 1, 0, 0, 0, 1, 0], (20, 1)).astype(float)  # creep forward
    ref = SimRenderBackend(room, COSMOS_CAMERA)
    ref.state0 = true
    oracle = SimRenderBackend(room, COSMOS_CAMERA)
    oracle.state0, oracle.true_state = est, (lambda: true)
    assert np.array_equal(oracle.generate(first, fwd), ref.generate(first, fwd))
    naive = SimRenderBackend(room, COSMOS_CAMERA)
    naive.state0 = est
    assert not np.array_equal(naive.generate(first, fwd), ref.generate(first, fwd))  # the old behavior: wrong view


def test_training_clips_can_show_balls_rolling_across_the_route():
    from sandbox.data.clips import render_frames
    from sandbox.data.clips_v2 import make_clip_v2

    room = corridor_with_ball()
    states = np.tile([0.6, 1.0, 0.0, 0.0, 0.0], (41, 1))  # parked, looking at the track
    frames = render_frames(room, states, COSMOS_CAMERA, 0.05)
    assert len(frames) == 21 and np.abs(frames[0].astype(int) - frames[14].astype(int)).mean() > 0.5  # the ball moved
    plain = make_clip_v2(3, "crash", seconds=2.0)
    moving = make_clip_v2(3, "crash", seconds=2.0, movers=2)
    assert plain.frames.shape == moving.frames.shape and not np.array_equal(plain.frames, moving.frames)
    for idx in range(4):  # the expert source takes another code path (clips.make_clip); it crashed job 14127629
        assert make_clip_v2(idx, "expert", seconds=1.0, movers=2).frames.shape[0] == 11
