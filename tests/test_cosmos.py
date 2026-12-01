import numpy as np

from sandbox.dynamics.cosmos_actions import (
    AV_TRANSLATION_SCALE,
    av_actions_to_poses,
    camera_poses,
    pad_chunk,
    poses_to_av_actions,
    states_to_av_actions,
)
from sandbox.env.car import CarParams, rollout_states

# Last row of NVIDIA's sample av_traj_left.json (cosmos-framework, cosmos3-inference-action assets):
# forward (+z), drifting left (-x), right axis rotating toward forward (col0.z > 0).
NVIDIA_LEFT_ROW = np.array([-0.1053, -0.0122, 1.1529, 0.9995, -0.0025, 0.0327, 0.0026, 1.0, -0.0026])


def drive(steer, throttle=0.6, steps=40, start=(1.0, 1.0, 0.3, 0.0, 0.0)):
    p = CarParams()
    acts = np.tile([steer, throttle], (1, steps, 1))
    return np.array(start), rollout_states(np.array(start), acts, p)[0]


def test_camera_pose_is_a_rigid_opencv_frame():
    T = camera_poses(np.array([1.0, 2.0, 0.7, 0.0, 0.0]))
    R = T[:3, :3]
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)
    np.testing.assert_allclose(R[:, 2], [np.cos(0.7), np.sin(0.7), 0])  # camera z = car forward
    np.testing.assert_allclose(R[:, 1], [0, 0, -1])  # camera y = down


def test_straight_left_right_match_nvidia_conventions():
    s0, fwd = drive(0.0)
    a = states_to_av_actions(s0, fwd, world_scale=1.0)
    assert a.shape == (20, 9)  # 40 sim steps at 20 Hz -> 20 rows at 10 fps
    assert (a[5:, 2] > 0).all() and np.abs(a[5:, 0]).max() < 1e-9  # straight ahead: +z only
    _, left = drive(1.0)
    row = states_to_av_actions(s0, left, world_scale=1.0)[-1]
    assert np.all(np.sign(row[[0, 2, 5]]) == np.sign(NVIDIA_LEFT_ROW[[0, 2, 5]]))  # same signs as NVIDIA's left
    _, right = drive(-1.0)
    row = states_to_av_actions(s0, right, world_scale=1.0)[-1]
    assert row[0] > 0 and row[5] < 0


def test_round_trip_and_scale():
    s0, traj = drive(0.7, steps=60)
    a1 = states_to_av_actions(s0, traj, world_scale=1.0)
    a10 = states_to_av_actions(s0, traj, world_scale=10.0)
    np.testing.assert_allclose(a10[:, :3], 10 * a1[:, :3])  # world scale only stretches translation
    np.testing.assert_allclose(a10[:, 3:], a1[:, 3:])
    poses = camera_poses(np.concatenate([s0[None], traj[1::2]]))
    back = av_actions_to_poses(poses_to_av_actions(poses), first=poses[0])
    np.testing.assert_allclose(back, poses, atol=1e-9)
    # metres per frame: 1.35 x the camera's actual displacement
    step = np.linalg.norm(poses[1:, :3, 3] - poses[:-1, :3, 3], axis=1)
    np.testing.assert_allclose(np.linalg.norm(a1[:, :3], axis=1), AV_TRANSLATION_SCALE * step, rtol=1e-9)


def test_pad_chunk_holds_still():
    a = np.random.default_rng(0).normal(size=(3, 10, 9))
    p = pad_chunk(a)
    assert p.shape == (3, 12, 9)
    poses = av_actions_to_poses(p[0])
    np.testing.assert_allclose(poses[-1], poses[-3], atol=1e-9)  # the two padded rows don't move


def test_cosmos_dynamics_with_sim_render_backend_matches_true_path():
    """End to end: commands -> path -> AV actions -> decoded path -> rendered frames == frames of the true path."""
    from sandbox.dynamics.base import Observation
    from sandbox.dynamics.cosmos import CosmosDynamics, SimRenderBackend
    from sandbox.env.camera import Camera, CameraParams
    from sandbox.env.car import CarState
    from sandbox.env.room import load_room

    room, cam = load_room("corridor"), CameraParams(width=96, height=64)
    s0 = np.array([1.0, 0.8, 0.0, 0.5, 0.0])
    camera = Camera(room, cam)
    obs = Observation(state=CarState.from_array(s0), image=camera.render(s0), t=0.0)
    acts = np.stack([np.tile([0.0, 0.6], (16, 1)), np.tile([0.8, 0.6], (16, 1))])
    model = CosmosDynamics(SimRenderBackend(room, cam), cam=cam)
    r = model.predict(obs, acts)
    assert r.states.shape == (2, 16, 5) and r.frames.shape == (2, 8, 64, 96, 3)
    for n in range(2):
        for j, step in enumerate(r.extras["frame_steps"]):
            truth = camera.render(r.states[n, step])
            assert np.abs(truth.astype(int) - r.frames[n, j]).mean() < 1.0
    assert not np.array_equal(r.frames[0, -1], r.frames[1, -1])  # turning changes what it sees


def test_frames_to_uint8_handles_diffusers_outputs():
    from PIL import Image

    from sandbox.dynamics.cosmos import frames_to_uint8

    pil = [Image.new("RGB", (8, 4), (10, 20, 30))] * 3  # output_type="pil" (the default)
    assert frames_to_uint8(pil).shape == (3, 4, 8, 3) and frames_to_uint8(pil)[0, 0, 0, 2] == 30
    arr = np.full((1, 3, 4, 8, 3), 0.5)  # output_type="np", batched, floats in [0, 1]
    out = frames_to_uint8(arr)
    assert out.shape == (3, 4, 8, 3) and out.dtype == np.uint8 and out[0, 0, 0, 0] == 128


def test_probe_collision_source_and_replan_every():
    """Scorer can take collisions from a video model's probe clearance; Agent can follow a plan for K steps."""
    from sandbox.dynamics.base import Rollout
    from sandbox.dynamics.bicycle import BicycleDynamics
    from sandbox.env.rc_env import RCCarEnv
    from sandbox.planner.runner import Agent
    from sandbox.planner.scorer import Scorer, ScoreWeights

    env = RCCarEnv("corridor", use_camera=False)
    env.reset(seed=0)
    s0 = env.car.state.to_array()
    states = rollout_states(s0, np.zeros((2, 8, 2)), env.car_params)
    extras = dict(clearance=np.array([[0.3, 0.3, 0.3, 0.3], [0.3, 0.3, 0.01, 0.3]]), frame_steps=np.array([1, 3, 5, 7]))
    roll = Rollout(states=states, frames=None, extras=extras)
    sc = Scorer(env.room, env.car_params, ScoreWeights(collision_source="probe")).score(roll, np.zeros((2, 8, 2)), env.goal)
    assert list(sc.collides) == [False, True] and sc.first_collision[1] == 5
    sc_map = Scorer(env.room, env.car_params).score(roll, np.zeros((2, 8, 2)), env.goal)
    assert not sc_map.collides.any()  # the default ignores the probe

    agent = Agent(env, BicycleDynamics(env.car_params), replan_every=5, rng=np.random.default_rng(0))
    agent.reset()
    planned = [agent.act(env, env.goal)[1] is not None for _ in range(11)]
    env.step(np.zeros(2))
    assert planned == [True, False, False, False, False, True, False, False, False, False, True]
