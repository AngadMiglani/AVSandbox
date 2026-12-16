"""360 deg rig, occupancy world model, real scans and Cosmos with past frames (EXPERIMENTS #20-#22)."""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from sandbox.dynamics.base import Observation
from sandbox.dynamics.surround import SurroundDynamics
from sandbox.env.car import CarParams
from sandbox.env.room import load_room
from sandbox.perception.surround import RAY_ANGLE, SCAN_RANGE, Scan, exact_ranges, hit_points
from sandbox.worldmodel.occupancy import FUTURE, N, cell, rasterize


def test_scan_points_lie_on_surfaces():
    room = load_room("living_room")
    s = room.start.copy() if isinstance(room.start, np.ndarray) else np.array([*room.start, 0, 0], float)[:5]
    s[2] = 0.7
    pts = hit_points(Scan(0.0, s, exact_ranges(room, s)))
    assert len(pts) > 100
    assert np.abs(room.sdf(pts)).max() < 0.02


def test_rasterize_marks_hits_and_free_and_skips_missing_rays():
    r = np.full(len(RAY_ANGLE), 2.0)
    r[:64] = 0.0  # the front camera has no reading
    s = np.zeros(5)
    hit, free = rasterize(r, s, s)
    i, j = cell(np.array([0.13, 1.5]))  # 1.4 m to the left: seen empty
    assert free[i, j] and not hit[i, j]
    i, j = cell(np.array([1.5, 0.0]))  # straight ahead: no reading, so neither
    assert not free[i, j] and not hit[i, j]
    assert hit.sum() > 50


class _Forecast:
    """A block 1 m ahead now that will be gone (or will have arrived) at each future time."""

    threshold = 0.5

    def __init__(self, occupied_at):
        self.p = np.zeros((len(FUTURE), N, N))
        i, j = cell(np.array([1.2, 0.0]))
        for k in occupied_at:
            self.p[k, i - 2:i + 3, j - 4:j + 5] = 1.0

    def __call__(self, x):
        return self.p


@pytest.mark.parametrize("occupied_at,blocked", [((), False), (range(len(FUTURE)), True), ((0, 1), False)])
def test_learned_forecast_drives_the_clearance(occupied_at, blocked):
    """Driving straight at 1 m/s takes the car through the block's place after ~0.7 s: only a block that is there THEN counts."""
    s = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
    obs = types.SimpleNamespace(state=None, scans=[Scan(0.0, s, np.full(len(RAY_ANGLE), SCAN_RANGE))])
    path = types.SimpleNamespace(predict=lambda o, a: types.SimpleNamespace(
        states=np.stack([s + [0.05 * (k + 1), 0, 0, 0, 0] for k in range(40)])[None]))
    model = SurroundDynamics("learned", _Forecast(occupied_at), CarParams(), path_model=path)
    clear = model.predict(obs, np.zeros((1, 40, 2))).extras["clearance"]
    assert (clear.min() < 0.05) == blocked


def test_observation_has_scans_default_none():
    assert Observation.__dataclass_fields__["scans"].default is None


def test_depth_to_scan_recovers_wall_and_box():
    """A tilted, turned camera 1.3 m above a floor; a wall 3 m ahead and a person-sized box 2 m ahead, left."""
    from sandbox.data.egowalk import K
    from sandbox.worldmodel.real_scans import ANGLES, depth_to_scan

    H, pitch, yaw = 1.3, np.radians(8), 0.7
    f = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
    r = np.array([np.sin(yaw), -np.cos(yaw), 0])
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = r, np.cross(f, r), f
    v, u = np.mgrid[0:600, 0:960]
    w = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones(u.shape)], -1) @ T[:3, :3].T
    fwd = w[..., 0] * np.cos(yaw) + w[..., 1] * np.sin(yaw)
    left = -w[..., 0] * np.sin(yaw) + w[..., 1] * np.cos(yaw)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.minimum(np.where(w[..., 2] < 0, -H / w[..., 2], np.inf), np.where(fwd > 0, 3 / fwd, np.inf))
        t = np.where(fwd > 0, 2 / fwd, np.inf)
        box = (left * t > 0.5) & (left * t < 1.0) & (w[..., 2] * t + H < 1.7) & (t < z)
    z = np.where(box, t, z)
    s = depth_to_scan(np.where(z < 15, z, 0).astype(np.float32), T, H)
    x, y = s * np.cos(ANGLES), s * np.sin(ANGLES)
    on_box = (y / x > 0.28) & (y / x < 0.47)
    assert np.abs(x[on_box] - 2).max() < 0.05
    assert np.abs(x[y / x < 0.2] - 3).max() < 0.06


def test_cosmos_history_must_fill_whole_latents():
    """BUGS #22: past frames come in 1, 5, 9, ...; anything else would silently mix given and imagined frames."""
    from sandbox.dynamics.cosmos import DiffusersBackend

    with pytest.raises(ValueError, match="4 n"):
        DiffusersBackend().generate(np.zeros((8, 4, 4, 3), np.uint8), np.zeros((28, 9)))


def test_allow_history_gives_the_model_all_past_frames(tmp_path, monkeypatch):
    """BUGS #22: the pipeline's hard-coded "only latent 0 is given" must follow pipe.history_latents."""
    from sandbox.dynamics.cosmos import allow_history

    src = '''
class Pipe:
    def prepare_latents(self, action):
        if action is not None:
            if True:
                vision_condition_frames = [0]
                action_condition_frames = list(range(action.chunk_size))
        return vision_condition_frames, action_condition_frames
'''
    (tmp_path / "fake_pipe.py").write_text(src)
    monkeypatch.syspath_prepend(str(tmp_path))
    from fake_pipe import Pipe

    allow_history(Pipe)
    p, a = Pipe(), types.SimpleNamespace(chunk_size=4)
    assert p.prepare_latents(a) == ([0], [0, 1, 2, 3])
    p.history_latents = 3
    assert p.prepare_latents(a)[0] == [0, 1, 2]


def test_training_shows_past_frames(tmp_path, monkeypatch):
    """BUGS #22: with HISTORY weights the training samples give 1, 2 or 3 clean latents; without, NVIDIA's single one."""
    pytest.importorskip("torch")
    fake = lambda **kw: types.SimpleNamespace(**kw)  # noqa: E731

    class SFT:
        def __init__(self, dataset, transform, resolution):
            self._dataset, self._t = dataset, transform

        def __getitem__(self, i):
            return dict(self._dataset[i], sequence_plan=fake(condition_frame_indexes_vision=[0]))

    base = "cosmos_framework.data.generator.action"
    mods = {f"{base}.datasets.action_sft_dataset": dict(ActionSFTDataset=SFT, ActionIterableShuffleDataset=lambda d, seed: d),
            f"{base}.utils.domain_utils": dict(get_domain_id=lambda n: 0),
            f"{base}.utils.transforms": dict(ActionTransformPipeline=lambda **kw: None)}
    for name, attrs in mods.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
    spec = importlib.util.spec_from_file_location("avc", Path(__file__).parents[1] / "cosmos_ft/av_clip_dataset.py")
    avc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(avc)

    np.savez(tmp_path / "clip_0.npz", video=np.arange(61)[:, None, None, None] * np.ones((1, 2, 2, 3), np.uint8),
             action=np.zeros((60, 9)))
    (tmp_path / "w.json").write_text('{"clip_0.npz": [12]}')
    kw = dict(root=str(tmp_path), chunk_length=28)
    plain = avc.get_action_av_clip_sft_dataset(**kw)
    assert plain[0]["sequence_plan"].condition_frame_indexes_vision == [0]
    d = avc.get_action_av_clip_sft_dataset(**kw, windows=str(tmp_path / "w.json"), history="0.2,0.3,0.5")
    assert int(d[0]["video"][0, 0, 0, 0]) == 12 and d[0]["video"].shape[1] == 29
    seen = {tuple(d[0]["sequence_plan"].condition_frame_indexes_vision) for _ in range(60)}
    assert seen == {(0,), (0, 1), (0, 1, 2)}


def _replay_file(path):
    """A 12 x 3 m hall (half size), one person crossing it, seen from t = 1 to 5 s."""
    blocked = np.ones((240, 60), bool)
    blocked[4:-4, 4:-4] = False
    t = np.arange(1, 5, 0.2)
    np.savez(path, blocked=blocked, res=0.05, start=[1.0, 1.5, 0, 0, 0], goal=[8.0, 1.5], track_t=t,
             track_xy=np.stack([np.full(len(t), 4.0), 0.4 + 0.5 * (t - 1)], 1), track_range=[[0, len(t)]])


def test_replayed_person_walks_their_recorded_path_then_leaves(tmp_path):
    from sandbox.env.replay_room import load_replay

    _replay_file(tmp_path / "replay_x.npz")
    room = load_replay(tmp_path / "replay_x.npz")
    m = room.movers[0]
    assert np.allclose(m.center(3.0), [4.0, 1.4], atol=1e-6)
    assert np.allclose(m.center(5.8), [4.0, 2.8], atol=1e-6)  # out of view: straight on
    assert m.center(8.0)[0] < 0  # ... then gone
    room.set_time(3.0)
    assert room.sdf(np.array([[4.0, 1.4]]))[0] < 0 < room.sdf(np.array([[6.0, 1.5]]))[0]


def test_replay_run_reaches_the_goal(tmp_path):
    import subprocess

    _replay_file(tmp_path / "replay_x.npz")
    subprocess.run([sys.executable, "scripts/egowalk_replay.py", "run", "--tasks", str(tmp_path), "--condition", "oracle",
                    "--out", str(tmp_path / "out")], check=True, cwd=Path(__file__).parents[1])
    import json

    r = json.loads((tmp_path / "out/results.json").read_text())[0]
    assert r["success"], r


def test_commands_are_parsed_or_refused():
    from sandbox.goals.command import parse

    steps = parse("Go to the red backpack, wait 3 seconds, then come back")
    assert [(s.kind, s.what, s.amount) for s in steps] == [("find", "red backpack", 0), ("wait", "", 3), ("return", "", 0)]
    assert parse("follow the man in black")[0].what == "man in black"
    with pytest.raises(ValueError, match="sandwich"):
        parse("go to the door then make me a sandwich")


def test_people_score_truth_still_and_constant_velocity():
    """A person walking sideways at 1 m/s, camera walking forward: the real boxes score 1, "still" 0, constant velocity 1."""
    sys.path.insert(0, str(Path(__file__).parents[1]))
    from sandbox.data.egowalk import K_COSMOS, project
    from scripts.egowalk_eval import FRAMES, NOW, score_case, summarize

    poses = np.repeat(np.eye(4)[None], FRAMES, 0)
    poses[:, :3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])  # looking along world +x, z up
    poses[:, 0, 3] = 0.1 * np.arange(FRAMES)
    pos = np.stack([np.full(FRAMES, 6.0), 1.5 - 0.2 * (np.arange(FRAMES) - NOW) * 0.5, np.zeros(FRAMES)], 1)
    uv, z = zip(*[project(T, p, K_COSMOS) for T, p in zip(poses, pos)])
    uv, h = np.array(uv), 1.7 * K_COSMOS[0] / np.array(z)
    box = np.stack([uv[:, 0] - h / 6, uv[:, 1] - h / 2, uv[:, 0] + h / 6, uv[:, 1] + h / 2], 1)
    rows = score_case(dict(poses=poses, box=box[None], pos=pos[None]), {"real": range(NOW + 1, FRAMES)},
                      lambda frames: [box[k][None] for k in frames])
    res = summarize({"a": rows}, 0.4)["1-2 s"]
    assert res["real"]["follows"] == res["constant velocity"]["follows"] == 1 and res["still"]["follows"] == 0
    assert res["real"]["error_m"] < 0.02


def test_car_carries_out_a_typed_command():
    """Drive to the backpack, wait, come back, in a static task room; nothing but the command is given."""
    import subprocess

    r = subprocess.run([sys.executable, "scripts/run_command.py", "go to the red backpack, wait 1 second, then come back",
                        "--room", "task_100003", "--condition", "surround_now", "--scan", "exact"],
                       cwd=Path(__file__).parents[1], capture_output=True, text=True)
    assert r.returncode == 0 and "waiting 1 s" in r.stdout and "done in" in r.stdout, r.stdout + r.stderr[-2000:]
    assert float(r.stdout.split("; ")[1].split(" m")[0]) < 0.4


def test_physics_forecast_finds_the_moving_ball_only():
    """A ball rolling at 0.5 m/s past a car that itself drives: only the ball's points get a speed, and the right one."""
    from sandbox.dynamics.surround import cluster_velocities
    from sandbox.env.movers import DynamicRoom, Mover

    base = load_room("corridor")
    c = np.asarray(base.start[:2]) + [1.2, 0.0]
    room = DynamicRoom(base.name, base.size, base.walls, [], base.start, base.goal, base.wall_height,
                       [Mover("mover_0", tuple(c), tuple(c + [2.0, 0.0]), 0.12, 0.5)])
    scans = []
    for k in range(11):
        room.set_time(0.05 * k)
        s = np.array([base.start[0] + 0.02 * k, base.start[1], 0.0, 0.4, 0.0])
        scans.append(Scan(0.05 * k, s, exact_ranges(room, s)))
    ball = [v for p, v in cluster_velocities(scans) if np.linalg.norm(p.mean(0) - room.movers[0].center(0.5)) < 0.2]
    rest = [v for p, v in cluster_velocities(scans) if np.linalg.norm(p.mean(0) - room.movers[0].center(0.5)) >= 0.2]
    assert np.allclose(ball[0], [0.5, 0.0], atol=0.08)
    assert np.abs(rest).max() < 0.05


def test_photo_like_distance_errors_have_the_asked_size_and_drift_slowly():
    from types import SimpleNamespace

    from sandbox.perception.surround import SurroundSensor
    from sandbox.worldmodel.train_occ import photo_errors

    s = SurroundSensor.__new__(SurroundSensor)
    s.env, s.rng, s._waves, s._waves_t = SimpleNamespace(t=0.0), np.random.default_rng(0), None, 0.0
    g = []
    for k in range(2000):
        s.env.t = 0.1 * k
        g.append(s._drift())
    g = np.array(g)
    assert abs(g.std() - 1) < 0.1
    assert np.mean(g[1:] * g[:-1]) > 0.7  # the next scan is wrong in the same way
    assert abs(np.mean(g[20:] * g[:-20])) < 0.15  # 2 s later it is not
    scans = np.tile([1.0, 2.0, 4.0, 0.0], (9, 1))  # two surfaces, nothing in range, no reading
    out = photo_errors(scans, np.linspace(0, 3, 4), 0.1, 0.25, np.random.default_rng(0))
    assert (out[:, 2:] == scans[:, 2:]).all() and (out[:, :2] != scans[:, :2]).all()
