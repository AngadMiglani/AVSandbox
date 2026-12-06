"""Dataset v2 (EXPERIMENTS #12): mixed action sources in the v1 clip format."""

import numpy as np
import pytest

from sandbox.data.clips import Clip, make_clip
from sandbox.data.clips_v2 import (DEFAULT_MIX, SOURCES, _pick_episode, assign_sources, clip_stats, make_clip_v2,
                                   parse_mix, summarize)
from sandbox.dynamics.cosmos_actions import states_to_av_actions
from sandbox.env.camera import CameraParams
from sandbox.env.car import CarParams, car_discs

SMALL = CameraParams(width=64, height=40)


def test_v2_clips_have_the_v1_format_for_every_source():
    ref = make_clip(0, 2.0, cam=SMALL, base_seed=40000)
    for k, src in enumerate(SOURCES):
        c = make_clip_v2(k, src, seconds=2.0, cam=SMALL)
        assert c.frames.shape == ref.frames.shape and c.frames.dtype == np.uint8, src
        assert c.states.shape == ref.states.shape, src
        act = states_to_av_actions(c.states[0], c.states[1:], world_scale=10.0)  # what cosmos_ft_prepare.py does
        assert act.shape == (len(c.frames) - 1, 9) and np.isfinite(act).all(), src
        assert c.source == src and c.contact_steps is not None


def test_expert_source_is_the_v1_generator():
    a = make_clip_v2(3, "expert", seconds=1.5, cam=SMALL)
    b = make_clip(3, 1.5, cam=SMALL, base_seed=40000)
    assert np.array_equal(a.states, b.states) and np.array_equal(a.frames, b.frames)


def test_mix_fractions_are_respected():
    for n in (20, 100, 4000):
        got = assign_sources(n, DEFAULT_MIX, seed=1)
        assert len(got) == n
        for src, frac in DEFAULT_MIX.items():
            assert abs(got.count(src) - frac * n) <= 1, (n, src)
    assert assign_sources(50, DEFAULT_MIX, seed=1) == assign_sources(50, DEFAULT_MIX, seed=1)  # deterministic
    mix = parse_mix("crash=3,expert=1")
    assert mix["crash"] == pytest.approx(0.75) and mix["expert"] == pytest.approx(0.25) and mix["random"] == 0
    assert set(assign_sources(8, mix)) == {"crash", "expert"}
    with pytest.raises(ValueError):
        parse_mix("teleport=1")


def test_crash_clips_contain_contact_at_a_solid():
    car = CarParams()
    for k in range(4):
        c = make_clip_v2(100 + k, "crash", seconds=6.0, cam=SMALL)
        assert len(c.contact_steps) > 0, c.seed
        room, _, _ = _pick_episode(c.seed, "crash", car, len(c.states) - 1)  # the exact room the clip used
        assert room.name == c.room
        centers, r = car_discs(c.states[1:][c.contact_steps], car)
        gap = (room.sdf(centers.reshape(-1, 2)).reshape(centers.shape[:-1]) - r).min(axis=-1)
        assert gap.max() < 0.12  # every contact step has the car right against something
        assert np.abs(c.states[1:][c.contact_steps, 3]).max() < 1e-9  # bumped to a stop, not driving through


def test_clip_metadata_round_trips_and_v1_clips_load(tmp_path):
    c = make_clip_v2(5, "recovery", seconds=2.0, cam=SMALL)
    c.save(tmp_path / "v2.npz")
    d = Clip.load(tmp_path / "v2.npz")
    assert d.source == "recovery" and np.array_equal(d.contact_steps, c.contact_steps)
    v1 = make_clip(0, 1.0, cam=SMALL)
    v1.save(tmp_path / "v1.npz")
    e = Clip.load(tmp_path / "v1.npz")
    assert e.source == "expert" and e.contact_steps is None
    assert set(np.load(tmp_path / "v1.npz").files) == {"frames", "states", "room", "seed"}  # v1 files unchanged


def test_summary_counts_sources_and_collisions():
    rows = [clip_stats(make_clip_v2(k, s, seconds=1.0, cam=SMALL)) for k, s in enumerate(["crash", "expert", "crash"])]
    rows[0]["collided"] = rows[2]["collided"] = True
    s = summarize(rows)
    assert s["clips"] == 3 and s["per_source"]["crash"]["clips"] == 2 and s["per_source"]["expert"]["clips"] == 1
    assert s["collision_frac"] == pytest.approx(2 / 3)


def test_near_miss_clips_pass_close_without_touching():
    car = CarParams()
    gaps = []
    for k in range(6):
        c = make_clip_v2(4 + 8 * k, "near_miss", seconds=3.0, cam=SMALL)
        assert len(c.contact_steps) == 0, c.seed
        room, _, _ = _pick_episode(c.seed, "near_miss", car, len(c.states) - 1)
        centers, r = car_discs(c.states, car)
        gaps.append((room.sdf(centers.reshape(-1, 2)).reshape(centers.shape[:-1]) - r).min())
    assert np.median(gaps) < 0.15  # close: within a few cm of the object (disc cover is conservative)


def test_held_out_seeds_are_unseen_random_rooms():
    from sandbox.data.clips import clip_task, held_out_random_seeds

    seeds = held_out_random_seeds(6)
    assert len(seeds) == 6 and min(seeds) >= 60000
    assert all(clip_task(s).room.name == "random" for s in seeds)
