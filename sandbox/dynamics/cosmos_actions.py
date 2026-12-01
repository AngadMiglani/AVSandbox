"""Car states -> Cosmos 3 AV-domain action rows (and back).

Cosmos 3's `av` forward-dynamics domain takes one row per video frame transition:
    [tx, ty, tz, r00, r10, r20, r01, r11, r21]   (translation x 1.35, then rot6d)
the relative camera pose `T_i^-1 @ T_(i+1)` between consecutive frames, with camera-to-world
poses in OpenCV camera axes (x right, y down, z forward), meters, at 10 fps. rot6d is the first two
*columns* of the rotation matrix. Sources and checks: docs/COSMOS.md.

The sandbox world is 2D (x right, y up, heading CCW from +x). We lift it to 3D with z up and put the
camera where `CameraParams` mounts it.
"""

from __future__ import annotations

import numpy as np

from sandbox.env.camera import CameraParams
from sandbox.env.car import IH, IX, IY

AV_TRANSLATION_SCALE = 1.35  # NVIDIA's AV convention: stored translation = meters x 1.35
AV_FPS = 10
WORLD_SCALE = 10.0  # 1/10-scale car: report translations as if the world were full size (docs/COSMOS.md)


def camera_poses(states: np.ndarray, cam: CameraParams | None = None, world_scale: float = 1.0) -> np.ndarray:
    """(..., STATE_DIM) car states -> (..., 4, 4) camera-to-world poses, OpenCV axes, meters x world_scale."""
    cam = cam or CameraParams()
    s = np.asarray(states, dtype=np.float64)
    h = s[..., IH]
    c, sn = np.cos(h), np.sin(h)
    zero, one = np.zeros_like(h), np.ones_like(h)
    right = np.stack([sn, -c, zero], -1)
    down = np.stack([zero, zero, -one], -1)
    fwd = np.stack([c, sn, zero], -1)
    T = np.zeros(s.shape[:-1] + (4, 4))
    T[..., :3, 0], T[..., :3, 1], T[..., :3, 2] = right, down, fwd
    pos = np.stack([s[..., IX] + cam.mount_forward * c, s[..., IY] + cam.mount_forward * sn,
                    np.full_like(h, cam.mount_height)], -1)
    T[..., :3, 3] = world_scale * pos
    T[..., 3, 3] = 1.0
    return T


def rot6d(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6): first column then second column."""
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def rot6d_to_matrix(r: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3), Gram-Schmidt so slightly-off model outputs still give a rotation."""
    a, b = r[..., :3], r[..., 3:]
    c0 = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (c0 * b).sum(-1, keepdims=True) * c0
    c1 = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([c0, c1, np.cross(c0, c1)], axis=-1)


def poses_to_av_actions(poses: np.ndarray, translation_scale: float = AV_TRANSLATION_SCALE) -> np.ndarray:
    """(..., T, 4, 4) absolute poses -> (..., T-1, 9) framewise relative actions."""
    inv = np.linalg.inv(poses[..., :-1, :, :])
    delta = inv @ poses[..., 1:, :, :]
    return np.concatenate([translation_scale * delta[..., :3, 3], rot6d(delta[..., :3, :3])], axis=-1)


def av_actions_to_poses(actions: np.ndarray, first: np.ndarray | None = None,
                        translation_scale: float = AV_TRANSLATION_SCALE) -> np.ndarray:
    """(T-1, 9) actions -> (T, 4, 4) poses, starting from `first` (identity by default)."""
    actions = np.asarray(actions, dtype=np.float64)
    poses = [np.eye(4) if first is None else np.asarray(first, dtype=np.float64)]
    for a in actions:
        d = np.eye(4)
        d[:3, 3] = a[:3] / translation_scale
        d[:3, :3] = rot6d_to_matrix(a[3:])
        poses.append(poses[-1] @ d)
    return np.stack(poses)


def states_to_av_actions(state0: np.ndarray, states: np.ndarray, sim_dt: float = 0.05, fps: int = AV_FPS,
                         world_scale: float = WORLD_SCALE, cam: CameraParams | None = None) -> np.ndarray:
    """A sim trajectory -> AV action rows at `fps`.

    state0: (STATE_DIM,) the state now (frame 0).  states: (..., H, STATE_DIM) the states after each sim
    step. Keeps every `stride`-th state (20 Hz -> 10 fps: every 2nd), so the result has H // stride rows.
    """
    stride = int(round(1.0 / (fps * sim_dt)))
    states = np.asarray(states, dtype=np.float64)
    picked = states[..., stride - 1::stride, :]
    s0 = np.broadcast_to(np.asarray(state0, dtype=np.float64), picked.shape[:-2] + (1, picked.shape[-1]))
    traj = np.concatenate([s0, picked], axis=-2)
    return poses_to_av_actions(camera_poses(traj, cam, world_scale))


def pad_chunk(actions: np.ndarray, multiple: int = 4) -> np.ndarray:
    """Cosmos chunks must be a multiple of 4 rows: pad by holding still (identity rows)."""
    n = actions.shape[-2]
    extra = (-n) % multiple
    if extra == 0:
        return actions
    still = np.zeros(actions.shape[:-2] + (extra, 9))
    still[..., 3] = still[..., 7] = 1.0  # rot6d of the identity: columns (1,0,0), (0,1,0)
    return np.concatenate([actions, still], axis=-2)
