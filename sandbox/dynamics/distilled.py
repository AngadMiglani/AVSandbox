"""A small, fast student of Cosmos (EXPERIMENTS #15): current frame + a candidate plan -> the obstacle readings the car
would see along that plan, without drawing any video.

Teacher: fine-tuned Cosmos imagines each plan's 2 s future; the clearance probe reads 9 rays + front clearance from
every imagined frame (scripts/distill_teacher.py). Student: a CNN on the current frame (160x96, as the probe) plus
the car's pose at each future frame relative to now (from the bicycle model: the physics is known, only "what will
I see" is learned) -> the same 20 x 10 readings. Hundreds of candidates in milliseconds.

DistilledDynamics plugs in like any other model: the predicted ray readings are placed at the poses they would be
seen from and checked against the car's disc cover, exactly like CosmosDynamics(clearance_mode="rays").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sandbox.dynamics.base import Observation, Rollout
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.env.camera import CameraParams
from sandbox.env.car import IH, IV, IX, IY, CarParams

FRAMES, STRIDE = 20, 2  # 20 future frames at 10 fps = every 2nd 20 Hz step


def relative_poses(s0: np.ndarray, states: np.ndarray) -> np.ndarray:
    """(..., F, 5) future states -> (..., F, 4): forward, left (m), heading change (rad), speed, in the car's frame now."""
    dx, dy = states[..., IX] - s0[IX], states[..., IY] - s0[IY]
    c, s = np.cos(s0[IH]), np.sin(s0[IH])
    dh = (states[..., IH] - s0[IH] + np.pi) % (2 * np.pi) - np.pi
    return np.stack([c * dx + s * dy, -s * dx + c * dy, dh, states[..., IV]], -1)


def build_student(frames: int = FRAMES, outputs: int = 10):
    import torch
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128),
                                     nn.AdaptiveAvgPool2d((3, 5)), nn.Flatten(), nn.Linear(128 * 15, 256),
                                     nn.ReLU(inplace=True))
            self.plan = nn.Sequential(nn.Linear(frames * 4, 256), nn.ReLU(inplace=True), nn.Linear(256, 256))
            self.head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Linear(512, 512),
                                      nn.ReLU(inplace=True), nn.Linear(512, frames * outputs))
            self.frames, self.outputs = frames, outputs

        def forward(self, img, poses):  # img (B, 3, 96, 160) in [0, 1]; poses (B, F, 4)
            z = torch.cat([self.enc(img), self.plan(poses.flatten(1))], 1)
            return self.head(z).view(-1, self.frames, self.outputs)

    return Student()


class DistilledDynamics:
    def __init__(self, path: str | Path, car: CarParams | None = None, cam: CameraParams | None = None,
                 device: str = "cpu", probe=None, now_horizon_s: float | None = None):
        """probe: optional clearance probe for the obstacle points seen in the *current* frame (as CosmosDynamics
        with clearance_mode="rays" uses); the student adds the points it predicts along each plan."""
        import torch

        from sandbox.probe import RENDER

        ck = torch.load(path, map_location=device, weights_only=False)
        self.net = build_student()
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval().to(device)
        self.y_mean, self.y_std = np.asarray(ck["y_mean"]), np.asarray(ck["y_std"])
        self.blind = bool(ck.get("blind", False))  # control student trained without the plan input
        self.car, self.cam, self.device, self.probe = car or CarParams(), cam or RENDER, device, probe
        self.now_horizon_s = now_horizon_s  # current-frame points only for this long (EXPERIMENTS #16)
        self.path_model = BicycleDynamics(self.car)

    def readings(self, frame: np.ndarray, s0: np.ndarray, path: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """(N, F, 10) predicted ray distances + front clearance along each candidate path."""
        import torch

        from sandbox.probe import prepare

        img = torch.as_tensor(prepare(np.asarray(frame)[None])[0], dtype=torch.float32).permute(2, 0, 1) / 255.0
        poses = torch.as_tensor(relative_poses(s0, path[:, steps]), dtype=torch.float32)
        if self.blind:
            poses = torch.zeros_like(poses)
        with torch.no_grad():
            y = self.net(img[None].expand(len(path), -1, -1, -1).to(self.device), poses.to(self.device))
        return y.cpu().numpy() * self.y_std + self.y_mean

    def predict(self, obs: Observation, actions: np.ndarray) -> Rollout:
        from sandbox.dynamics.reactive import current_points, plan_clearance, ray_points
        from sandbox.probe import N_RAYS

        if obs.state is None or obs.image is None:
            raise ValueError("DistilledDynamics needs obs.state (for the path) and obs.image (the current frame)")
        path = self.path_model.predict(obs, np.asarray(actions, dtype=float)).states  # (N, H, D)
        steps = np.arange(STRIDE - 1, path.shape[1], STRIDE)[:FRAMES]
        s0 = obs.state.to_array()
        out = self.readings(obs.image, s0, path, steps)
        now = current_points(self.probe, obs, self.cam) if self.probe is not None else np.empty((0, 2))
        clear = np.empty(out.shape[:2])
        times = (steps + 1) * self.car.dt
        for n in range(len(path)):
            fut = [ray_points(out[n, j, :N_RAYS], path[n, steps[j]], self.cam) for j in range(len(steps))]
            clear[n] = plan_clearance(path[n, steps], now, np.concatenate(fut), self.car, times, self.now_horizon_s)
        return Rollout(states=path, frames=None,
                       extras=dict(clearance=clear, frame_steps=steps, readings=out, front_clearance=out[..., N_RAYS]))

