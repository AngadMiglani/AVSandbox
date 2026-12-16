"""Occupancy world model (EXPERIMENTS #21): the last 0.8 s of surround scans -> where things will be for the next 2 s.

Input and output live in one frame, the car's pose now, 5 cm cells, 6.4 x 6.4 m. The network sees, for each of 9 past
scans (10 Hz), which cells were hit and which were seen empty, and predicts the probability that a cell is occupied at
10 future times (0.2 ... 2.0 s).

  * Labels are the car's own future scans (hit = 1, seen empty = 0, not seen = no loss). No human labels, no floor plan:
    a real car makes its own training data by driving around.
  * It predicts the world, not the car: what else moves hardly depends on which plan the car picks, and the car's own
    motion is plain geometry. So one prediction serves every candidate plan (a video model needs one video per plan).
"""

from __future__ import annotations

import numpy as np

from sandbox.perception.surround import HIT, RAY_ANGLE, RAY_ORIGIN, SCAN_RANGE, Scan, to_car, to_world

RES, N = 0.05, 128  # cell size (m), cells per side
HALF = RES * N / 2
PAST, PAST_DT = 9, 0.1  # scans in, spacing (s); the last one is now
FUTURE = np.arange(1, 11) * 0.2  # s


def cell(xy: np.ndarray) -> np.ndarray:
    return np.floor((np.asarray(xy) + HALF) / RES).astype(int)


_DIRS = np.stack([np.cos(RAY_ANGLE), np.sin(RAY_ANGLE)], -1)
_STEPS = np.arange(0.0, SCAN_RANGE, RES * 0.8)


def rasterize(ranges: np.ndarray, state: np.ndarray, frame: np.ndarray, geometry=(RAY_ORIGIN, _DIRS)) -> np.ndarray:
    """(2, N, N) uint8 [hit, seen empty] of one scan taken at `state`, drawn in the car frame of `frame`.
    geometry: the sensor's ray origins and unit directions in its own car frame (other rigs / real lidars)."""
    origin, dirs = geometry
    out = np.zeros((2, N, N), np.uint8)

    def mark(ch, xy):
        ij = cell(to_car(to_world(xy, state), frame))
        ok = ((ij >= 0) & (ij < N)).all(-1)
        out[ch][ij[ok, 0], ij[ok, 1]] = 1

    free = _STEPS[None] < (ranges - 1.5 * RES)[:, None]  # (R, S)
    r, s = np.nonzero(free)
    mark(1, origin[r] + _STEPS[s][:, None] * dirs[r])
    hit = (ranges > 0) & (ranges < HIT * SCAN_RANGE)  # 0 = no reading in this direction
    mark(0, (origin + ranges[:, None] * dirs)[hit])
    out[1][out[0] > 0] = 0
    return out


def make_input(scans: list[Scan], frame: np.ndarray) -> np.ndarray:
    """(2 * PAST, N, N) from the most recent scans; a missing past repeats the oldest one."""
    t = scans[-1].t
    times = np.array([s.t for s in scans])
    x = [rasterize(scans[i].ranges, scans[i].state, frame)
         for i in (int(np.abs(times - (t - (PAST - 1 - k) * PAST_DT)).argmin()) for k in range(PAST))]
    return np.concatenate(x)


def build_net(width: int = 32):
    import torch
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            w = width
            self.e1, self.e2, self.e3, self.e4 = block(2 * PAST, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 4 * w)
            self.mid = block(4 * w, 4 * w)
            self.d3, self.d2, self.d1 = block(8 * w, 4 * w), block(6 * w, 2 * w), block(3 * w, w)
            self.out = nn.Conv2d(w, len(FUTURE), 1)
            nn.init.constant_(self.out.bias, -3.0)
            self.pool, self.up = nn.MaxPool2d(2), nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        def forward(self, x):
            a = self.e1(x)
            b = self.e2(self.pool(a))
            c = self.e3(self.pool(b))
            d = self.mid(self.e4(self.pool(c)))
            y = self.d3(torch.cat([self.up(d), c], 1))
            y = self.d2(torch.cat([self.up(y), b], 1))
            return self.out(self.d1(torch.cat([self.up(y), a], 1)))

    return UNet()


class OccupancyForecaster:
    def __init__(self, path: str, device: str = "cpu"):
        import torch

        ck = torch.load(path, map_location=device)
        self.net = build_net(ck.get("width", 32)).to(device).eval()
        self.net.load_state_dict(ck["state"])
        self.device = device
        self.threshold = float(ck.get("threshold", 0.5))
        self.history = int(ck.get("history", PAST))  # how many of its PAST scans it was trained to use

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """(2 PAST, N, N) -> (len(FUTURE), N, N) probability that a cell is occupied at each future time."""
        import torch

        with torch.no_grad():
            return torch.sigmoid(self.net(torch.from_numpy(x[None]).to(self.device).float()))[0].cpu().numpy()
