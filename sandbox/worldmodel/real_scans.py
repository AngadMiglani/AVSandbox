"""Real training data for the occupancy world model: EgoWalk depth video -> flat scans (EXPERIMENTS #22).

Each depth frame becomes what a lidar at knee-to-head height would return: the nearest surface 0.3-1.7 m above the floor in
each of 96 directions (the camera sees +-52 deg). The camera's own later scans are the labels, as in simulation, so nobody
labels anything: a robot with a depth camera makes this data by moving around.

Real streets are bigger and people are faster than the sim's balls, so everything is stored at half size (SHRINK): the
network's 5 cm cells are 10 cm in reality and its 4 m range is 8 m. Walking pace (1.2 m/s) then looks like the sim's balls.

    python -m sandbox.worldmodel.real_scans --root /usr/xtmp/$USER/egowalk --workers 32
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sandbox.data.egowalk import HELDOUT_DAYS, K, Recording, recordings
from sandbox.perception.surround import SCAN_RANGE
from sandbox.worldmodel.occupancy import FUTURE, N, PAST, rasterize

SHRINK = 0.5
RAYS = 96
ANGLES = np.radians(np.linspace(52, -52, RAYS))
GEOMETRY = (np.zeros((RAYS, 2)), np.stack([np.cos(ANGLES), np.sin(ANGLES)], -1))
LOW, HIGH = 0.3, 1.7  # m above the floor
STEP = 4  # use every 4th pixel
FRAME_OF_SLOT = np.array([-4, -4, -3, -3, -2, -2, -1, -1, 0])  # 10 Hz input slots -> 5 fps frames
FRAME_OF_FUTURE = np.round(FUTURE / 0.2).astype(int)


def depth_to_scan(depth: np.ndarray, pose: np.ndarray, cam_height: float) -> np.ndarray:
    """(RAYS,) distance in real meters; 2 * SCAN_RANGE = nothing within range, 0 = no reading in that direction."""
    v, u = np.mgrid[0:depth.shape[0]:STEP, 0:depth.shape[1]:STEP]
    z = depth[::STEP, ::STEP]
    ok = (z > 0.3) & (z < 15)
    z = z[ok]
    c = np.stack([(u[ok] - K[2]) / K[0] * z, (v[ok] - K[3]) / K[1] * z, z], -1)
    w = c @ pose[:3, :3].T                               # world axes, relative to the camera
    h = w[:, 2] + cam_height
    d = np.hypot(w[:, 0], w[:, 1])
    floor = h[(d < 4) & (np.abs(h) < 0.35)]              # small pitch / height errors: re-zero on the visible floor
    if len(floor) > 200:
        h = h - np.median(floor)
    yaw = np.arctan2(pose[1, 2], pose[0, 2])
    a = (np.arctan2(w[:, 1], w[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi
    ray = np.round((ANGLES[0] - a) / (ANGLES[0] - ANGLES[1])).astype(int)
    far, out = SCAN_RANGE / SHRINK, np.zeros(RAYS, np.float32)
    inside = (ray >= 0) & (ray < RAYS)
    seen = np.bincount(ray[inside], minlength=RAYS) >= 8
    out[seen] = far
    body = inside & (h > LOW) & (h < HIGH) & (d < far)
    order = np.lexsort((d[body], ray[body]))
    r, dist = ray[body][order], d[body][order]
    first = np.searchsorted(r, np.arange(RAYS))
    n = np.bincount(r, minlength=RAYS)
    for i in np.flatnonzero(n >= 4):
        out[i] = dist[first[i] + min(n[i] - 1, max(3, n[i] // 20))]   # not the very nearest: stereo has stray points
    return out


def build(job):
    root, name, out, cam_height = job
    rec = Recording(root, name)
    to = Path(out) / f"{name}.npz"
    if to.exists():
        return name
    T = rec.poses
    ranges = np.zeros((len(T), RAYS), np.float32)
    for i, d in rec.frames(0, len(T), "depth"):
        if i < len(T) and not np.isnan(T[i, 0, 0]):
            ranges[i] = depth_to_scan(d, T[i], cam_height)
    states = np.stack([T[:, 0, 3], T[:, 1, 3], np.arctan2(T[:, 1, 2], T[:, 0, 2]), *np.zeros((2, len(T)))], -1)
    good = [rec.good_poses(i - 4, i + int(FRAME_OF_FUTURE[-1]) + 1) if i >= 4 else False for i in range(len(T))]
    np.savez_compressed(to, ranges=ranges, states=states, good=np.array(good))
    return name


class RealSequences:
    """The same samples as train_occ.Sequences, from real scans."""

    def __init__(self, folder: str | Path, heldout: bool, train: bool, history: int = PAST, stride: int = 2,
                 limit: int | None = None, range_error: float = 0.0):
        self.r, self.s, self.index, self.train, self.history = [], [], [], train, history
        self.range_error = range_error
        for f in sorted(Path(folder).glob("*.npz")):
            if (f.stem[:10] in HELDOUT_DAYS) != heldout:
                continue
            d = np.load(f)
            s = d["states"].copy()
            s[:, :2] *= SHRINK
            self.index += [(len(self.r), int(i)) for i in np.flatnonzero(d["good"])[::stride]]
            self.r.append(d["ranges"] * SHRINK), self.s.append(s)
        if limit:
            self.index = [self.index[i] for i in np.random.default_rng(0).permutation(len(self.index))[:limit]]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        j, k = self.index[i]
        x, y, now = sample(self.r[j], self.s[j], k, self.history, self.range_error)
        if self.train and np.random.default_rng().random() < 0.5:      # left-right mirror: the second grid axis is "left"
            x, y, now = x[..., ::-1].copy(), y[..., ::-1].copy(), now[..., ::-1].copy()
        return x, y, now


def sample(R: np.ndarray, S: np.ndarray, k: int, history: int = PAST, range_error: float = 0.0):
    """range_error: the input scans (never the labels) are wrong by up to this fraction, see train_occ.photo_errors."""
    frame = S[k]
    slots = FRAME_OF_SLOT[[max(i, PAST - history) for i in range(PAST)]]
    seen = R[k - 4:k + 1]
    if range_error:
        from sandbox.worldmodel.train_occ import photo_errors

        seen = photo_errors(seen, ANGLES, 0.2, range_error, np.random.default_rng())
    x = np.concatenate([rasterize(seen[4 + o], S[k + o], frame, GEOMETRY) for o in slots])
    y = np.full((len(FUTURE), N, N), 2, np.uint8)
    for f, o in enumerate(FRAME_OF_FUTURE):
        if k + o < len(R):
            h, e = rasterize(R[k + o], S[k + o], frame, GEOMETRY)
            y[f][e > 0], y[f][h > 0] = 0, 1
    return x, y, rasterize(R[k], S[k], frame, GEOMETRY)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = args.out or args.root / "scans"
    out.mkdir(parents=True, exist_ok=True)
    hs = json.loads((args.root / "meta/heights.json").read_text())
    jobs = [(str(args.root), r.name, str(out), hs.get(r.name, 1.3)) for r in recordings(args.root, depth=True)]
    with ProcessPoolExecutor(args.workers) as ex:
        for n in ex.map(build, jobs):
            print(n, flush=True)


if __name__ == "__main__":
    main()
