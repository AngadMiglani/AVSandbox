"""Dense probe (EXPERIMENTS #21): one 90 deg camera picture -> 64 distances across it, left to right (a virtual lidar).

Same idea as sandbox/probe.py (9 rays), but fine enough to see a ball at 2-3 m (1.4 deg per ray instead of 11). It reads
any camera at the rig's height, so one network serves all four rig cameras and a video model's imagined frames.

    python -m sandbox.perception.dense_probe data --n 48000 --out outputs/dense_probe/train --workers 32
    python -m sandbox.perception.dense_probe data --n 3000 --seed 900000 --out outputs/dense_probe/val --workers 32
    python -m sandbox.perception.dense_probe train --data outputs/dense_probe/train --val outputs/dense_probe/val \
        --out outputs/dense_probe/v1
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from sandbox.env.camera import Camera, CameraParams
from sandbox.perception.surround import HIT, RIG, SCAN_RANGE, VIEW_ANGLES, VIEW_RAYS, to_world, view_state

INPUT_HW = (240, 416)
RENDER = CameraParams(width=832, height=480)


def prepare(frame: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(np.asarray(frame)).resize(INPUT_HW[::-1], Image.BILINEAR))


def build_model():
    import torch.nn as nn

    def block(i, o, stride):
        return nn.Sequential(nn.Conv2d(i, o, 3, stride=stride, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(block(3, 24, 2), block(24, 48, 2), block(48, 96, (2, 1)), block(96, 128, (2, 2)),
                                     block(128, 128, (2, 1)))  # 240 x 416 -> 8 x 52
            self.col = nn.Sequential(nn.Conv1d(128 * 8, 256, 1), nn.ReLU(inplace=True),
                                     nn.Conv1d(256, 256, 5, padding=2), nn.ReLU(inplace=True),
                                     nn.Conv1d(256, 256, 5, padding=2), nn.ReLU(inplace=True),
                                     nn.Upsample(size=2 * VIEW_RAYS, mode="linear", align_corners=False),
                                     nn.Conv1d(256, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True), nn.Conv1d(128, 1, 1))

        def forward(self, x):
            h = self.enc(x)
            return self.col(h.flatten(1, 2))[:, 0]  # (B, 64), sigmoid -> sqrt(range / SCAN_RANGE)

    return Net()


def sample(seed: int, per_room: int = 24):
    from sandbox.env.car import CarParams
    from sandbox.env.room import Circle, Room, list_rooms, load_room, random_room

    rng = np.random.default_rng([seed, 33])
    names = list_rooms()
    room = random_room(rng, CarParams()) if rng.random() < 0.8 else load_room(names[rng.integers(len(names))])
    W, H = room.size
    X, Y = [], []
    while len(X) < per_room:
        s = np.array([rng.uniform(0, W), rng.uniform(0, H), rng.uniform(-np.pi, np.pi), 0.0, 0.0])
        k = int(rng.integers(len(RIG)))
        o = to_world(np.array(RIG[k][1:3]), s)
        if room.sdf(o[None])[0] < 0.03:
            continue
        balls = []
        for i in range(rng.integers(0, 4)):
            r = rng.uniform(0.06, 0.28)
            c = o + rng.uniform(0.3, 3.0) * np.array([np.cos(a := rng.uniform(-np.pi, np.pi)), np.sin(a)])
            if np.linalg.norm(c - o) > r + 0.05 and room.sdf(c[None])[0] > 0:
                balls.append(Circle(f"mover_{i}", tuple(c), r, ["blue", "yellow", "purple", "green", "red"][rng.integers(5)],
                                    rng.uniform(0.2, 0.5)))
        shot = Room(room.name, room.size, room.walls, list(room.objects) + balls, room.start, room.goal, room.wall_height)
        X.append(prepare(Camera(shot, RENDER).render(view_state(s, k, RENDER.mount_forward))))
        Y.append(shot.raycast(o, s[2] + np.radians(RIG[k][3]) + VIEW_ANGLES, SCAN_RANGE))
    return np.stack(X), np.stack(Y).astype(np.float32)


def make_data(n: int, seed: int, out: Path, workers: int):
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    m = n // 24
    X = np.lib.format.open_memmap(out / "X.npy", "w+", np.uint8, (m * 24,) + INPUT_HW + (3,))
    Y = np.empty((m * 24, VIEW_RAYS), np.float32)
    with ProcessPoolExecutor(workers) as ex:
        for i, (x, y) in enumerate(ex.map(sample, range(seed, seed + m), chunksize=4)):
            X[i * 24: (i + 1) * 24], Y[i * 24: (i + 1) * 24] = x, y
    X.flush()
    np.save(out / "Y.npy", Y)
    print(f"{m * 24} pictures in {time.perf_counter() - t0:.0f}s")


def to_range(z):
    return (z.sigmoid() ** 2) * SCAN_RANGE


def metrics(P: np.ndarray, Y: np.ndarray) -> dict:
    hit = Y < HIT * SCAN_RANGE
    e = np.abs(P - Y)
    near = Y < 1.5
    return dict(mae_m=float(e.mean()), mae_near_m=float(e[near].mean()), median_rel=float(np.median(e[hit] / Y[hit])),
                bad_10pct=float((e[hit] > 0.1 + 0.1 * Y[hit]).mean()),
                false_hit=float((P[~hit] < 0.85 * SCAN_RANGE).mean()))


def train(args):
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y = np.load(args.data / "X.npy"), np.load(args.data / "Y.npy")
    Xv, Yv = np.load(args.val / "X.npy"), np.load(args.val / "Y.npy")
    net = build_model().to(dev)
    steps = args.epochs * (len(X) // args.batch)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=steps)
    print(f"{len(X)} train / {len(Xv)} val pictures, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, {dev}",
          flush=True)
    rng = np.random.default_rng(0)
    args.out.mkdir(parents=True, exist_ok=True)
    T = np.sqrt(np.clip(Y / SCAN_RANGE, 0, 1))
    for ep in range(args.epochs):
        net.train()
        losses, t0 = [], time.perf_counter()
        for idx in np.array_split(rng.permutation(len(X))[: len(X) // args.batch * args.batch], len(X) // args.batch):
            idx = np.sort(idx)
            x = torch.from_numpy(X[idx]).to(dev).permute(0, 3, 1, 2).float() / 255
            gain = torch.empty(len(idx), 3, 1, 1, device=dev).uniform_(0.8, 1.2)
            x = (x * gain + torch.randn_like(x) * float(rng.uniform(0, 0.03))).clamp(0, 1)
            loss = (net(x).sigmoid() - torch.from_numpy(T[idx]).to(dev)).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            losses.append(loss.item())
        m = metrics(DenseProbe(net=net, device=dev).ranges_prepared(Xv), Yv)
        print(f"epoch {ep + 1:2d} loss {np.mean(losses):.4f} {time.perf_counter() - t0:.0f}s  "
              + "  ".join(f"{k} {v:.3f}" for k, v in m.items()), flush=True)
        torch.save(net.state_dict(), args.out / "dense_probe.pt")
        (args.out / "final.json").write_text(json.dumps(m, indent=1))


class DenseProbe:
    def __init__(self, path: str | None = None, net=None, device: str | None = None):
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = net if net is not None else build_model().to(self.device)
        if path is not None:
            self.net.load_state_dict(torch.load(path, map_location=self.device))

    def ranges_prepared(self, X: np.ndarray, batch: int = 128) -> np.ndarray:
        import torch

        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                x = torch.from_numpy(np.ascontiguousarray(X[i: i + batch])).to(self.device).permute(0, 3, 1, 2).float() / 255
                out.append(to_range(self.net(x)).cpu().numpy())
        return np.concatenate(out)

    def ranges(self, frames: np.ndarray) -> np.ndarray:
        """(..., H, W, 3) uint8 pictures -> (..., 64) m."""
        flat = frames.reshape((-1,) + frames.shape[-3:])
        return self.ranges_prepared(np.stack([prepare(f) for f in flat])).reshape(frames.shape[:-3] + (VIEW_RAYS,))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["data", "train"])
    ap.add_argument("--n", type=int, default=48000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--val", type=Path)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    make_data(args.n, args.seed, args.out, args.workers) if args.cmd == "data" else train(args)


if __name__ == "__main__":
    main()
