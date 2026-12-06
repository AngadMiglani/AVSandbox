"""Frame-to-clearance probe (Cosmos stage): reads obstacle distances from a camera frame.

A video world model predicts *pictures*. The scorer needs to know, for each imagined frame, how close the
car is to hitting something. This small CNN reads one camera frame and predicts:
  rays       distance from the camera to the first solid along 9 directions across the 90° view (0-3 m)
  clearance  distance from the *front half* of the car's outline (front edge + front half of each side)
             to the nearest solid (m, negative = overlapping), clipped to [-0.05, 0.5]: the collision signal
Only the camera image goes in, so it works on a real car and on Cosmos's imagined frames alike.
A forward camera can't see the car's rear or a wall alongside the back wheels, so those are not in the
label; rear/side scrapes need another sensor or the map.

Training data: random poses in config rooms + random rooms, rendered at Cosmos's 832x480 canvas and
downsampled to 160x96 (the same function runs on Cosmos output). Labels come from the room geometry.

    python -m sandbox.probe --frames 30000 --epochs 15          # laptop (Apple GPU) or cluster
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from sandbox.env.camera import Camera, CameraParams
from sandbox.env.car import IH, IX, IY, CarParams, car_footprint
from sandbox.env.room import Room, list_rooms, load_room, random_room

N_RAYS = 9
RAY_RANGE = 3.0
CLEAR_MIN, CLEAR_MAX = -0.05, 0.5
INPUT_HW = (96, 160)
RENDER = CameraParams(width=832, height=480)


def prepare(frames: np.ndarray) -> np.ndarray:
    """(..., H, W, 3) uint8 at any size -> (..., 96, 160, 3) uint8. Used for training and inference."""
    flat = frames.reshape((-1,) + frames.shape[-3:])
    out = np.stack([np.asarray(Image.fromarray(f).resize(INPUT_HW[::-1], Image.BILINEAR)) for f in flat])
    return out.reshape(frames.shape[:-3] + INPUT_HW + (3,))


def front_points(state: np.ndarray, car: CarParams, n: int = 5) -> np.ndarray:
    """Points on the front edge and the front half of both sides of the car rectangle."""
    fl, rl, rr, fr = car_footprint(state, car)  # CCW from front-left
    t = np.linspace(0, 1, n)[:, None]
    half = np.linspace(0, 0.5, n)[1:, None]
    return np.concatenate([fl + t * (fr - fl), fl + half * (rl - fl), fr + half * (rr - fr)])


def labels(room: Room, state: np.ndarray, car: CarParams, cam: CameraParams = RENDER) -> np.ndarray:
    """(N_RAYS + 1,): ray distances (m) across the view, then outline clearance (m)."""
    h = state[IH]
    origin = np.array([state[IX], state[IY]]) + cam.mount_forward * np.array([np.cos(h), np.sin(h)])
    half = np.radians(cam.hfov_deg) / 2
    rays = room.raycast(origin, h + np.linspace(half, -half, N_RAYS), RAY_RANGE)  # left to right
    clear = float(np.clip(room.sdf(front_points(state, car)).min(), CLEAR_MIN, CLEAR_MAX))
    return np.append(rays, clear)


def sample_pose(room: Room, rng: np.random.Generator, car: CarParams) -> np.ndarray | None:
    """A random pose whose front clearance is in [-0.05, 1] (near walls and slightly into them, where
    the collision signal matters) with the camera itself outside any solid."""
    W, H = room.size
    for _ in range(200):
        s = np.array([rng.uniform(0, W), rng.uniform(0, H), rng.uniform(-np.pi, np.pi), 0.0, 0.0])
        cam_pt = s[:2] + RENDER.mount_forward * np.array([np.cos(s[2]), np.sin(s[2])])
        if room.sdf(cam_pt[None])[0] < 0.02:
            continue
        c = room.sdf(front_points(s, car)).min()
        # oversample the dangerous band: keep all poses within 15 cm, a third of the rest
        if CLEAR_MIN <= c <= 1.0 and (c < 0.15 or rng.random() < 0.33):
            return s
    return None


def make_dataset(n: int, seed: int, car: CarParams | None = None) -> tuple[np.ndarray, np.ndarray]:
    car = car or CarParams()
    rng = np.random.default_rng(seed)
    names = list_rooms() + ["random"] * 3  # half the frames from random rooms
    X, Y = np.empty((n,) + INPUT_HW + (3,), np.uint8), np.empty((n, N_RAYS + 1), np.float32)
    i = 0
    while i < n:
        name = names[rng.integers(len(names))]
        room = random_room(rng, car) if name == "random" else load_room(name)
        camera = Camera(room, RENDER)
        for _ in range(min(50, n - i)):  # 50 poses per room
            s = sample_pose(room, rng, car)
            if s is None:
                continue
            X[i] = prepare(camera.render(s))
            Y[i] = labels(room, s, car)
            i += 1
    return X, Y


def build_model():
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    return nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128),  # 96x160 -> 6x10
                         nn.AdaptiveAvgPool2d((3, 5)), nn.Flatten(), nn.Linear(128 * 15, 256), nn.ReLU(inplace=True),
                         nn.Linear(256, N_RAYS + 1))


def _norm_targets(Y):
    return np.concatenate([Y[:, :N_RAYS] / RAY_RANGE, (Y[:, N_RAYS:] - CLEAR_MIN) / (CLEAR_MAX - CLEAR_MIN)], 1)


def _denorm(P):
    return np.concatenate([P[:, :N_RAYS] * RAY_RANGE, P[:, N_RAYS:] * (CLEAR_MAX - CLEAR_MIN) + CLEAR_MIN], 1)


def _to_tensor(x, device):
    import torch

    return torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float().div_(255.0)


def metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    near = true[:, N_RAYS] < 0.10
    flagged = pred[:, N_RAYS] < 0.05
    return dict(ray_mae_m=float(np.abs(pred[:, :N_RAYS] - true[:, :N_RAYS]).mean()),
                clear_mae_m=float(np.abs(pred[:, N_RAYS] - true[:, N_RAYS]).mean()),
                clear_mae_near_m=float(np.abs(pred[near, N_RAYS] - true[near, N_RAYS]).mean()) if near.any() else None,
                # "danger" = front of the car within 2 cm of a solid; does the probe flag it (pred < 5 cm)?
                danger_recall=float(flagged[true[:, N_RAYS] < 0.02].mean()) if (true[:, N_RAYS] < 0.02).any() else None,
                false_alarm=float(flagged[true[:, N_RAYS] > 0.15].mean()))


def train(frames: int, epochs: int, out: Path, seed: int = 0, batch: int = 128, lr: float = 2e-3, device=None,
          extra: str | None = None, extra_val_rooms: int = 1, extra_eval: str | None = None):
    """extra: an npz of realistic samples (X (N, 96, 160, 3) uint8, Y (N, 10), room (N,); scripts/render/
    probe_room_data.py pack) mixed into training (EXPERIMENTS #13); its last `extra_val_rooms` rooms are held out as a
    second validation set. extra_eval: another such npz (e.g. held-out-room grid frames) reported after training.
    Default (no extra): raycaster frames only, as before."""
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.perf_counter()
    cache = out / f"data_{frames}_{seed}.npz"
    if cache.exists():
        d = np.load(cache)
        Xtr, Ytr, Xva, Yva = d["Xtr"], d["Ytr"], d["Xva"], d["Yva"]
    else:
        Xtr, Ytr = make_dataset(frames, seed)
        Xva, Yva = make_dataset(max(frames // 10, 500), seed + 10_000)  # different rooms/poses
        out.mkdir(parents=True, exist_ok=True)
        np.savez(cache, Xtr=Xtr, Ytr=Ytr, Xva=Xva, Yva=Yva)
    Xva2 = Yva2 = None
    if extra:
        e = np.load(extra)
        names = sorted(set(e["room"].tolist()))
        val_rooms = set(names[-extra_val_rooms:]) if extra_val_rooms else set()
        va = np.isin(e["room"], list(val_rooms))
        Xtr, Ytr = np.concatenate([Xtr, e["X"][~va]]), np.concatenate([Ytr, e["Y"][~va]])
        Xva2, Yva2 = e["X"][va], e["Y"][va]
        print(f"extra realistic data: {int((~va).sum())} train frames from {len(names) - len(val_rooms)} rooms, "
              f"{int(va.sum())} val frames from {sorted(val_rooms)}")
    print(f"data: {len(Xtr)} train / {len(Xva)} val frames ({time.perf_counter() - t0:.0f}s), device {device}")
    torch.manual_seed(seed)
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(Xtr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    Ttr = torch.from_numpy(_norm_targets(Ytr)).float()
    w = torch.ones(N_RAYS + 1, device=device)
    w[N_RAYS] = 4.0  # the collision signal matters most
    rng = np.random.default_rng(seed)
    history = []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(Xtr))
        losses = []
        for b in range(len(Xtr) // batch):
            idx = perm[b * batch:(b + 1) * batch]
            x = _to_tensor(Xtr[idx], device)
            if rng.random() < 0.5:  # brightness jitter: Cosmos frames won't match our shading exactly
                x = (x * float(rng.uniform(0.8, 1.2))).clamp_(0, 1)
            loss = ((torch.sigmoid(model(x)) - Ttr[idx].to(device)).abs() * w).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        m = metrics(predict(model, Xva, device), Yva)
        if Xva2 is not None and len(Xva2):
            m2 = metrics(predict(model, Xva2, device), Yva2)
            m.update({f"real_{k}": v for k, v in m2.items()})
            print(f"           realistic val: ray MAE {100 * m2['ray_mae_m']:.1f} cm  clearance MAE "
                  f"{100 * m2['clear_mae_m']:.1f} cm  danger recall {m2['danger_recall']}  false alarms "
                  f"{m2['false_alarm']:.2f}", flush=True)
        history.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), **m))
        print(f"epoch {ep + 1:2d}  loss {np.mean(losses):.4f}  val ray MAE {100 * m['ray_mae_m']:.1f} cm  clearance MAE "
              f"{100 * m['clear_mae_m']:.1f} cm (near walls {100 * (m['clear_mae_near_m'] or 0):.1f})  danger recall "
              f"{m['danger_recall']:.2f}  false alarms {m['false_alarm']:.2f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "probe.pt")
    if extra_eval:
        e = np.load(extra_eval)
        history.append(dict(extra_eval=extra_eval, **metrics(predict(model, e["X"], device), e["Y"])))
        print(f"extra eval ({extra_eval}): {history[-1]}", flush=True)
    (out / "history.json").write_text(json.dumps(history, indent=1))
    print(f"saved {out / 'probe.pt'} ({time.perf_counter() - t0:.0f}s total)")
    return model, history


def predict(model, frames: np.ndarray, device, batch: int = 256) -> np.ndarray:
    import torch

    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(frames), batch):
            outs.append(torch.sigmoid(model(_to_tensor(frames[i:i + batch], device))).cpu().numpy())
    return _denorm(np.concatenate(outs))


class ClearanceProbe:
    """frames (N, K, H, W, 3) uint8 -> front clearance (N, K) in m. Plug into CosmosDynamics(probe=...)."""

    def __init__(self, path: str | Path = "models/probe.pt", device: str = "cpu"):
        import torch

        self.device = device
        self.model = build_model().to(device)
        self.model.load_state_dict(torch.load(path, map_location=device))

    def outputs(self, frames: np.ndarray) -> np.ndarray:
        lead = frames.shape[:-3]
        p = predict(self.model, prepare(frames).reshape((-1,) + INPUT_HW + (3,)), self.device)
        return p.reshape(lead + (N_RAYS + 1,))

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        return self.outputs(frames)[..., N_RAYS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default="outputs/probe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--extra", default=None, help="npz of realistic samples to mix in (EXPERIMENTS #13)")
    ap.add_argument("--extra-val-rooms", type=int, default=1, help="rooms of --extra held out for validation")
    ap.add_argument("--extra-eval", default=None, help="npz to evaluate after training (e.g. held-out rooms)")
    args = ap.parse_args()
    train(args.frames, args.epochs, Path(args.out), args.seed, device=args.device, extra=args.extra,
          extra_val_rooms=args.extra_val_rooms, extra_eval=args.extra_eval)


if __name__ == "__main__":
    main()
