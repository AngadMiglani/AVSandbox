"""Make training data for, train and score the occupancy world model (EXPERIMENTS #21).

    python -m sandbox.worldmodel.train_occ data --n 20000 --out outputs/occ/sim_train --seed 0 --workers 32      # CPU
    python -m sandbox.worldmodel.train_occ data --n 1000 --out outputs/occ/sim_val --seed 900000 --workers 32
    python -m sandbox.worldmodel.train_occ train --data outputs/occ/sim_train --val outputs/occ/sim_val --out outputs/occ/v1

One sample: a random room with 0-4 things moving in it (balls going back and forth, walkers that wander, stop and turn),
the car driving at random, and its surround scans for 0.8 s of past and 2 s of future. Only geometry is simulated (no
pictures). Labels are the future scans: hit = occupied, seen empty = free, not seen = no loss.

Score (on cells that CHANGE, where a static assumption is wrong): of the cells that become occupied, how many are
predicted (recall); of the cells predicted to become occupied, how many are (precision). "copy now" scores 0 on both by
construction. --history 1 trains the same network on one scan only (repeated): the control for "does the past matter".
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sandbox.env.car import STATE_DIM, CarParams, bicycle_step
from sandbox.perception.surround import RAY_ANGLE, RIG, SCAN_RANGE, VIEW_ANGLES, next_waves, to_world, wave_error
from sandbox.worldmodel.occupancy import FUTURE, N, PAST, rasterize

DT = 0.1
T_PAST = PAST  # scans at -0.8 ... 0 s
K_FUTURE = np.round(FUTURE / DT).astype(int)  # offsets (in scans) of the predicted times
T_ALL = T_PAST + int(K_FUTURE[-1])


def circles_raycast(o: np.ndarray, ang: np.ndarray, centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """(R,) distance from o to the nearest of some circles, inf if none."""
    if len(centers) == 0:
        return np.full(len(ang), np.inf)
    d = np.stack([np.cos(ang), np.sin(ang)], 1)
    oc = o - centers
    b = d @ oc.T
    disc = b**2 - ((oc**2).sum(1) - radii**2)
    t = np.where(disc >= 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
    return np.where(t > 0, t, np.inf).min(1)


def mover_tracks(room, rng, n: int, steps: int, near: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(steps, n, 2) centers at 10 Hz and (n,) radii. Balls keep their speed and bounce; walkers wander and pause."""
    centers, radii = [], []
    for _ in range(n):
        r = rng.uniform(0.06, 0.28)
        for _ in range(40):
            p = near + rng.uniform(-3, 3, 2)
            if (p > 0).all() and (p < np.array(room.size)).all() and room.sdf(p[None])[0] > r + 0.03 and \
                    np.linalg.norm(p - near) > r + 0.35:
                break
        else:
            continue
        walker = rng.random() < 0.4
        v, h = rng.uniform(0.15, 1.2) if walker else rng.uniform(0.2, 0.8), rng.uniform(-np.pi, np.pi)
        go, tr = True, []
        for _ in range(steps):
            tr.append(p.copy())
            if walker:
                h += rng.normal(0, 0.12)
                if rng.random() < 0.03:
                    go = not go
            q = p + (v * DT if go else 0.0) * np.array([np.cos(h), np.sin(h)])
            if room.sdf(q[None])[0] < r + 0.02:
                h = h + np.pi + (rng.normal(0, 0.6) if walker else 0.0)  # turn around / bounce back
            else:
                p = q
        centers.append(tr)
        radii.append(r)
    if not centers:
        return np.zeros((steps, 0, 2)), np.zeros(0)
    return np.transpose(np.array(centers), (1, 0, 2)), np.array(radii)


def sequence(seed: int, room=None) -> tuple[np.ndarray, np.ndarray]:
    """One sequence: (T_ALL, 256) exact ranges (m) and (T_ALL, STATE_DIM) car states at 10 Hz."""
    from sandbox.env.room import list_rooms, load_room, random_room
    from sandbox.planner.sampler import smooth_noise

    rng = np.random.default_rng([seed, 21])
    car = CarParams()
    names = list_rooms()
    room = random_room(rng, car) if rng.random() < 0.8 else load_room(names[rng.integers(len(names))])
    W, H = room.size
    while True:
        s = np.array([rng.uniform(0.2, W - 0.2), rng.uniform(0.2, H - 0.2), rng.uniform(-np.pi, np.pi), 0.0, 0.0])
        if room.sdf(s[None, :2])[0] > 0.2 and not room.collides(s, car):
            break
    s[3] = rng.uniform(-0.3, 0.8)
    centers, radii = mover_tracks(room, rng, rng.integers(0, 5), T_ALL, s[:2])
    cmds = np.clip(smooth_noise(rng, 1, 2 * T_ALL, 7, (0.7, 0.5))[0] + [0.0, 0.25], -1, 1)
    states, ranges = np.empty((T_ALL, STATE_DIM)), np.empty((T_ALL, len(RAY_ANGLE)), np.float32)
    for k in range(T_ALL):
        states[k] = s
        for v, (_, x, y, yaw) in enumerate(RIG):
            o = to_world(np.array([x, y]), s)
            ang = s[2] + np.radians(yaw) + VIEW_ANGLES
            r = np.minimum(room.raycast(o, ang, SCAN_RANGE), circles_raycast(o, ang, centers[k], radii))
            ranges[k, v * len(ang): (v + 1) * len(ang)] = np.minimum(r, SCAN_RANGE)
        for j in (0, 1):
            nxt = bicycle_step(s, cmds[2 * k + j], car)
            if room.collides(nxt, car):
                nxt = np.array([*s[:3], 0.0, s[4]])
            s = nxt
    return ranges, states


def make_data(n: int, seed: int, out: Path, workers: int):
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(sequence, range(seed, seed + n), chunksize=16))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "seq.npz", ranges=np.stack([r for r, _ in res]).astype(np.float32),
                        states=np.stack([s for _, s in res]))
    print(f"{n} sequences in {time.perf_counter() - t0:.0f}s -> {out / 'seq.npz'}")


def photo_errors(ranges: np.ndarray, angles: np.ndarray, dt: float, most: float, rng) -> np.ndarray:
    """(T, R) scans dt apart, wrong the way distances read from photos are: whole directions too near or too far for a
    while, by up to `most` (one sigma, drawn per sample). "Nothing in range" and "no reading" stay."""
    sigma, waves, out = rng.uniform(0, most), None, ranges.copy()
    for k in range(len(ranges)):
        waves = next_waves(waves, dt, rng)
        out[k] = np.where(ranges[k] < 0.97 * SCAN_RANGE, ranges[k] * np.exp(sigma * wave_error(waves, angles)), ranges[k])
    return np.minimum(out, SCAN_RANGE)


class Sequences:
    """torch Dataset: (input (2 PAST, N, N), target (F, N, N) in {0 free, 1 occupied, 2 not seen}, occupied now)."""

    def __init__(self, paths, noise: bool = True, history: int = PAST, limit: int | None = None,
                 range_error: float = 0.0):
        ds = [np.load(Path(p) / "seq.npz") for p in paths]
        self.ranges = np.concatenate([d["ranges"] for d in ds])[:limit]
        self.states = np.concatenate([d["states"] for d in ds])[:limit]
        self.noise, self.history, self.range_error = noise, history, range_error

    def __len__(self):
        return len(self.ranges)

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.noise else i)
        R, S = self.ranges[i].astype(float), self.states[i]
        now = T_PAST - 1
        frame = S[now]
        seen = R[:T_PAST].copy()
        est = S[:T_PAST].copy()
        # what a real sensor does to it: range noise that grows with distance, a per-scan scale error, dropouts, and
        # odometry that drifts a little over the 0.8 s
        sig = rng.uniform(0.0, 0.05)
        hit = seen < 0.97 * SCAN_RANGE
        seen = np.where(hit, seen * (1 + rng.normal(0, 0.02, (T_PAST, 1))) + rng.normal(0, 1, seen.shape) * sig *
                        (0.5 + seen / 2), seen)
        seen = np.where(rng.random(seen.shape) < rng.uniform(0, 0.04), rng.uniform(0.1, SCAN_RANGE, seen.shape), seen)
        seen = np.clip(seen, 0.0, SCAN_RANGE)
        if self.range_error:
            seen = photo_errors(seen, RAY_ANGLE, DT, self.range_error, rng)
        back = np.arange(T_PAST - 1, -1, -1) * DT
        est[:, :2] += back[:, None] * rng.normal(0, 0.02, 2)
        est[:, 2] += back * rng.normal(0, 0.02)
        idx = [max(k, T_PAST - self.history) for k in range(T_PAST)]
        x = np.concatenate([rasterize(seen[k], est[k], frame) for k in idx])
        y = np.full((len(K_FUTURE), N, N), 2, np.uint8)
        for f, dk in enumerate(K_FUTURE):
            h, e = rasterize(R[now + dk], S[now + dk], frame)
            y[f][e > 0] = 0
            y[f][h > 0] = 1
        return x, y, rasterize(R[now], frame, frame)


def evaluate(net, loader, device, threshold: float = 0.5, seen_empty: bool = False) -> dict:
    """On future cells with no surface now: become-occupied recall / precision, with 1 cell (5 cm) of slack.
    seen_empty: only cells seen empty now (real data: otherwise walls that come into view would count as motion)."""
    import torch
    import torch.nn.functional as F

    net.eval()
    tp_r, pos, tp_p, prd = (np.zeros(len(FUTURE)) for _ in range(4))
    with torch.no_grad():
        for x, y, now in loader:
            x, y, now = x.to(device).float(), y.to(device), now.to(device)
            p = torch.sigmoid(net(x)) > threshold
            near_now = F.max_pool2d(now[:, :1].float(), 5, 1, 2) > 0  # already a surface here (2 cells of slack)
            fresh = ~near_now & (now[:, 1:] > 0) if seen_empty else ~near_now
            new = (y == 1) & fresh
            pr = p & fresh & (y != 2)
            grow = lambda m: F.max_pool2d(m.float(), 3, 1, 1) > 0
            tp_r += (new & grow(p)).sum((0, 2, 3)).cpu().numpy()
            pos += new.sum((0, 2, 3)).cpu().numpy()
            tp_p += (pr & grow(y == 1)).sum((0, 2, 3)).cpu().numpy()
            prd += pr.sum((0, 2, 3)).cpu().numpy()
    rec, pre = tp_r / np.maximum(pos, 1), tp_p / np.maximum(prd, 1)
    return dict(times=FUTURE.tolist(), recall=rec.tolist(), precision=pre.tolist(),
                f1=(2 * rec * pre / np.maximum(rec + pre, 1e-9)).tolist())


def train(args):
    import torch
    import torch.nn.functional as F

    from sandbox.worldmodel.occupancy import build_net

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.real:
        from sandbox.worldmodel.real_scans import RealSequences

        tr = RealSequences(args.real, False, True, args.history, range_error=args.range_error)
        va = RealSequences(args.real, True, False, args.history, limit=args.val_limit)
        if args.data:  # one network for both worlds; scored on the real one (and on --val at the end)
            tr = torch.utils.data.ConcatDataset([Sequences(args.data, True, args.history, None, args.range_error), tr])
    else:
        tr, va = Sequences(args.data, True, args.history, None, args.range_error), Sequences(args.val, False, args.history, args.val_limit)
    strict = bool(args.real)
    kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    L = torch.utils.data.DataLoader(tr, args.batch, shuffle=True, drop_last=True, **kw)
    V = torch.utils.data.DataLoader(va, args.batch, **kw)
    net = build_net(args.width).to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev)["state"])
    print(f"{len(tr)} train / {len(va)} val sequences, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, "
          f"history {args.history} scan(s), {dev}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(L), pct_start=0.1)
    hist = []
    for ep in range(args.epochs):
        net.train()
        t0, losses = time.perf_counter(), []
        for x, y, now in L:
            x, y, now = x.to(dev, non_blocking=True).float(), y.to(dev, non_blocking=True), now.to(dev).float()
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                z = net(x)
            t = (y == 1).float()
            # most cells never change; weigh the ones that do (something arrives or leaves) 10x
            was = F.max_pool2d(now[:, :1], 3, 1, 1)
            w = (y != 2).float() * (1 + 9 * ((t > 0) & (was == 0)).float() + 4 * ((t == 0) & (now[:, :1] > 0)).float())
            loss = (F.binary_cross_entropy_with_logits(z.float(), t, reduction="none") * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        row = dict(epoch=ep + 1, loss=float(np.mean(losses)))
        if (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs:
            row.update(evaluate(net, V, dev, seen_empty=strict))
            print(f"epoch {ep + 1:3d} loss {row['loss']:.4f} {time.perf_counter() - t0:.0f}s   moving-cell F1 at "
                  + "  ".join(f"{t:.1f}s {f:.2f}" for t, f in zip(FUTURE, row["f1"]) if round(t * 10) in (4, 10, 20)),
                  flush=True)
        hist.append(row)
        torch.save(dict(state=net.state_dict(), width=args.width, threshold=0.5, history=args.history), out / "occ.pt")
        (out / "history.json").write_text(json.dumps(hist, indent=1))
    best = max((0.2, 0.3, 0.4, 0.5, 0.6, 0.7), key=lambda th: np.mean(evaluate(net, V, dev, th, strict)["f1"]))
    torch.save(dict(state=net.state_dict(), width=args.width, threshold=best, history=args.history), out / "occ.pt")
    final = evaluate(net, V, dev, best, strict)
    (out / "final.json").write_text(json.dumps(dict(threshold=best, **final), indent=1))
    if args.real and args.val:
        W = torch.utils.data.DataLoader(Sequences(args.val, False, args.history, args.val_limit), args.batch, **kw)
        sim = evaluate(net, W, dev, best)
        (out / "final_sim.json").write_text(json.dumps(dict(threshold=best, **sim), indent=1))
        print("on simulated data: F1 " + " ".join(f"{v:.2f}" for v in sim["f1"]), flush=True)
    print(f"threshold {best}: recall " + " ".join(f"{v:.2f}" for v in final["recall"]) + " | precision "
          + " ".join(f"{v:.2f}" for v in final["precision"]), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--n", type=int, default=20000)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--workers", type=int, default=8)
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+")
    t.add_argument("--val", nargs="+")
    t.add_argument("--real", default=None, help="folder of real scans (real_scans.py) instead of --data / --val")
    t.add_argument("--val-limit", type=int, default=2000)
    t.add_argument("--out", required=True)
    t.add_argument("--init", default=None, help="start from this checkpoint (sim -> real fine-tuning)")
    t.add_argument("--history", type=int, default=PAST)
    t.add_argument("--range-error", type=float, default=0.0,
                   help="also train on distances wrong by up to this fraction, the way photo distances are (EXPERIMENTS #25)")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--eval-every", type=int, default=5)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--width", type=int, default=32)
    t.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.cmd == "data":
        make_data(args.n, args.seed, args.out, args.workers)
    else:
        train(args)


if __name__ == "__main__":
    main()
