"""Train the distilled student (EXPERIMENTS #15) on teacher shards, and score it where it matters.

    python scripts/train_student.py --data outputs/distill/teacher_v2 --target teacher --out models/student_v2.pt
    python scripts/train_student.py --data outputs/distill/teacher_v2 --target gt --out models/student_gt.pt   # control

Validation is on held-out start views (never trained on). Reported against the EXACT readings (gt) whatever the
training target, plus crash detection: a plan is predicted to crash if its readings, placed at the poses they'd be
seen from, come within 2 cm of the car's disc cover (the planner's own check). Compared for: the student, the
teacher itself (Cosmos's imagined frames read by the probe), and the exact readings (the best any reader can do).
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

from sandbox.dynamics.base import Observation
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.dynamics.distilled import FRAMES, STRIDE, build_student, relative_poses
from sandbox.env.car import CarParams, CarState
from sandbox.probe import N_RAYS, RENDER


def load(dirs: list[str]):
    parts = [np.load(f) for d in dirs for f in sorted(glob.glob(f"{d}/shard_*.npz"))]
    if not parts:
        raise FileNotFoundError(f"no shard_*.npz under {dirs}")
    return {k: np.concatenate([p[k] for p in parts]) for k in ["frame0", "state0", "actions", "teacher", "gt",
                                                                "collides", "seed"]}


def paths(d, car):
    """(S, K, F, 5) states at the future frame times, from the bicycle model (as DistilledDynamics computes them)."""
    model, out = BicycleDynamics(car), []
    for s0, acts in zip(d["state0"], d["actions"]):
        obs = Observation(state=CarState.from_array(s0), image=None, t=0.0, action_history=np.zeros((1, 2)))
        p = model.predict(obs, acts).states
        out.append(p[:, np.arange(STRIDE - 1, p.shape[1], STRIDE)[:FRAMES]])
    return np.stack(out)


def predicted_crash(readings, P, car, hit_m: float = 0.02) -> np.ndarray:
    """(S, K) bool: obstacle points from the readings along each path come within hit_m of the disc cover."""
    from sandbox.dynamics.reactive import disc_clearance, ray_points

    S, K = readings.shape[:2]
    out = np.zeros((S, K), bool)
    for i in range(S):
        for k in range(K):
            pts = [ray_points(readings[i, k, j, :N_RAYS], P[i, k, j], RENDER) for j in range(P.shape[2])]
            out[i, k] = disc_clearance(P[i, k], np.concatenate(pts), car).min() < hit_m
    return out


def crash_scores(pred, true) -> dict:
    tp, fp = int((pred & true).sum()), int((pred & ~true).sum())
    fn, tn = int((~pred & true).sum()), int((~pred & ~true).sum())
    return dict(accuracy=(tp + tn) / max(pred.size, 1), crash_recall=tp / max(tp + fn, 1),
                false_alarm=fp / max(fp + tn, 1), crashes=tp + fn, plans=pred.size)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--target", choices=["teacher", "gt"], default="teacher")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-starts", type=int, default=0,
                    help="data scaling: train on only this many start views (validation set unchanged)")
    ap.add_argument("--val-starts", type=int, default=150, help="fixed validation size (same views at any --max-starts)")
    ap.add_argument("--blind", action="store_true",
                    help="control: zero the plan input, so the student sees only the current frame (EXPERIMENTS #16)")
    ap.add_argument("--out", default="models/student.pt")
    args = ap.parse_args()

    import torch

    car = CarParams()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    d = load(args.data)
    S, K = d["actions"].shape[:2]
    P = paths(d, car)  # (S, K, F, 5)
    poses = np.stack([relative_poses(s0, p) for s0, p in zip(d["state0"], P)]).astype(np.float32)  # (S, K, F, 4)
    if args.blind:
        poses[:] = 0.0
    Y = d[args.target].astype(np.float32)  # (S, K, F, 10)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(S)
    n_val = args.val_starts or max(1, int(round(args.val_frac * S)))
    val, tr = order[:n_val], order[n_val:]
    if args.max_starts:
        tr = tr[: args.max_starts]
    y_mean, y_std = Y[tr].reshape(-1, Y.shape[-1]).mean(0), Y[tr].reshape(-1, Y.shape[-1]).std(0) + 1e-6

    imgs = torch.as_tensor(d["frame0"], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0  # (S, 3, 96, 160)
    X_pose = torch.as_tensor(poses)
    Yn = torch.as_tensor((Y - y_mean) / y_std)
    pairs = np.array([(i, k) for i in tr for k in range(K)])
    net = build_student().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    print(f"{S} start views x {K} plans ({len(tr)} train / {len(val)} val starts), target={args.target}, on {dev}",
          flush=True)
    t0 = time.perf_counter()

    def predict(idx):
        net.eval()
        out = []
        with torch.no_grad():
            for i in idx:
                y = net(imgs[i:i + 1].expand(K, -1, -1, -1).to(dev), X_pose[i].to(dev))
                out.append(y.cpu().numpy() * y_std + y_mean)
        net.train()
        return np.stack(out)

    for ep in range(args.epochs):
        rng.shuffle(pairs)
        losses = []
        for b in range(0, len(pairs), args.batch):
            i, k = pairs[b:b + args.batch, 0], pairs[b:b + args.batch, 1]
            y = net(imgs[i].to(dev), X_pose[i, k].to(dev))
            loss = torch.nn.functional.smooth_l1_loss(y, Yn[i, k].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        if ep % 5 == 4 or ep == args.epochs - 1:
            pv = predict(val)
            gt = d["gt"][val]
            print(f"epoch {ep + 1:3d}  loss {np.mean(losses):.4f}  val vs exact: rays "
                  f"{np.abs(pv[..., :N_RAYS] - gt[..., :N_RAYS]).mean():.3f} m, front "
                  f"{np.abs(pv[..., N_RAYS] - gt[..., N_RAYS]).mean():.3f} m  ({time.perf_counter() - t0:.0f}s)",
                  flush=True)

    pv = predict(val)
    true = d["collides"][val].astype(bool)
    Pv = P[val]
    res = dict(target=args.target, data=args.data, starts=int(S), val_starts=int(len(val)), blind=bool(args.blind))
    for name, R in [("student", pv), ("teacher (imagined frames)", d["teacher"][val]), ("exact readings", d["gt"][val])]:
        res[name] = dict(ray_mae_m=float(np.abs(R[..., :N_RAYS] - d["gt"][val][..., :N_RAYS]).mean()),
                         front_mae_m=float(np.abs(R[..., N_RAYS] - d["gt"][val][..., N_RAYS]).mean()),
                         **crash_scores(predicted_crash(R, Pv, car), true))
        r = res[name]
        print(f"{name:26s} rays {r['ray_mae_m']:.3f} m  front {r['front_mae_m']:.3f} m  crash recall "
              f"{r['crash_recall']:.2f}  false alarms {r['false_alarm']:.2f}  accuracy {r['accuracy']:.2f}", flush=True)
    t = time.perf_counter()
    with torch.no_grad():
        net.eval()
        for _ in range(10):
            net(imgs[:1].expand(64, -1, -1, -1).to(dev), X_pose[0].repeat(6, 1, 1)[:64].to(dev))
    res["ms_per_64_candidates"] = (time.perf_counter() - t) / 10 * 1000
    print(f"speed: {res['ms_per_64_candidates']:.1f} ms for 64 candidates on {dev}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=net.state_dict(), y_mean=y_mean, y_std=y_std, meta=res, blind=bool(args.blind)), out)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
