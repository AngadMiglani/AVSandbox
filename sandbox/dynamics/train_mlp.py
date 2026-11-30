"""Training and open-loop evaluation for the learned state-dynamics MLP.

Training is multi-step: each window of L steps is rolled out autoregressively from its first
state (the model's own predicted speed feeds the next step), with losses on the per-step
body-frame motion *and* on the integrated pose. One-step training alone tends to drift over
a 2 s planning horizon.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sandbox.data.dataset import HIST, Episode, body_deltas, features, history_windows, make_windows
from sandbox.dynamics.base import DynamicsModel, Observation
from sandbox.env.car import CarState, wrap_angle


@dataclass
class TrainConfig:
    hidden: int = 128
    layers: int = 2
    window: int = 20  # steps per training window (1 s)
    stride: int = 2
    batch: int = 256
    iters: int = 3000
    lr: float = 2e-3
    pose_weight: float = 0.1
    pose_scale: float = 0.05  # m; pose errors are measured in units of this
    seed: int = 0


def train(train_eps: list[Episode], cfg: TrainConfig, max_steer: float, out_path: str | Path,
          verbose: bool = True) -> dict:
    import torch
    from torch import nn

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    w = make_windows(train_eps, cfg.window, cfg.stride)
    if len(w["v0"]) == 0:
        raise ValueError("no training windows (episodes too short?)")

    # normalization from one-step data
    feats = np.concatenate([features(ep.states[:-1, 3], history_windows(ep.applied)) for ep in train_eps])
    targs = np.concatenate([body_deltas(ep.states) for ep in train_eps])
    in_mean, in_std = feats.mean(0), feats.std(0) + 1e-6
    out_mean, out_std = targs.mean(0), targs.std(0) + 1e-6

    dims = [1 + 2 * HIST] + [cfg.hidden] * cfg.layers + [4]
    mods = []
    for i in range(len(dims) - 1):
        mods.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            mods.append(nn.SiLU())
    net = nn.Sequential(*mods)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.iters)

    T = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    im, isd, om, osd = T(in_mean), T(in_std), T(out_mean), T(out_std)
    V0, HI, DE, PO = T(w["v0"]), T(w["hist"]), T(w["deltas"]), T(w["poses"])
    n = len(V0)
    t0 = time.perf_counter()
    for it in range(cfg.iters):
        idx = torch.as_tensor(rng.integers(0, n, cfg.batch))
        v, hist, deltas, poses = V0[idx], HI[idx], DE[idx], PO[idx]
        x = torch.zeros_like(v)
        y = torch.zeros_like(v)
        h = torch.zeros_like(v)
        l_delta = l_pose = 0.0
        for k in range(cfg.window):
            f = torch.cat([v[:, None], hist[:, k].reshape(len(v), -1)], dim=1)
            pred_n = net((f - im) / isd)
            l_delta = l_delta + ((pred_n - (deltas[:, k] - om) / osd) ** 2).mean()
            d = pred_n * osd + om
            c, s = torch.cos(h), torch.sin(h)
            x = x + d[:, 0] * c - d[:, 1] * s
            y = y + d[:, 0] * s + d[:, 1] * c
            h = h + d[:, 2]
            v = v + d[:, 3]
            err = (x - poses[:, k + 1, 0]) ** 2 + (y - poses[:, k + 1, 1]) ** 2
            l_pose = l_pose + (err / cfg.pose_scale**2).mean()
        loss = (l_delta + cfg.pose_weight * l_pose) / cfg.window
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if verbose and (it % 500 == 0 or it == cfg.iters - 1):
            print(f"    iter {it:5d}  loss {loss.item():.4f}  ({time.perf_counter() - t0:.0f}s)")

    # export to numpy
    linears = [m for m in net if isinstance(m, nn.Linear)]
    arrays = {}
    for i, lin in enumerate(linears):
        arrays[f"W{i}"] = lin.weight.detach().numpy().T.astype(np.float64)
        arrays[f"b{i}"] = lin.bias.detach().numpy().astype(np.float64)
    meta = dict(config=asdict(cfg), n_episodes=len(train_eps), n_windows=int(n),
                n_steps=int(sum(len(ep.applied) for ep in train_eps)), train_s=time.perf_counter() - t0)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, in_mean=in_mean, in_std=in_std, out_mean=out_mean, out_std=out_std, hist=HIST,
             max_steer=max_steer, meta=json.dumps(meta), **arrays)
    return meta


def open_loop_errors(model, eps: list[Episode], horizons=(10, 20, 40), every: int = 10,
                     hist_len: int = 8) -> dict[str, float]:
    """Predicted vs. logged trajectory, open loop, from many start points in held-out episodes.

    Feeds the model the *applied* commands that actually happened, so this measures the model,
    not the planner. `model` is a DynamicsModel, or a function episode -> DynamicsModel (e.g. a
    bicycle model with that episode's car parameters). Returns mean position error (m) and
    heading error (deg) at each horizon.
    """
    H = max(horizons)
    pos_err = {k: [] for k in horizons}
    head_err = {k: [] for k in horizons}
    for ep in eps:
        m: DynamicsModel = model(ep) if callable(model) and not hasattr(model, "predict") else model
        T = len(ep.applied)
        starts = list(range(0, T - H + 1, every))
        if not starts:
            continue
        for k0 in starts:
            st = ep.states[k0]
            steer = ep.steer[k0] if ep.steer is not None else 0.0
            hist = np.concatenate([np.zeros((hist_len, 2)), ep.applied[:k0]])[-hist_len:]
            obs = Observation(CarState(st[0], st[1], st[2], st[3], steer), None, 0.0, action_history=hist)
            pred = m.predict(obs, ep.applied[k0: k0 + H][None]).states[0]
            for k in horizons:
                true = ep.states[k0 + k]
                pos_err[k].append(np.hypot(pred[k - 1, 0] - true[0], pred[k - 1, 1] - true[1]))
                head_err[k].append(abs(np.degrees(wrap_angle(pred[k - 1, 2] - true[2]))))
    out = {}
    for k in horizons:
        out[f"pos_{k * 0.05:.1f}s"] = float(np.mean(pos_err[k])) if pos_err[k] else float("nan")
        out[f"head_{k * 0.05:.1f}s"] = float(np.mean(head_err[k])) if head_err[k] else float("nan")
    out["n_starts"] = len(pos_err[horizons[0]])
    return out
