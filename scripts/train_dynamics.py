"""Train the learned state-dynamics MLP on logged episodes and report open-loop error.

Examples:
  python scripts/train_dynamics.py --data episodes/train --out models/dynamics_mlp.npz
  python scripts/train_dynamics.py --data episodes/train --episodes 50 --iters 1500
"""

from __future__ import annotations

import argparse

import numpy as np

from sandbox.data.dataset import load_episodes
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.dynamics.learned_state import LearnedStateDynamics
from sandbox.dynamics.train_mlp import TrainConfig, open_loop_errors, train
from sandbox.env.car import CarParams


def episode_bicycle(ep):
    """Ground-truth physics with the episode's own car parameters (noise can't be predicted)."""
    params = {k: v for k, v in ep.meta["car"].items() if "noise" not in k}
    return BicycleDynamics(CarParams(**params))


def split(eps, val_frac=0.1, seed=0):
    idx = np.random.default_rng(seed).permutation(len(eps))
    n_val = max(1, int(round(val_frac * len(eps))))
    return [eps[i] for i in idx[n_val:]], [eps[i] for i in idx[:n_val]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="episodes/train")
    ap.add_argument("--val-data", help="held-out episodes (default: 10%% of --data)")
    ap.add_argument("--episodes", type=int, help="use only the first N training episodes")
    ap.add_argument("--out", default="models/dynamics_mlp.npz")
    ap.add_argument("--iters", type=int, default=TrainConfig.iters)
    ap.add_argument("--hidden", type=int, default=TrainConfig.hidden)
    args = ap.parse_args()

    eps = load_episodes(args.data)
    if args.val_data:
        train_eps, val_eps = eps, load_episodes(args.val_data)
    else:
        train_eps, val_eps = split(eps)
    if args.episodes:
        train_eps = train_eps[: args.episodes]
    print(f"train: {len(train_eps)} episodes ({sum(len(e.applied) for e in train_eps)} steps), "
          f"val: {len(val_eps)} episodes")
    meta = train(train_eps, TrainConfig(iters=args.iters, hidden=args.hidden), CarParams().max_steer, args.out)
    print(f"saved {args.out} ({meta['train_s']:.0f}s)")

    print("\nopen-loop error on held-out episodes (mean position error m / heading error deg):")
    rows = {"mlp (learned)": open_loop_errors(LearnedStateDynamics(args.out), val_eps),
            "bicycle (true physics + params, reference)": open_loop_errors(episode_bicycle, val_eps)}
    for name, r in rows.items():
        print(f"  {name:42s} 0.5s {r['pos_0.5s']:.3f} m / {r['head_0.5s']:4.1f}°   "
              f"1s {r['pos_1.0s']:.3f} m / {r['head_1.0s']:4.1f}°   2s {r['pos_2.0s']:.3f} m / {r['head_2.0s']:4.1f}°"
              f"   ({r['n_starts']} starts)")


if __name__ == "__main__":
    main()
