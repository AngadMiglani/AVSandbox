"""The "watch it learn" experiment: closed-loop success vs. amount of training data.

For each training-set size, train a fresh MLP on the first N episodes, then measure:
  - closed-loop: MPPI + that model on the fixed evaluation tasks (same as evaluate.py)
  - open-loop: position error at 1 s and 2 s on held-out episodes
The ground-truth bicycle model is evaluated once as the reference ceiling.

Writes outputs/data_scaling.json, outputs/data_scaling.md and docs/figures/data_scaling.png.

Example:
  python scripts/data_scaling.py --sizes 5 10 20 40 80 160 360 --runs 50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from train_dynamics import episode_bicycle  # noqa: E402

from sandbox.data.dataset import load_episodes  # noqa: E402
from sandbox.evaluation import evaluate, make_tasks, summarize  # noqa: E402
from sandbox.dynamics.learned_state import LearnedStateDynamics  # noqa: E402
from sandbox.dynamics.train_mlp import TrainConfig, open_loop_errors, train  # noqa: E402
from sandbox.env.car import CarParams  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated)
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def plot(results: dict, ref: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = [r["episodes"] for r in results]
    steps = [r["steps"] for r in results]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s}\n({st / 20 / 60:.0f} min)" if st >= 1200 else f"{s}\n({st / 20:.0f} s)"
                            for s, st in zip(sizes, steps)], fontsize=8, color=INK_2)
        ax.minorticks_off()
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=8)
        ax.set_xlabel("training episodes (minutes of driving)", fontsize=9, color=INK_2)

    succ = [100 * r["closed_loop"]["success"] for r in results]
    a1.plot(sizes, succ, color=BLUE, linewidth=2, marker="o", markersize=5, label="MPPI + learned MLP")
    a1.axhline(100 * ref["closed_loop"]["success"], color=ORANGE, linewidth=2, linestyle=(0, (5, 3)),
               label="MPPI + true physics (reference)")
    a1.set_ylim(0, 105)
    a1.set_title("Closed-loop success rate (%)", fontsize=10, color=INK, loc="left")
    a1.text(sizes[-1], succ[-1] - 6, "learned MLP", color=INK, fontsize=8, ha="right", va="top")
    a1.text(sizes[0], 100 * ref["closed_loop"]["success"] + 1.5, "true physics", color=INK, fontsize=8,
            ha="left", va="bottom")

    err = [100 * r["open_loop"]["pos_2.0s"] for r in results]
    a2.plot(sizes, err, color=BLUE, linewidth=2, marker="o", markersize=5, label="learned MLP")
    a2.axhline(100 * ref["open_loop"]["pos_2.0s"], color=ORANGE, linewidth=2, linestyle=(0, (5, 3)),
               label="true physics (reference)")
    a2.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator

    a2.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50]))
    a2.yaxis.set_minor_locator(NullLocator())
    a2.set_yticklabels(["2", "5", "10", "20", "50"])
    a2.set_ylim(1.5, 80)
    a2.set_title("Open-loop position error after 2 s (cm, held-out episodes)", fontsize=10, color=INK, loc="left")
    a2.text(sizes[-1], err[-1] * 1.25, "learned MLP", color=INK, fontsize=8, ha="right", va="bottom")
    a2.text(sizes[-1], 100 * ref["open_loop"]["pos_2.0s"] * 1.12, "true physics", color=INK, fontsize=8,
            ha="right", va="bottom")

    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="episodes/train")
    ap.add_argument("--val-data", default="episodes/val")
    ap.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20, 40, 80, 160, 400])
    ap.add_argument("--runs", type=int, default=50, help="closed-loop evaluation tasks")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--figure", default="docs/figures/data_scaling.png")
    ap.add_argument("--replot", action="store_true", help="only redraw the figure from <out>/data_scaling.json")
    args = ap.parse_args()
    if args.replot:
        saved = json.loads((Path(args.out) / "data_scaling.json").read_text())
        plot(saved["results"], saved["reference"], Path(args.figure))
        print(f"wrote {args.figure}")
        return

    train_all = load_episodes(args.data)
    order = np.random.default_rng(0).permutation(len(train_all))  # nested subsets: N=10 contains N=5
    train_all = [train_all[i] for i in order]
    val = load_episodes(args.val_data)
    tasks = make_tasks(args.runs)
    out = Path(args.out)
    (out / "scaling_models").mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ref = dict(closed_loop=summarize(evaluate("mppi", "bicycle", tasks, True, 900, False)),
               open_loop=open_loop_errors(episode_bicycle, val))
    print(f"reference (true physics): success {ref['closed_loop']['success']:.0%}, "
          f"2 s error {100 * ref['open_loop']['pos_2.0s']:.1f} cm")

    results = []
    for n in args.sizes:
        n = min(n, len(train_all))
        subset = train_all[:n]
        path = out / "scaling_models" / f"mlp_{n:04d}.npz"
        meta = train(subset, TrainConfig(iters=args.iters), CarParams().max_steer, path, verbose=False)
        ol = open_loop_errors(LearnedStateDynamics(path), val)
        cl = summarize(evaluate("mppi", str(path), tasks, True, 900, False))
        results.append(dict(episodes=n, steps=meta["n_steps"], open_loop=ol, closed_loop=cl))
        print(f"{n:4d} episodes ({meta['n_steps']:6d} steps): success {cl['success']:4.0%}  "
              f"collision {cl['collision']:4.0%}  2 s error {100 * ol['pos_2.0s']:6.1f} cm  "
              f"[{time.perf_counter() - t0:.0f}s]")

    (out / "data_scaling.json").write_text(json.dumps(dict(reference=ref, results=results), indent=1, default=float))
    lines = ["| training episodes | minutes of driving | success | collision | timeout | open-loop error 1 s (cm) | "
             "open-loop error 2 s (cm) |", "|---|---|---|---|---|---|---|"]
    for r in results:
        c, o = r["closed_loop"], r["open_loop"]
        lines.append(f"| {r['episodes']} | {r['steps'] / 20 / 60:.1f} | {c['success']:.0%} | {c['collision']:.0%} | "
                     f"{c['timeout']:.0%} | {100 * o['pos_1.0s']:.1f} | {100 * o['pos_2.0s']:.1f} |")
    c, o = ref["closed_loop"], ref["open_loop"]
    lines.append(f"| true physics (reference) | – | {c['success']:.0%} | {c['collision']:.0%} | {c['timeout']:.0%} | "
                 f"{100 * o['pos_1.0s']:.1f} | {100 * o['pos_2.0s']:.1f} |")
    table = "\n".join(lines)
    (out / "data_scaling.md").write_text(table + "\n")
    print("\n" + table)
    plot(results, ref, Path(args.figure))
    print(f"\nwrote {args.figure}, {out}/data_scaling.json, {out}/data_scaling.md")


if __name__ == "__main__":
    main()
