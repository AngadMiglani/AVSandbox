"""Fixed evaluation set: rooms x seeds x goals -> one results table comparing agents.

Agents are MPC (planner method x dynamics model) or learned policies (PPO). See
sandbox/evaluation.py for how tasks are built.

Examples:
  python scripts/evaluate.py                          # 50 runs, MPPI + random shooting, bicycle model
  python scripts/evaluate.py --runs 20 --methods mppi
  python scripts/evaluate.py --methods mppi --models bicycle mlp ppo:outputs/ppo/nav/final.zip
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sandbox.evaluation import EVAL_NOISE, evaluate, label, make_tasks, summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--methods", nargs="+", default=["mppi", "random"])
    ap.add_argument("--models", nargs="+", default=["bicycle"],
                    help="bicycle | mlp | path/to/model.npz | ppo:path/to/policy.zip")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--max-steps", type=int, default=900, help="per-episode limit (20 Hz), default 45 s")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    tasks = make_tasks(args.runs)
    results, per_room = {}, {}
    combos = [(m, model) for model in args.models for m in (["-"] if model.startswith("ppo:") else args.methods)]
    for method, model in combos:
        t0 = time.perf_counter()
        rows = evaluate(method, model, tasks, not args.no_noise, args.max_steps, not args.quiet)
        key = label(method, model)
        results[key] = summarize(rows) | {"wall_s": time.perf_counter() - t0, "rows": rows}
        per_room[key] = {room: summarize([r for r in rows if r["room"] == room])
                         for room in dict.fromkeys(r["room"] for r in rows)}

    lines = ["| agent | runs | success | collision | timeout | time to goal (s) | plan ms (mean / max) |",
             "|---|---|---|---|---|---|---|"]
    for key, s in results.items():
        lines.append(f"| {key} | {s['runs']} | {s['success']:.0%} | {s['collision']:.0%} | {s['timeout']:.0%} | "
                     f"{s['time_to_goal']:.1f} | {s['plan_ms']:.1f} / {s['plan_ms_max']:.1f} |")
    lines += ["", "Success by room:", "",
              "| agent | " + " | ".join(next(iter(per_room.values())).keys()) + " |",
              "|---|" + "---|" * len(next(iter(per_room.values())))]
    for key, rooms in per_room.items():
        lines.append(f"| {key} | " + " | ".join(f"{s['success']:.0%} ({s['runs']})" for s in rooms.values()) + " |")
    table = "\n".join(lines)
    print("\n" + table)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / f"eval-{stamp}.md").write_text(
        f"# Evaluation {stamp}\n\nnoise={'off' if args.no_noise else EVAL_NOISE}\n\n{table}\n")
    (out / f"eval-{stamp}.json").write_text(json.dumps(results, indent=1, default=float))
    print(f"\nwrote {out}/eval-{stamp}.md and .json")


if __name__ == "__main__":
    main()
