"""Compare driving conditions on the same tasks, with statistics (EXPERIMENTS #16).

    python scripts/compare_runs.py outputs/bench/reactive outputs/bench/distilled outputs/bench/distilled_now05 \
        --baseline reactive

Each argument is a camera_only.py --out folder (results.json); its folder name labels the condition. Reports per
condition: success, collisions, timeouts with Wilson 95% intervals, mean time to goal; and against the baseline, on
the tasks both ran (paired): how many tasks only one of them solved, and the exact McNemar p-value (two-sided binomial
test on those discordant tasks). With 50 tasks, a 10-point difference is roughly the smallest that can reach p < 0.05.
"""

from __future__ import annotations

import argparse
import json
from math import comb, sqrt
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar: b = tasks only A solved, c = tasks only B solved."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def load(folder: str) -> dict[str, dict]:
    rows = json.loads(Path(folder, "results.json").read_text())
    return {r["room"]: r for r in rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--baseline", default=None, help="folder name of the condition to compare against")
    ap.add_argument("--out", default=None, help="also write the table as markdown here")
    args = ap.parse_args()
    runs = {Path(f).name: load(f) for f in args.runs}
    lines = ["| condition | tasks | success (95% CI) | collisions | timeouts | mean time to goal |",
             "|---|---|---|---|---|---|"]
    for name, rows in runs.items():
        n = len(rows)
        k = sum(r["success"] for r in rows.values())
        col = sum(r["collided"] for r in rows.values())
        to = sum(r["timeout"] for r in rows.values())
        lo, hi = wilson(k, n)
        t = [r["sim_seconds"] for r in rows.values() if r["success"]]
        lines.append(f"| {name} | {n} | {k}/{n} = {k / max(n, 1):.0%} ({lo:.0%}-{hi:.0%}) | {col} | {to} | "
                     f"{sum(t) / len(t):.1f} s |" if t else f"| {name} | {n} | {k}/{n} (0%-{hi:.0%}) | {col} | {to} | - |")
    if args.baseline:
        base = runs[args.baseline]
        lines += ["", f"Paired against **{args.baseline}** (same tasks):", "",
                  "| condition | shared tasks | only it solved | only baseline solved | McNemar p |", "|---|---|---|---|---|"]
        for name, rows in runs.items():
            if name == args.baseline:
                continue
            shared = sorted(set(rows) & set(base))
            b = sum(rows[t]["success"] and not base[t]["success"] for t in shared)
            c = sum(base[t]["success"] and not rows[t]["success"] for t in shared)
            lines.append(f"| {name} | {len(shared)} | {b} | {c} | {mcnemar_exact(b, c):.3f} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
