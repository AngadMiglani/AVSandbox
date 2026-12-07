"""Merge per-task camera_only.py results (one folder per task, from Slurm arrays) into one results.json per condition.

    python scripts/merge_runs.py outputs/movers_bench
    # <root>/<group>/<condition>/task_*/results.json -> <root>/<group>/<condition>/results.json, then prints the
    # compare_runs.py commands for each group

Also prints, per condition, how many collisions were a moving ball running into the car while it stood still.
"""

import argparse
import glob
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    args = ap.parse_args()
    for group in sorted(p for p in Path(args.root).iterdir() if p.is_dir()):
        conds = sorted(p for p in group.iterdir() if p.is_dir())
        for c in conds:
            rows = [r for f in sorted(glob.glob(f"{c}/task_*/results.json")) for r in json.loads(Path(f).read_text())]
            (c / "results.json").write_text(json.dumps(rows, indent=1))
            movers = [r for r in rows if r.get("collided") and any(h.startswith("mover") for h in r.get("hit", []))]
            stopped = [r for r in movers if r.get("hit_speed") is not None and abs(r["hit_speed"]) < 0.05]
            print(f"{group.name}/{c.name}: {len(rows)} tasks; collisions with a moving ball {len(movers)} "
                  f"(of them, the car was standing still: {len(stopped)})")
        base = next((c.name for c in conds if c.name == "reactive"), None)
        print(f"  .venv/bin/python scripts/compare_runs.py {' '.join(str(c) for c in conds)}"
              + (f" --baseline {base}" if base else ""))


if __name__ == "__main__":
    main()
