"""Compare clearance probes on a labelled frame set (EXPERIMENTS #13), e.g. held-out realistic rooms.

    python scripts/render/eval_probe.py <eval.npz> models/probe.pt models/probe_real.pt [--out table.json]

<eval.npz> from scripts/render/probe_room_data.py (X: 160x96 frames, Y: 9 rays + front clearance, room). Prints
sandbox.probe.metrics per probe, overall and per room.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sandbox.probe import ClearanceProbe, metrics, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("probes", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = np.load(a.data)
    X, Y, R = d["X"], d["Y"], d["room"]
    rows = []
    for path in a.probes:
        probe = ClearanceProbe(path, device=a.device)
        P = predict(probe.model, X, a.device)
        for room in ["all"] + sorted(set(R.tolist())):
            sel = np.ones(len(Y), bool) if room == "all" else R == room
            rows.append(dict(probe=path, room=room, n=int(sel.sum()), **metrics(P[sel], Y[sel])))
    print(f"{'probe':28s} {'room':20s} {'n':>5s} {'ray MAE':>8s} {'clear MAE':>9s} {'near-wall':>9s} {'danger recall':>13s} "
          f"{'false alarm':>11s}")
    for r in rows:
        print(f"{Path(r['probe']).name:28s} {r['room']:20s} {r['n']:5d} {100 * r['ray_mae_m']:6.1f}cm {100 * r['clear_mae_m']:7.1f}cm "
              f"{100 * (r['clear_mae_near_m'] or 0):7.1f}cm {r['danger_recall'] if r['danger_recall'] is not None else float('nan'):13.2f} "
              f"{r['false_alarm']:11.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
