"""Re-read stored imagined frames with another probe (EXPERIMENTS #15): teacher shards made with --keep-imagined keep
Cosmos's futures at probe size, so a better probe (e.g. models/probe_real.pt for realistic rooms) can replace the
teacher readings without re-running Cosmos.

    python scripts/distill_relabel.py --data outputs/distill/teacher_v3 --probe models/probe_real.pt
"""

import argparse
import glob

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--probe", required=True)
    args = ap.parse_args()
    import torch

    from sandbox.probe import ClearanceProbe

    probe = ClearanceProbe(args.probe, device="cuda" if torch.cuda.is_available() else "cpu")
    for f in sorted(glob.glob(f"{args.data}/shard_*.npz")):
        d = dict(np.load(f))
        if "imagined" not in d:
            raise SystemExit(f"{f} has no imagined frames (make it with --keep-imagined)")
        old = d["teacher"]
        d["teacher"] = np.stack([probe.outputs(im) for im in d["imagined"]]).astype(np.float32)
        d["teacher_probe"] = np.array(args.probe)
        np.savez_compressed(f, **d)
        print(f"{f}: teacher readings re-read with {args.probe} (mean change "
              f"{np.abs(d['teacher'] - old).mean():.3f} m)", flush=True)


if __name__ == "__main__":
    main()
