"""Generate driving clips (832x480 frames at 10 fps + 20 Hz states) in parallel, for fine-tuning Cosmos.

Training clips use seeds 20000+; the zero-shot/eval clips use 5000+, so they never overlap.
  python scripts/make_clips.py --n 2000 --out outputs/cosmos/train_clips --workers 16
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sandbox.data.clips import make_clip


def one(args):
    index, base_seed, out, seconds = args
    path = Path(out) / f"clip_{base_seed + index}.npz"
    if not path.exists():
        make_clip(index, seconds, base_seed=base_seed).save(path)
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="outputs/cosmos/train_clips")
    ap.add_argument("--base-seed", type=int, default=20000)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    jobs = [(i, args.base_seed, args.out, args.seconds) for i in range(args.n)]
    with ProcessPoolExecutor(args.workers) as ex:
        for k, _ in enumerate(ex.map(one, jobs, chunksize=4), 1):
            if k % 100 == 0 or k == args.n:
                print(f"{k}/{args.n} clips ({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
