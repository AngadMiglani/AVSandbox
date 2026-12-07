"""Generate driving clips (832x480 frames at 10 fps + 20 Hz states) in parallel, for fine-tuning Cosmos.

Training clips use seeds 20000+; the zero-shot/eval clips use 5000+, so they never overlap.
  python scripts/make_clips.py --n 2000 --out outputs/cosmos/train_clips --workers 16

Dataset v2 (EXPERIMENTS #12): mixed action sources incl. crashes, near-misses, recovery, looking around
(sandbox/data/clips_v2.py), seeds 40000+, same clip format; writes <out>/summary.json.
  python scripts/make_clips.py --v2 --n 4000 --out outputs/cosmos/train_clips_v2 --workers 16
  python scripts/make_clips.py --v2 --mix crash=0.5,expert=0.5 ...        (fractions are normalized)
Then the unchanged prep: python scripts/cosmos_ft_prepare.py --clips outputs/cosmos/train_clips_v2 --out ...
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sandbox.data.clips import Clip, make_clip


def one(args):
    index, base_seed, out, seconds = args
    path = Path(out) / f"clip_{base_seed + index}.npz"
    if not path.exists():
        make_clip(index, seconds, base_seed=base_seed).save(path)
    return index


def one_v2(args):
    from sandbox.data.clips_v2 import clip_stats, make_clip_v2

    index, source, base_seed, out, seconds, vary, movers = args
    path = Path(out) / f"clip_{base_seed + index}.npz"
    if path.exists():
        clip = Clip.load(path)
    else:
        clip = make_clip_v2(index, source, seconds, base_seed=base_seed, vary_appearance=vary, movers=movers)
        clip.save(path)
    return clip_stats(clip)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default=None, help="default outputs/cosmos/train_clips (v2: train_clips_v2)")
    ap.add_argument("--base-seed", type=int, default=None, help="default 20000 (v2: 40000)")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--v2", action="store_true", help="dataset v2: mixed action sources (EXPERIMENTS #12)")
    ap.add_argument("--mix", default=None, help="v2 source fractions, e.g. 'crash=0.3,expert=0.7' (default: DEFAULT_MIX)")
    ap.add_argument("--movers", type=int, default=0,
                    help="v2: add N balls rolling across each clip's route (EXPERIMENTS #17); default 0 = static")
    ap.add_argument("--vary-appearance", action="store_true", help="v2: random floor/ceiling colors and tile size")
    args = ap.parse_args()
    t0 = time.perf_counter()
    if not args.v2:
        out = args.out or "outputs/cosmos/train_clips"
        base = 20000 if args.base_seed is None else args.base_seed
        Path(out).mkdir(parents=True, exist_ok=True)
        jobs = [(i, base, out, args.seconds) for i in range(args.n)]
        with ProcessPoolExecutor(args.workers) as ex:
            for k, _ in enumerate(ex.map(one, jobs, chunksize=4), 1):
                if k % 100 == 0 or k == args.n:
                    print(f"{k}/{args.n} clips ({time.perf_counter() - t0:.0f}s)", flush=True)
        return

    from sandbox.data.clips_v2 import BASE_SEED, assign_sources, parse_mix, summarize

    out = Path(args.out or "outputs/cosmos/train_clips_v2")
    base = BASE_SEED if args.base_seed is None else args.base_seed
    out.mkdir(parents=True, exist_ok=True)
    mix = parse_mix(args.mix)
    sources = assign_sources(args.n, mix, seed=base)
    jobs = [(i, s, base, str(out), args.seconds, args.vary_appearance, args.movers) for i, s in enumerate(sources)]
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, row in enumerate(ex.map(one_v2, jobs, chunksize=2), 1):
            rows.append(row)
            if k % 100 == 0 or k == args.n:
                print(f"{k}/{args.n} clips ({time.perf_counter() - t0:.0f}s)", flush=True)
    summary = dict(mix=mix, base_seed=base, seconds=args.seconds, vary_appearance=args.vary_appearance, movers=args.movers,
                   wall_seconds=time.perf_counter() - t0, **summarize(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_source"}, indent=1))
    for src, st in summary["per_source"].items():
        print(f"  {src:16s} {st['clips']:5d} clips  collided {st['collision_frac']:5.0%}  "
              f"mean |v| {st['mean_speed']:.2f} m/s  reversing {st['reversing_frac']:4.0%}")


if __name__ == "__main__":
    main()
