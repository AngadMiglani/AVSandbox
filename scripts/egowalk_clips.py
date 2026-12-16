"""Real clips with people nearby -> Cosmos forward-dynamics training samples (EXPERIMENTS #22).

A window is 29 frames at 5 fps (8 past + now + 20 future = 4 s). It is kept when somebody at least --min-px tall (110 px of
600 is about 6 m away) is in view both before and after "now", and the odometry has no gap or jump. `--others` adds that
share of windows without this condition. Frames are stored as JPEGs, so 10,000 windows take ~30 GB.

    python scripts/egowalk_clips.py --root /usr/xtmp/$USER/egowalk --out /usr/xtmp/$USER/egowalk/clips_train --split train
"""

import argparse
import io
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sandbox.data.egowalk import HELDOUT_DAYS, FPS, Recording, recordings, to_cosmos
from sandbox.dynamics.cosmos_actions import poses_to_av_actions

PAST, FRAMES = 8, 29


def windows(rec: Recording, people: dict, min_px: float, stride: int, others: float, rng) -> list[int]:
    tall = {int(k): max((b[3] - b[1] for b in v), default=0) for k, v in people.items()}
    out = []
    for s in range(0, len(rec.poses) - FRAMES, stride):
        if not rec.good_poses(s, s + FRAMES):
            continue
        past = [h for k, h in tall.items() if s + 2 <= k <= s + PAST]
        future = [h for k, h in tall.items() if s + PAST < k <= s + PAST + 8]
        near = past and future and min(past[-1], max(future)) >= min_px
        if near or rng.random() < others:
            out.append(s)
    return out


def build(job):
    from PIL import Image

    root, name, out, min_px, stride, others = job
    rec = Recording(root, name)
    pf = Path(root) / "people" / f"{name}.json"
    starts = windows(rec, json.loads(pf.read_text()), min_px, stride, others, np.random.default_rng(zlib.crc32(name.encode())))
    if not starts:
        return name, 0
    need = {i for s in starts for i in range(s, s + FRAMES)}
    buf, todo = {}, list(starts)
    for i, f in rec.frames(0, max(need) + 1):
        if i in need:
            b = io.BytesIO()
            Image.fromarray(to_cosmos(f)).save(b, "JPEG", quality=93)
            buf[i] = np.frombuffer(b.getvalue(), np.uint8)
        while todo and i >= todo[0] + FRAMES - 1:
            s = todo.pop(0)
            js = [buf[k] for k in range(s, s + FRAMES)]
            np.savez(Path(out) / f"clip_{name}_{s:06d}.npz", jpg=np.concatenate(js), size=[len(j) for j in js], fps=FPS,
                     action=poses_to_av_actions(rec.poses[s:s + FRAMES]).astype(np.float32))
            for k in [k for k in buf if not todo or k < todo[0]]:
                del buf[k]
    return name, len(starts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=["train", "heldout"], default="train")
    ap.add_argument("--min-px", type=float, default=110)
    ap.add_argument("--stride", type=int, default=7)
    ap.add_argument("--others", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = [r.name for r in recordings(args.root) if (r.name[:10] in HELDOUT_DAYS) == (args.split == "heldout")]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(build, [(str(args.root), n, str(args.out), args.min_px, args.stride, args.others) for n in names]))
    print(f"{len(names)} recordings, {sum(n for _, n in res)} windows ({sum(n > 0 for _, n in res)} recordings with any)")


if __name__ == "__main__":
    main()
