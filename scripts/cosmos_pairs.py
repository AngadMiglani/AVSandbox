"""Video: what really happened | Cosmos shown one picture | Cosmos shown 0.9 s of video (EXPERIMENTS #20).

Takes the first clips in order (no picking), slowed down 2x. Uses the predictions of cosmos_zero_shot.py --save-pred.
    python scripts/cosmos_pairs.py --clip-dir outputs/cosmos/clips_movers_vis --before outputs/cosmos/eval_vis/v4m_h0 \
        --after outputs/cosmos/eval_vis/simhist3k_h8 --clips 6 --out outputs/demo/cosmos_before_after.mp4
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
W, H, START, SECONDS, FPS = 416, 240, 8, 2.0, 10


def main():
    import imageio.v3 as iio
    from PIL import Image, ImageDraw

    from sandbox.viz.surround_video import INK, MUTED, _font

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip-dir", type=Path, required=True)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--clips", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    big, small = _font(20), _font(15)
    out = []
    for f in sorted(args.clip_dir.glob("clip_*.npz"))[: args.clips]:
        seed = f.stem.split("_")[1]
        vids = [np.load(f)["frames"]] + [np.load(d / f"pred_{seed}.npz")["pred"] for d in (args.before, args.after)]
        for k in range(START + int(SECONDS * FPS) + 1):
            c = Image.new("RGB", (3 * W + 40, H + 90), (255, 255, 255))
            d = ImageDraw.Draw(c)
            for j, (v, name) in enumerate(zip(vids, ("What really happened", "Cosmos shown one picture (before)", "Cosmos shown 0.9 s of video"))):
                c.paste(Image.fromarray((vids[0] if k <= START else v)[k]).resize((W, H)), (10 + j * (W + 10), 44))
                d.text((10 + j * (W + 10), 10), name, fill=INK, font=big)
            t = (k - START) / FPS
            d.text((10, H + 56), "real video so far" if k <= START else f"prediction: {t:.1f} s ahead", fill=MUTED, font=small)
            out += [np.asarray(c)] * (12 if k in (START, START + int(SECONDS * FPS)) else 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(args.out, np.stack(out), fps=FPS // 2, codec="libx264", plugin="pyav")
    print(args.out, len(out), "frames")


if __name__ == "__main__":
    main()
