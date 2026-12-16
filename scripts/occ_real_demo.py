"""Video: the occupancy world model on real held-out footage (EXPERIMENTS #22).

Left the real camera picture. Right, seen from above with the camera at the blue dot looking up: what the depth camera sees
now, what the model says will be there in 1 s, and what the camera really saw there 1 s later (with what it predicted, so
misses show). 12.8 x 12.8 m each.
    python scripts/occ_real_demo.py --root /usr/xtmp/$USER/egowalk --rec 2024_08_20__13_39_06 --start 700 --frames 100 \
        --occ-model models/occ_forecast.pt --out outputs/demo/real_mall.mp4
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import imageio.v3 as iio
    from PIL import Image, ImageDraw

    from sandbox.data.egowalk import Recording
    from sandbox.viz.surround_video import INK, MUTED, _font
    from sandbox.worldmodel.occupancy import N, OccupancyForecaster, rasterize
    from sandbox.worldmodel.real_scans import GEOMETRY, SHRINK, sample

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--occ-model", default="models/occ_forecast.pt")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    z = np.load(args.root / "scans" / f"{args.rec}.npz")
    R, S = z["ranges"] * SHRINK, z["states"].copy()
    S[:, :2] *= SHRINK
    f, rec = OccupancyForecaster(args.occ_model), Recording(args.root, args.rec)
    big, small = _font(20), _font(15)
    out = []
    for k, rgb in rec.frames(args.start, args.start + args.frames):
        if k < 4 or not z["good"][k]:
            continue
        x, _, now = sample(R, S, k, f.history)
        p = f(x)[4]  # +1.0 s
        later_hit, later_free = rasterize(R[k + 5], S[k + 5], S[k], GEOMETRY)
        moving = (p > f.threshold)

        def pic(bg, marks):
            im = np.full((N, N, 3), 205, np.uint8)
            im[bg > 0] = 250
            for m, c in marks:
                a = m.astype(float)[..., None]
                im = (im * (1 - a) + np.array(c) * a).astype(np.uint8)
            q = Image.fromarray(im[N // 2 - 14:, ::][::-1, ::-1]).resize((384, 234), Image.NEAREST)
            d = ImageDraw.Draw(q)
            d.ellipse([187, 203, 197, 213], fill=(38, 110, 220))
            return q

        tiles = [pic(now[1], [(now[0] > 0, (40, 44, 52))]), pic(now[1], [(p, (214, 69, 65))]),
                 pic(later_free, [(moving, (240, 175, 170)), (later_hit > 0, (40, 44, 52))])]
        c = Image.new("RGB", (1280, 800), (255, 255, 255))
        d = ImageDraw.Draw(c)
        d.text((16, 12), "Real footage the model never saw (EgoWalk, held-out day)", fill=INK, font=big)
        c.paste(Image.fromarray(rgb).resize((840, 525)), (16, 60))
        for i, (t, name) in enumerate(zip(tiles, ("seen now", "forecast for 1 s later", "really seen 1 s later (pink = forecast)"))):
            c.paste(t, (876, 78 + 246 * i))
            d.text((876, 60 + 246 * i), name, fill=MUTED, font=small)
        out.append(np.asarray(c))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(args.out, np.stack(out), fps=5, codec="libx264", plugin="pyav")
    print(args.out, len(out), "frames")


if __name__ == "__main__":
    main()
