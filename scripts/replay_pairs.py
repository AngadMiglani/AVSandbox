"""One video of matched real-place drives: the car that assumes nothing moves, the car with the forecast, the recording
(EXPERIMENTS #24). Uses the videos of `egowalk_replay.py run --video`.
    python scripts/replay_pairs.py --dir outputs/demo/replay --out outputs/demo/real_places.mp4
"""

import argparse
from pathlib import Path

import numpy as np


def main():
    import imageio.v3 as iio
    from PIL import Image, ImageDraw

    from sandbox.viz.surround_video import INK, MUTED, _font

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=[])
    args = ap.parse_args()
    big, small = _font(22), _font(15)
    out = []
    for f in sorted((args.dir / "learned").glob("*_learned.mp4")):
        g = args.dir / "now" / f.name.replace("_learned", "_now")
        if not g.exists() or (args.only and not any(o in f.name for o in args.only)):
            continue
        a, b = (iio.imread(x, plugin="pyav") for x in (g, f))
        ends = len(a) - 15, len(b) - 15
        for k in range(len(b)):
            c = Image.new("RGB", (1280, 760), (255, 255, 255))
            d = ImageDraw.Draw(c)
            for x, v, n, name, bad in ((10, a, ends[0], "Assumes nothing moves", True), (440, b, ends[1], "Forecasts 2 s ahead", False)):
                im = v[min(k, len(v) - 1)]
                c.paste(Image.fromarray(im[64:674, 16:626]).resize((420, 420)), (x, 70))
                d.text((x, 12), name, fill=INK, font=big)
                if k >= n:
                    d.text((x, 42), "hit a person" if bad else "reached the goal", fill=(200, 40, 40) if bad else (20, 130, 60), font=big)
            im = b[min(k, len(b) - 1)]
            c.paste(Image.fromarray(im[82:457, 660:1260]).resize((400, 250)), (870, 70))
            d.text((870, 48), "The real recording at this moment", fill=MUTED, font=small)
            for j, t in enumerate(("sees now", "expects in 1 s", "expects in 2 s")):
                c.paste(Image.fromarray(im[496:692, 660 + 204 * j: 856 + 204 * j]).resize((204, 204)), (440 + 212 * j, 530))
                d.text((440 + 212 * j, 508), t, fill=MUTED, font=small)
            d.text((10, 508), "A real place and real people's recorded paths (blue dots),", fill=MUTED, font=small)
            d.text((10, 528), "rebuilt from a depth video the models never saw.", fill=MUTED, font=small)
            d.text((10, 548), "Both cars start at the same spot with the same goal (green).", fill=MUTED, font=small)
            out.append(np.asarray(c))
    iio.imwrite(args.out, np.stack(out), fps=10, codec="libx264", plugin="pyav")
    print(args.out, len(out), "frames")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
