"""EXPERIMENTS #7: replay a NuRec scene's recorded drive as a video (the camera rides the logged path).

Three panels per frame: the real recorded front video | NuRec render from the same camera | our camera
(832x480 pinhole, 90°, RC-car mount at x10: what Cosmos would see). Needs a running NRE server
(SCRIPT=scripts/nurec_drive_video.py sbatch scripts/slurm/nurec_render_test.sbatch).
Output: outputs/nurec/drive/<scene>.mp4 (+ .gif). Renders fall under NVIDIA's dataset license: keep out of git.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sandbox.nurec.client import NurecRenderer, camera_mount, pinhole


def panel(img: np.ndarray, text: str, h: int = 360) -> Image.Image:
    im = Image.fromarray(img)
    im = im.resize((int(round(im.width * h / im.height)), h))
    canvas = Image.new("RGB", (im.width, h + 18), (255, 255, 255))
    canvas.paste(im, (0, 18))
    ImageDraw.Draw(canvas).text((4, 3), text, fill=(20, 20, 20))
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--address", default="localhost:50300")
    ap.add_argument("--scene", default=None)
    ap.add_argument("--video", default=None, help="the scene's recorded front-camera mp4")
    ap.add_argument("--every", type=int, default=1, help="use every n-th logged pose (10 Hz log)")
    ap.add_argument("--out", default="outputs/nurec/drive")
    args = ap.parse_args()

    r = NurecRenderer(args.address)
    r.wait_ready()
    scene = args.scene or r.scenes()[0]
    cams = r.cameras(scene)
    front = next(c for c in cams if "front_wide" in c.logical_id)
    ts, rig = r.trajectories(scene)[0]
    ours, mount = pinhole(832, 480, 90.0), camera_mount(2.8, 1.2)

    real = None
    if args.video:
        import imageio.v3 as iio

        real = iio.imread(args.video, plugin="pyav")
        print(f"recorded video: {len(real)} frames for {len(ts)} logged poses")

    frames, t0 = [], time.perf_counter()
    idx = list(range(0, len(ts), args.every))
    for n, i in enumerate(idx):
        t_us = int(ts[i])
        native = r.render(scene, rig[i] @ front.camera_to_rig, front.spec, t_us, jpeg=True)
        mine = r.render(scene, rig[i] @ mount, ours, t_us, jpeg=True)
        tiles = []
        if real is not None:  # same fraction of the clip (approximate time alignment)
            tiles.append(panel(real[min(len(real) - 1, int(round(i / (len(ts) - 1) * (len(real) - 1))))],
                               "real recorded video"))
        tiles.append(panel(native, "NuRec render, same camera"))
        tiles.append(panel(mine, "our camera (832x480, 90°, RC mount x10)"))
        canvas = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height + 16), (255, 255, 255))
        x = 0
        for t in tiles:
            canvas.paste(t, (x, 16))
            x += t.width
        ImageDraw.Draw(canvas).text((4, 2), f"{scene}   t = {(t_us - ts[0]) / 1e6:5.1f} s", fill=(20, 20, 20))
        frames.append(np.asarray(canvas))
        if n % 20 == 0:
            print(f"  {n + 1}/{len(idx)} frames ({(time.perf_counter() - t0) / (n + 1):.2f} s per frame pair)",
                  flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fps = 10 / args.every
    import imageio.v3 as iio

    even = [f[: f.shape[0] // 2 * 2, : f.shape[1] // 2 * 2] for f in frames]  # h264 needs even sizes
    iio.imwrite(out / f"{scene}.mp4", np.stack(even), fps=fps, codec="libx264", plugin="pyav")
    small = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2)) for f in frames[::2]]
    small[0].save(out / f"{scene}.gif", save_all=True, append_images=small[1:], duration=int(2000 / fps), loop=0)
    print(f"wrote {out / (scene + '.mp4')} ({len(frames)} frames at {fps:g} fps) and a half-size GIF")


if __name__ == "__main__":
    main()
