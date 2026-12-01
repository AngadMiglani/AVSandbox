"""EXPERIMENTS #7 step 1: can we render a NuRec scene from our own camera, and how far can it leave the log?

Needs a running NRE server (scripts/slurm/nurec_render_test.sbatch starts one). Prints the scene's cameras
and recorded drive, then renders a grid:
  - the scene's own front camera at the recorded pose (sanity check vs. the recorded video), and
  - our camera (832x480 pinhole, 90° view: what Cosmos gets) mounted like the RC car at x10
    (2.8 m ahead of the rear axle, 1.2 m up), at 0/1/2/3 m sideways from the recorded path and at
    other heights.
Output: outputs/nurec/render_test/grid.png (+ each frame). Scene renders fall under NVIDIA's dataset
license: keep them out of git.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sandbox.nurec.client import NurecRenderer, camera_mount, local_offset, pinhole


def label(img: np.ndarray, text: str, width: int = 416) -> Image.Image:
    im = Image.fromarray(img)
    im = im.resize((width, int(round(im.height * width / im.width))))
    canvas = Image.new("RGB", (im.width, im.height + 16), (255, 255, 255))
    canvas.paste(im, (0, 16))
    ImageDraw.Draw(canvas).text((4, 2), text, fill=(20, 20, 20))
    return canvas


def grid(tiles: list[Image.Image], cols: int = 3) -> Image.Image:
    w, h = max(t.width for t in tiles), max(t.height for t in tiles)
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (w * cols, h * rows), (255, 255, 255))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * w, (i // cols) * h))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--address", default="localhost:50300")
    ap.add_argument("--scene", default=None, help="scene id (default: the first one the server has)")
    ap.add_argument("--video", default=None, help="the scene's recorded front-camera mp4, for comparison")
    ap.add_argument("--at", type=float, default=0.33, help="where along the recorded drive (0-1)")
    ap.add_argument("--out", default="outputs/nurec/render_test")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    r = NurecRenderer(args.address)
    t0 = time.perf_counter()
    r.wait_ready()
    print(f"server ready after {time.perf_counter() - t0:.0f}s: NRE {r.version()}", flush=True)
    scenes = r.scenes()
    scene = args.scene or scenes[0]
    print(f"scenes: {scenes}  -> using {scene}")

    cams = r.cameras(scene)
    info = dict(scene=scene, cameras=[])
    for c in cams:
        kind = c.spec.WhichOneof("camera_param")
        print(f"  camera {c.logical_id:32s} {c.width}x{c.height} {kind:22s} mount xyz "
              f"{np.round(c.camera_to_rig[:3, 3], 2)}  z-axis {np.round(c.camera_to_rig[:3, 2], 2)}")
        info["cameras"].append(dict(id=c.logical_id, w=c.width, h=c.height, model=kind,
                                    camera_to_rig=c.camera_to_rig.round(4).tolist()))

    trajs = r.trajectories(scene)
    ts, rig = trajs[0]
    dist = np.linalg.norm(np.diff(rig[:, :3, 3], axis=0), axis=1).sum()
    dur = (ts[-1] - ts[0]) / 1e6
    print(f"trajectories: {len(trajs)}; ego: {len(ts)} poses over {dur:.1f}s, {dist:.0f} m "
          f"({dist / max(dur, 1e-6):.1f} m/s), rig z ~{rig[:, 2, 3].mean():.2f} m")
    info.update(n_trajectories=len(trajs), ego_poses=len(ts), seconds=dur, meters=dist)

    i = int(args.at * (len(ts) - 1))
    t_us, pose = int(ts[i]), rig[i]
    tiles, timings = [], {}

    front = next((c for c in cams if "front_wide" in c.logical_id), cams[0])
    img = r.render(scene, pose @ front.camera_to_rig, front.spec, t_us)
    timings[f"{front.logical_id} native"] = r.last_seconds
    Image.fromarray(img).save(out / "native_front.png")
    tiles.append(label(img, f"scene camera {front.logical_id}, recorded pose ({r.last_seconds:.2f}s)"))
    if args.video:
        import imageio.v3 as iio

        frames = iio.imread(args.video, plugin="pyav")
        k = int(args.at * (len(frames) - 1))
        tiles.append(label(frames[k], f"recorded video frame {k}/{len(frames)} (approx. same time)"))

    spec = pinhole(832, 480, 90.0)
    for name, rig_offset, mount in [
        ("ours on the recorded path", local_offset(), camera_mount(2.8, 1.2)),
        ("ours 1 m left", local_offset(dy=1.0), camera_mount(2.8, 1.2)),
        ("ours 2 m left", local_offset(dy=2.0), camera_mount(2.8, 1.2)),
        ("ours 3 m left", local_offset(dy=3.0), camera_mount(2.8, 1.2)),
        ("ours 1 m right, turned 15° right", local_offset(dy=-1.0, dyaw=np.radians(-15)), camera_mount(2.8, 1.2)),
        ("ours at 0.6 m height", local_offset(), camera_mount(2.8, 0.6)),
        ("ours at 1.5 m height", local_offset(), camera_mount(2.8, 1.5)),
    ]:
        img = r.render(scene, pose @ rig_offset @ mount, spec, t_us)
        timings[name] = r.last_seconds
        Image.fromarray(img).save(out / (name.replace(" ", "_").replace(",", "").replace("°", "deg") + ".png"))
        tiles.append(label(img, f"{name} ({r.last_seconds:.2f}s)"))
        print(f"  rendered {name:34s} {img.shape[1]}x{img.shape[0]} in {r.last_seconds:.2f}s", flush=True)

    # render speed for a short drive along the log (what a closed loop needs)
    t0 = time.perf_counter()
    for j in range(i, min(i + 20, len(ts))):
        r.render(scene, rig[j] @ camera_mount(2.8, 1.2), spec, int(ts[j]), jpeg=True)
    per = (time.perf_counter() - t0) / max(1, min(20, len(ts) - i))
    print(f"  {per * 1000:.0f} ms per 832x480 frame over 20 consecutive poses")
    info.update(t_us=t_us, timings=timings, ms_per_frame_832x480=per * 1000)

    grid(tiles).save(out / "grid.png")
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(f"wrote {out / 'grid.png'}")


if __name__ == "__main__":
    main()
