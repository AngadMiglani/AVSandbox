"""Contact sheet for a prerendered room clip (EXPERIMENTS #13): does each frame show what the pose says it should?

    python scripts/render/room_contact_sheet.py <dir>/clips/clip_00003.npz --floorplan <room>/camera/floorplan.npz

Left: the floor plan (black = blocked in the car's height band) with the clip's path (blue), the car's outline at
each sampled frame (numbered), and contact points (red). Right: frames 0, 10, ..., 60 (every 1 s) with the same numbers.
Writes <clip>.sheet.png next to the clip.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sandbox.data.clips import Clip  # noqa: E402
from sandbox.env.car import CarParams, car_footprint  # noqa: E402
from sandbox.render.floorplan_room import load_floorplan_room  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--floorplan", required=True)
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    clip = Clip.load(Path(a.clip))
    room = load_floorplan_room(a.floorplan)
    car, scale = CarParams(), 80
    g = room.blocked
    plan = np.where(g, 25, 245).astype(np.uint8).T[::-1]
    im = Image.fromarray(plan).convert("RGB").resize((g.shape[0] * scale // 20, g.shape[1] * scale // 20),
                                                     Image.NEAREST)
    d = ImageDraw.Draw(im)
    H = im.size[1]

    def px(p):
        return (p[0] * scale, H - p[1] * scale)

    s = clip.states
    d.line([px(p) for p in s[:, :2]], fill=(30, 90, 230), width=2)
    contacts = [] if clip.contact_steps is None else list(clip.contact_steps)
    for c in contacts:
        x, y = px(s[min(c + 1, len(s) - 1), :2])
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(220, 0, 0))
    idx = list(range(0, len(clip.frames), a.every))
    for k, f in enumerate(idx):
        st = s[min(2 * f, len(s) - 1)]
        d.polygon([px(p) for p in car_footprint(st, car)], outline=(0, 150, 0))
        d.text(px(st[:2]), str(k), fill=(200, 0, 0))
    thumbs = [Image.fromarray(clip.frames[f]).resize((416, 240)) for f in idx]
    cols = 2
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (im.size[0] + cols * 420, max(im.size[1], rows * 260) + 24), "white")
    sheet.paste(im, (0, 24))
    sd = ImageDraw.Draw(sheet)
    sd.text((4, 4), f"{Path(a.clip).name}: source={clip.source}, contacts={len(contacts)}, room={clip.room}",
            fill=(0, 0, 0))
    for k, t in enumerate(thumbs):
        x, y = im.size[0] + (k % cols) * 420, 24 + (k // cols) * 260
        sheet.paste(t, (x, y))
        sd.text((x + 4, y + 242), f"{k}: frame {idx[k]} (t = {idx[k] / 10:.0f} s)", fill=(200, 0, 0))
    out = Path(a.clip).with_suffix(".sheet.png")
    sheet.save(out)
    print(out)


if __name__ == "__main__":
    main()
