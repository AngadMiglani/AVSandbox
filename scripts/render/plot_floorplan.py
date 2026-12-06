"""Draw a realistic room's referee floor plan (from scripts/render/room_camera.py) as a PNG, to check by eye.

    python scripts/render/plot_floorplan.py outputs/blender_rooms/<room>/camera/floorplan.npz

White = drivable (inside, clear of everything by the clearance), light gray = inside but too close to something,
black = geometry in the car's height slab, mid gray = outside the room. Car poses: blue dot at the rear axle, line
along the heading, labeled with the pose index (matches <engine>_pose<k>.png). North (+y) is up.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main(path: str, scale: int = 8):
    d = np.load(path)
    occ, inside, free, poses = d["occupied"], d["inside"], d["free"], d["poses"]
    x0, y0, nx, ny, res = d["grid"]
    img = np.full(occ.shape + (3,), 150, np.uint8)
    img[inside] = (215, 215, 215)
    img[free] = (255, 255, 255)
    img[occ] = (20, 20, 20)
    img = img.transpose(1, 0, 2)[::-1]  # rows = y (up), cols = x
    im = Image.fromarray(np.ascontiguousarray(img)).resize((int(nx) * scale, int(ny) * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)

    def px(x, y):
        return ((x - x0) / res * scale, (ny - (y - y0) / res) * scale)

    for k, (x, y, h) in enumerate(poses):
        a, b = px(x, y), px(x + 0.4 * np.cos(h), y + 0.4 * np.sin(h))
        dr.line([a, b], fill=(30, 90, 230), width=3)
        dr.ellipse([a[0] - 5, a[1] - 5, a[0] + 5, a[1] + 5], fill=(30, 90, 230))
        dr.text((a[0] + 6, a[1] + 4), str(k), fill=(200, 0, 0))
    dr.text((4, 4), f"{nx * res:.1f} x {ny * res:.1f} m, {res * 100:.0f} cm cells, floor z {float(d['floor_z']):.2f} m",
            fill=(0, 0, 0))
    out = Path(path).with_name("floorplan.png")
    im.save(out)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
