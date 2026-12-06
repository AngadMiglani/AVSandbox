"""Draw the car's own map (EXPERIMENTS #11) for videos: what it has seen, in its own start frame.

dark = never seen (where exploring can go), light = floor it has seen or driven over, red = obstacles it saw,
green dots = frontiers (the edge of the dark), orange ring = current exploration target, red ring = where it thinks
the goal object is, blue = the car (its own position estimate) and its recent track.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

UNSEEN, FREE, OCC = (38, 40, 50), (232, 232, 236), (205, 45, 40)


def render_own_map(agent, size=(640, 340), margin_m: float = 1.0, min_span_m: float = 4.0) -> np.ndarray:
    g = agent.grid
    rgb = np.empty(g.logodds.shape + (3,), np.uint8)
    rgb[:] = UNSEEN
    rgb[g.seen] = FREE
    rgb[g.occupied] = OCC
    # crop to what has been seen (+ margin), in grid cells
    seen = np.argwhere(g.seen)
    pose = agent.odom.pose[:2]
    pts = np.vstack([seen, g.cell(pose)[None]]) if len(seen) else g.cell(pose)[None]
    lo, hi = pts.min(0), pts.max(0)
    pad = int(margin_m / g.res)
    span = max(int(min_span_m / g.res), *(hi - lo + 2 * pad))
    mid = (lo + hi) // 2
    lo = np.clip(mid - span // 2, 0, g.n - 1)
    hi = np.clip(lo + span, 0, g.n)
    crop = rgb[lo[0]:hi[0], lo[1]:hi[1]].transpose(1, 0, 2)[::-1]  # rows = y (up), cols = x
    im = Image.fromarray(np.ascontiguousarray(crop))
    scale = min(size[0] / im.width, (size[1] - 18) / im.height)
    im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.NEAREST)
    canvas = Image.new("RGB", size, (255, 255, 255))
    ox, oy = (size[0] - im.width) // 2, 18
    canvas.paste(im, (ox, oy))
    d = ImageDraw.Draw(canvas)

    def px(xy):
        c = (np.asarray(xy, float) - g.origin) / g.res - lo  # cell coords within the crop
        return ox + c[0] * scale, oy + (crop.shape[0] - c[1]) * scale

    for p, _ in g.frontiers():
        x, y = px(p)
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(40, 190, 70))
    if getattr(agent, "frontier", None) is not None and agent.mode == "explore":
        x, y = px(agent.frontier)
        d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(255, 150, 0), width=3)
    if getattr(agent, "object_xy", None) is not None:
        x, y = px(agent.object_xy)
        d.ellipse([x - 10, y - 10, x + 10, y + 10], outline=(230, 0, 0), width=3)
    track = getattr(agent, "track", [])[-400:]
    if len(track) > 1:
        d.line([px(p) for p in track], fill=(60, 120, 255), width=2)
    x, y = px(pose)
    h = agent.odom.pose[2]
    tip = (x + 12 * np.cos(h), y - 12 * np.sin(h))
    left = (x + 7 * np.cos(h + 2.5), y - 7 * np.sin(h + 2.5))
    right = (x + 7 * np.cos(h - 2.5), y - 7 * np.sin(h - 2.5))
    d.polygon([tip, left, right], fill=(20, 70, 230))
    label = "FOUND: going to it" if agent.mode == "object" else "exploring: heading for the orange ring"
    d.text((4, 3), f"the car's own map (no floor plan): dark = unexplored, green = frontiers   [{label}]",
           fill=(30, 30, 30))
    return np.asarray(canvas)
