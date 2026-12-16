"""Top-down raster rendering (PIL). Used by the pygame manual driver, tests, and quick image dumps.

Rerun is the main viewer (see rerun_viz.py); this exists so a picture of the room can be made
without a GUI.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from sandbox.env.car import CarParams, car_footprint
from sandbox.env.room import COLORS, Box, Room


class TopDownRenderer:
    def __init__(self, room: Room, px_per_m: float = 80.0, margin_m: float = 0.2):
        self.room, self.s, self.m = room, px_per_m, margin_m
        W, H = room.size
        self.size = (int((W + 2 * margin_m) * px_per_m), int((H + 2 * margin_m) * px_per_m))
        self._base = self._draw_base()

    def to_px(self, xy) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        px = (xy[..., 0] + self.m) * self.s
        py = self.size[1] - (xy[..., 1] + self.m) * self.s  # y up in world, down in image
        return np.stack([px, py], axis=-1)

    def _draw_base(self) -> Image.Image:
        img = Image.new("RGB", self.size, (235, 235, 238))
        d = ImageDraw.Draw(img)
        # light 0.5 m grid
        W, H = self.room.size
        for x in np.arange(0, W + 1e-6, 0.5):
            d.line([tuple(self.to_px((x, 0))), tuple(self.to_px((x, H)))], fill=(220, 220, 225))
        for y in np.arange(0, H + 1e-6, 0.5):
            d.line([tuple(self.to_px((0, y))), tuple(self.to_px((W, y)))], fill=(220, 220, 225))
        blocked = getattr(self.room, "blocked", None)
        if blocked is not None and getattr(self.room, "movers", None):  # a rebuilt real place: draw its grid
            a, b = self.to_px((0, H)), self.to_px((W, 0))
            g = np.where(blocked[..., None], (176, 170, 158), (246, 246, 247)).astype(np.uint8)
            size = (int(b[0] - a[0]), int(b[1] - a[1]))
            img.paste(Image.fromarray(g.transpose(1, 0, 2)[::-1]).resize(size, Image.NEAREST), (int(a[0]), int(a[1])))
            return img
        for s in getattr(self.room, "static_solids", self.room.solids):  # moving obstacles are drawn per frame
            fill = COLORS[s.color]
            outline = (60, 60, 60)
            if isinstance(s, Box):
                d.polygon([tuple(p) for p in self.to_px(s.corners())], fill=fill, outline=outline)
            else:
                c = self.to_px(s.center)
                r = max(s.radius * self.s, 2)
                d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=fill, outline=outline)
        return img

    def render(self, state=None, car: CarParams | None = None, trail=None, goal=None,
               paths: list[tuple[np.ndarray, tuple]] | None = None) -> np.ndarray:
        img = self._base.copy()
        d = ImageDraw.Draw(img)
        for m in getattr(self.room, "movers", []):  # moving obstacles (EXPERIMENTS #17): ball + its track
            t = self.room.t
            if hasattr(m, "a"):
                d.line([tuple(self.to_px(m.a)), tuple(self.to_px(m.b))], fill=(180, 180, 200), width=1)
            c, r = self.to_px(m.center(t)), max(m.radius * self.s, 2)
            d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=COLORS[m.color], outline=(60, 60, 60))
        if paths:
            for pts, color in paths:
                if len(pts) > 1:
                    d.line([tuple(p) for p in self.to_px(pts)], fill=color, width=1)
        if goal is not None:
            g = self.to_px(goal)
            r = 0.12 * self.s
            d.ellipse([g[0] - r, g[1] - r, g[0] + r, g[1] + r], outline=(0, 170, 0), width=3)
            d.line([g[0] - r, g[1], g[0] + r, g[1]], fill=(0, 170, 0), width=2)
            d.line([g[0], g[1] - r, g[0], g[1] + r], fill=(0, 170, 0), width=2)
        if trail is not None and len(trail) > 1:
            d.line([tuple(p) for p in self.to_px(np.asarray(trail)[:, :2])], fill=(30, 110, 230), width=2)
        if state is not None:
            car = car or CarParams()
            s = state.to_array() if hasattr(state, "to_array") else np.asarray(state)
            d.polygon([tuple(p) for p in self.to_px(car_footprint(s, car))], fill=(250, 250, 250),
                      outline=(20, 20, 20))
            nose = s[:2] + (car.length - car.rear_overhang) * np.array([np.cos(s[2]), np.sin(s[2])])
            d.line([tuple(self.to_px(s[:2])), tuple(self.to_px(nose))], fill=(220, 30, 30), width=2)
        return np.asarray(img)
