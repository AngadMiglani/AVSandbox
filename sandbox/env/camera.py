"""First-person camera: a vectorized pinhole raycaster.

For every pixel column a ray is cast in the ground plane. Each solid (box or circle)
contributes its nearest hit along the ray; solids are extruded vertically from the
floor to their height and painted far-to-near, so a short near box correctly
occludes the lower part of a tall far wall. The floor is a checkerboard (gives the
world model visible ego-motion cues) and everything is flat-shaded by face normal
with mild distance darkening.

All objects are assumed to be taller than the camera (the camera never sees top faces).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sandbox.env.car import IH, IX, IY
from sandbox.env.room import COLORS, Room

_LIGHT = np.array([0.45, 0.89])  # fixed light direction in the ground plane (unit-ish)


@dataclass
class CameraParams:
    width: int = 160
    height: int = 96
    hfov_deg: float = 90.0
    mount_forward: float = 0.28  # m ahead of the rear axle (just behind the front bumper)
    mount_height: float = 0.12  # m above the floor
    max_range: float = 20.0
    tile_size: float = 0.5  # floor checker tile (m)
    floor_colors: tuple = ((150, 150, 155), (120, 120, 128))
    ceiling_color: tuple = (60, 62, 72)

    @property
    def focal(self) -> float:
        return (self.width / 2) / np.tan(np.radians(self.hfov_deg) / 2)


class Camera:
    def __init__(self, room: Room, params: CameraParams | None = None):
        self.p = params or CameraParams()
        self.set_room(room)
        w, h, f = self.p.width, self.p.height, self.p.focal
        self._u = np.arange(w) + 0.5 - w / 2  # +right
        self._v = np.arange(h) + 0.5 - h / 2  # +down
        self._cos_col = f / np.sqrt(f**2 + self._u**2)  # euclidean -> perpendicular depth

    def set_room(self, room: Room):
        self.room = room
        boxes = room.box_list
        circles = room.circle_list
        # Box edges: (B, 4, 2) start points and edge vectors.
        corners = np.array([b.corners() for b in boxes]).reshape(-1, 4, 2)
        self._seg_p = corners
        self._seg_e = np.roll(corners, -1, axis=1) - corners
        normals = np.stack([self._seg_e[..., 1], -self._seg_e[..., 0]], axis=-1)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-12
        self._seg_shade = 0.62 + 0.38 * np.abs(normals @ _LIGHT / np.linalg.norm(_LIGHT))  # (B, 4)
        self._box_h = np.array([b.height for b in boxes])
        self._box_rgb = np.array([COLORS[b.color] for b in boxes], dtype=float).reshape(-1, 3)
        self._circ_c = np.array([c.center for c in circles], dtype=float).reshape(-1, 2)
        self._circ_r = np.array([c.radius for c in circles], dtype=float)
        self._circ_h = np.array([c.height for c in circles])
        self._circ_rgb = np.array([COLORS[c.color] for c in circles], dtype=float).reshape(-1, 3)

    def pose(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Camera origin, forward and right unit vectors in the ground plane."""
        h = state[IH]
        fwd = np.array([np.cos(h), np.sin(h)])
        right = np.array([np.sin(h), -np.cos(h)])
        origin = np.array([state[IX], state[IY]]) + self.p.mount_forward * fwd
        return origin, fwd, right

    def render(self, state, return_depth: bool = False):
        """Render an RGB uint8 frame (H, W, 3) from a car state (array or CarState)."""
        s = state.to_array() if hasattr(state, "to_array") else np.asarray(state, dtype=float)
        P = self.p
        f, ch = P.focal, P.mount_height
        o, fwd, right = self.pose(s)
        dirs = f * fwd[None] + self._u[:, None] * right[None]  # (W, 2)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

        dists, shades, heights, colors = [], [], [], []

        # --- boxes: ray vs each edge, keep nearest edge per box
        if len(self._seg_p):
            d = dirs[:, None, None, :]  # (W,1,1,2)
            e = self._seg_e[None]  # (1,B,4,2)
            po = self._seg_p[None] - o  # (1,B,4,2)
            denom = d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (po[..., 0] * e[..., 1] - po[..., 1] * e[..., 0]) / denom
                u = (po[..., 0] * d[..., 1] - po[..., 1] * d[..., 0]) / denom
            ok = (np.abs(denom) > 1e-12) & (t > 1e-4) & (u >= 0) & (u <= 1)
            t = np.where(ok, t, np.inf)  # (W,B,4)
            k = np.argmin(t, axis=2)
            tb = np.take_along_axis(t, k[..., None], 2)[..., 0]  # (W,B)
            dists.append(tb)
            shades.append(np.take_along_axis(np.broadcast_to(self._seg_shade, t.shape), k[..., None], 2)[..., 0])
            heights.append(np.broadcast_to(self._box_h, tb.shape))
            colors.append(np.broadcast_to(self._box_rgb, tb.shape + (3,)))

        # --- circles
        if len(self._circ_c):
            oc = o - self._circ_c  # (C,2)
            b = dirs @ oc.T  # (W,C)
            c = np.sum(oc**2, axis=1) - self._circ_r**2  # (C,)
            disc = b**2 - c
            tc = np.where((disc >= 0) & (c > 0), -b - np.sqrt(np.maximum(disc, 0)), np.inf)
            tc = np.where(tc > 1e-4, tc, np.inf)
            hit = o + np.where(np.isfinite(tc), tc, 0.0)[..., None] * dirs[:, None, :]  # (W,C,2)
            n = (hit - self._circ_c) / self._circ_r[:, None]
            sh = 0.62 + 0.38 * np.abs(n @ _LIGHT / np.linalg.norm(_LIGHT))
            dists.append(tc)
            shades.append(sh)
            heights.append(np.broadcast_to(self._circ_h, tc.shape))
            colors.append(np.broadcast_to(self._circ_rgb, tc.shape + (3,)))

        dist = np.concatenate(dists, axis=1)  # (W, n_obj)
        shade = np.concatenate(shades, axis=1)
        hgt = np.concatenate(heights, axis=1)
        rgb = np.concatenate(colors, axis=1)

        img = self._background(o, fwd, right)
        depth = np.full((P.height, P.width), np.inf)

        # Painter's algorithm: per column sort hits far->near, paint spans.
        order = np.argsort(-np.where(np.isfinite(dist), dist, -1.0), axis=1)  # far first, misses last
        cols = np.arange(P.width)
        v = self._v[:, None]  # (H,1)
        for j in range(dist.shape[1]):
            idx = order[:, j]
            t = dist[cols, idx]
            valid = np.isfinite(t) & (t < P.max_range)
            if not valid.any():
                continue
            t = np.where(valid, t, 1.0)
            z = t * self._cos_col
            top = f * (ch - hgt[cols, idx]) / z
            bot = f * ch / z
            mask = valid[None] & (v >= top[None]) & (v <= bot[None])  # (H,W)
            fog = 1.0 / (1.0 + 0.06 * t)
            col = rgb[cols, idx] * (shade[cols, idx] * (0.55 + 0.45 * fog))[:, None]  # (W,3)
            img = np.where(mask[..., None], col[None], img)
            depth = np.where(mask, t[None], depth)  # euclidean ray distance

        img = np.clip(img, 0, 255).astype(np.uint8)
        return (img, depth) if return_depth else img

    def _background(self, o, fwd, right) -> np.ndarray:
        P = self.p
        f, ch = P.focal, P.mount_height
        img = np.empty((P.height, P.width, 3))
        img[:] = P.ceiling_color
        rows = self._v > 0
        vv = self._v[rows][:, None]  # (Hf,1)
        z = f * ch / vv  # forward distance
        lat = self._u[None] * z / f  # (Hf,W)
        wx = o[0] + z * fwd[0] + lat * right[0]
        wy = o[1] + z * fwd[1] + lat * right[1]
        checker = (np.floor(wx / P.tile_size) + np.floor(wy / P.tile_size)) % 2
        c0, c1 = np.array(P.floor_colors[0], float), np.array(P.floor_colors[1], float)
        floor = np.where(checker[..., None] > 0, c1, c0)
        dist = np.sqrt(z**2 + lat**2)
        floor *= (0.55 + 0.45 / (1.0 + 0.06 * dist))[..., None]
        img[rows] = floor
        return img
