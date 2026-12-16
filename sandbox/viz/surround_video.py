"""Demo video of the 360 deg car: the true map (for the viewer only), its four cameras, and what its occupancy world model
says will be where in 0, 1 and 2 s (EXPERIMENTS #21, #23, #24)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sandbox.perception.surround import HIT, RAY_ANGLE, RAY_ORIGIN, SCAN_RANGE, to_car, to_world
from sandbox.viz.topdown import TopDownRenderer
from sandbox.worldmodel.occupancy import FUTURE, HALF, N, RES

INK, MUTED = (30, 32, 36), (110, 114, 120)


def _font(size):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


class SurroundRecorder:
    """Call on_step(...) from run_episode, then save(). `seeker` is the ObjectSeekingAgent; `status` -> text to show."""

    def __init__(self, env, car, seeker, title: str, status=None, cameras: bool = True, every: int = 2, photo=None):
        self.env, self.car, self.seeker, self.title = env, car, seeker, title
        self.status, self.cameras, self.every = status, cameras, every
        self.photo = photo  # t -> picture shown instead of the car's cameras (the real recording, EXPERIMENTS #24)
        W, H = env.room.size
        self.follow = max(W, H) > 10  # big places: keep the car in the middle of a 7.6 m window
        self.top = TopDownRenderer(env.room, px_per_m=80 if self.follow else min(620 / W, 600 / H))
        self.frames, self.paths, self.k = [], [], 0
        self.note = "True map, for you only. The car never sees it."
        self.big, self.small = _font(20), _font(14)

    def _belief(self, size: int):
        """Three squares, forward up: seen now, forecast at +1 s and +2 s."""
        a = self.seeker
        model = a.inner.planner.model
        last = getattr(getattr(model, "model", model), "last", None)
        self.has_forecast = last is not None
        out = []
        scan = a.scans[-1]
        for t in (0.0, 1.0, 2.0):
            im = np.full((N, N, 3), 244, np.uint8)
            if t and last is not None:
                p = last[1][int(np.abs(FUTURE - t).argmin())][..., None]
                im = (im * (1 - p) + np.array([214, 69, 65]) * p).astype(np.uint8)
            hit = scan.ranges < HIT * SCAN_RANGE
            d = np.stack([np.cos(RAY_ANGLE), np.sin(RAY_ANGLE)], -1)
            xy = (RAY_ORIGIN + scan.ranges[:, None] * d)[hit]
            ij = ((xy + HALF) / RES).astype(int)
            ok = ((ij >= 0) & (ij < N)).all(1)
            if not t or last is None:
                im[ij[ok, 0], ij[ok, 1]] = (40, 44, 52)
            pic = Image.fromarray(im[::-1, ::-1]).resize((size, size), Image.NEAREST)
            dr = ImageDraw.Draw(pic)
            px = lambda p: (size * (0.5 - p[1] / (2 * HALF)), size * (0.5 - p[0] / (2 * HALF)))  # noqa: E731
            L, w = self.car.length, self.car.width / 2
            back = -self.car.rear_overhang
            dr.polygon([px(p) for p in ((back, w), (back + L, w), (back + L, -w), (back, -w))], fill=(38, 110, 220))
            if self.paths:
                best = to_car(self.paths[-1][0], scan.state)
                k = min(int(t / self.car.dt), len(best) - 1)
                dr.line([px(p) for p in best[: max(k, 2)]], fill=(38, 110, 220), width=2)
            out.append(pic)
        return out

    def on_step(self, env, action, plan, sinfo, info):
        if plan is not None:
            S, best = plan.rollout.states, int(np.argmin(plan.score.total))
            est, true = self.seeker.scans[-1].state, env.car.state.to_array()
            # plans are in the car's own odometry frame; the map is the true one
            self.paths = [(S[i, :, :2], None) for i in range(0, len(S), 6) if i != best] + [(S[best, :, :2], "best")]
            self.drawn = [(to_world(to_car(p, est), true), (20, 90, 230) if tag else (185, 190, 200)) for p, tag in self.paths]
        self.k += 1
        if (self.k - 1) % self.every and not info.get("collided") and not info.get("reached"):
            return
        c = Image.new("RGB", (1280, 720), (255, 255, 255))
        d = ImageDraw.Draw(c)
        d.text((16, 10), self.title, fill=INK, font=self.big)
        line = f"t = {env.t:4.1f} s" + (f"    {self.status()}" if self.status else "")
        d.text((16, 38), line, fill=MUTED, font=self.small)
        top = Image.fromarray(self.top.render(env.car.state, self.car, trail=np.array(env.trail), goal=env.goal_point(),
                                              paths=getattr(self, "drawn", [])))
        if self.follow:
            x, yy = self.top.to_px(env.car.state.to_array()[:2])
            top = top.crop((int(x) - 305, int(yy) - 305, int(x) + 305, int(yy) + 305))
        top.thumbnail((620, 610))
        c.paste(top, (16, 64))
        d.text((16, 698), self.note, fill=MUTED, font=self.small)
        y = 64
        if self.photo is not None:
            im = self.photo(env.t)
            c.paste(Image.fromarray(im).resize((600, 375)), (660, y + 18))
            d.text((660, y), "the real recording at this moment (its camera, not the car's)", fill=MUTED, font=self.small)
            y = 478
        elif self.cameras:
            ims = self.seeker.surround.images()
            for k, name in enumerate(("front", "left", "right", "rear")):
                im = Image.fromarray(ims[k]).resize((296, 171))
                x, yy = 660 + 304 * (k % 2), y + 18 + 196 * (k // 2)
                c.paste(im, (x, yy))
                d.text((x, yy - 17), name + " camera", fill=MUTED, font=self.small)
            y = 478
        size = 196
        pics = self._belief(size)
        for k, (pic, name) in enumerate(zip(pics, ("seen now", "forecast +1 s", "forecast +2 s") if self.has_forecast else
                                              ("seen now", "assumed +1 s", "assumed +2 s"))):
            c.paste(pic, (660 + 204 * k, y + 18))
            d.text((660 + 204 * k, y), name, fill=MUTED, font=self.small)
        self.frames.append(np.asarray(c))

    def save(self, path: Path, outcome: str, good: bool) -> Path:
        import imageio.v3 as iio

        last = Image.fromarray(self.frames[-1])
        ImageDraw.Draw(last).text((760, 10), outcome, fill=(20, 130, 60) if good else (200, 40, 40), font=self.big)
        fps = int(round(1 / (self.car.dt * self.every)))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(path, np.stack(self.frames + [np.asarray(last)] * int(1.5 * fps)), fps=fps, codec="libx264", plugin="pyav")
        return Path(path)
