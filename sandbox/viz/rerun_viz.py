"""All Rerun drawing lives here.

Layout: top-down room (left) | first-person camera + time-series signals (right).
World coordinates are meters with y up; Rerun 2D views have y down, so y is flipped on log.

Entity tree:
  world/room/...      static walls + objects (+ labels)
  world/goal          goal marker
  world/car           car outline + heading arrow
  world/trail         executed path
  world/plan/...      (Phase 2) candidate / best paths
  camera/image        first-person frame
  plots/...           scalar signals over time
  events              text log (collisions, goal reached, ...)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from sandbox.env.car import IH, IS, IV, CarParams, car_footprint
from sandbox.env.room import COLORS, Box, Room

FLIP = np.array([1.0, -1.0])


def _v(xy) -> np.ndarray:
    """World (y up) -> Rerun view (y down)."""
    return np.asarray(xy, dtype=float) * FLIP


def _closed(poly: np.ndarray) -> np.ndarray:
    return np.vstack([poly, poly[:1]])


def _circle(center, r, n=32) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n + 1)
    return np.asarray(center) + r * np.stack([np.cos(a), np.sin(a)], axis=1)


def blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(origin="/world", name="Top-down", background=[235, 235, 238]),
            rrb.Vertical(
                rrb.Spatial2DView(origin="/camera", name="First-person camera"),
                rrb.TimeSeriesView(origin="/plots", name="Signals"),
                rrb.TextLogView(origin="/events", name="Events"),
                row_shares=[3, 3, 1],
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )


class RerunViz:
    def __init__(self, app_id: str = "rc_sandbox", spawn: bool = True, save_path: str | None = None):
        rr.init(app_id)
        if save_path:
            rr.save(save_path, default_blueprint=blueprint())
            return
        if spawn:
            # The viewer ships with rerun-sdk next to this interpreter; find it even if the venv
            # isn't activated (i.e. not on PATH).
            exe = Path(sys.executable).parent / "rerun"
            rr.spawn(executable_path=str(exe) if exe.exists() else None, default_blueprint=blueprint())
        else:
            rr.send_blueprint(blueprint())
        self._room: Room | None = None

    # ------------------------------------------------------------------ static
    def log_room(self, room: Room):
        """Draw the room. Static, but re-logged when the room changes mid-session."""
        self._room = room
        rr.log("world/room", rr.Clear(recursive=True), static=True)
        strips, colors, radii = [], [], []
        for s in room.solids:
            poly = _closed(s.corners()) if isinstance(s, Box) else _circle(s.center, s.radius)
            strips.append(_v(poly))
            colors.append(COLORS[s.color] if not s.is_wall else (120, 110, 95))
            radii.append(0.03 if s.is_wall else 0.015)
        rr.log("world/room/solids", rr.LineStrips2D(strips, colors=colors, radii=radii, draw_order=10), static=True)
        objs = room.named_objects
        if objs:
            rr.log("world/room/labels",
                   rr.Points2D(_v([o.center for o in objs]), colors=[COLORS[o.color] for o in objs],
                               radii=0.03, labels=[o.name for o in objs], show_labels=True, draw_order=11),
                   static=True)
        # floor outline + 1 m grid so scale is readable
        W, H = room.size
        grid = [_v([(x, 0), (x, H)]) for x in np.arange(0, W + 1e-6, 1.0)]
        grid += [_v([(0, y), (W, y)]) for y in np.arange(0, H + 1e-6, 1.0)]
        rr.log("world/room/grid", rr.LineStrips2D(grid, colors=[(215, 215, 222)], radii=0.005, draw_order=1),
               static=True)

    # ------------------------------------------------------------------ per step
    def set_time(self, step: int, t: float):
        rr.set_time("step", sequence=step)
        rr.set_time("sim_time", duration=t)

    def log_goal(self, point: np.ndarray | None, label: str = "goal", tolerance: float = 0.3):
        if point is None:
            rr.log("world/goal", rr.Clear(recursive=True))
            return
        rr.log("world/goal/marker", rr.Points2D(_v([point]), colors=[(0, 170, 0)], radii=0.06, labels=[label],
                                                show_labels=True, draw_order=30))
        rr.log("world/goal/tolerance", rr.LineStrips2D([_v(_circle(point, tolerance))], colors=[(0, 170, 0)],
                                                       radii=0.01, draw_order=29))

    def log_car(self, state: np.ndarray, car: CarParams, collided: bool = False):
        color = (230, 40, 40) if collided else (20, 20, 20)
        rr.log("world/car/body", rr.LineStrips2D([_v(_closed(car_footprint(state, car)))], colors=[color],
                                                  radii=0.012, draw_order=50))
        nose = 0.35 * np.array([np.cos(state[IH]), np.sin(state[IH])])
        rr.log("world/car/heading", rr.Arrows2D(origins=_v([state[:2]]), vectors=_v([nose]),
                                                colors=[(220, 30, 30)], radii=0.012, draw_order=51))

    def log_trail(self, trail: np.ndarray):
        trail = np.asarray(trail)[-3000:, :2]
        if len(trail) > 1:
            rr.log("world/trail", rr.LineStrips2D([_v(trail)], colors=[(30, 110, 230)], radii=0.01, draw_order=40))

    def log_image(self, image: np.ndarray | None):
        if image is not None:
            rr.log("camera/image", rr.Image(image))

    def log_scalars(self, **values: float):
        for k, v in values.items():
            if v is not None:
                rr.log(f"plots/{k}", rr.Scalars(float(v)))

    def log_event(self, text: str, level: str = "INFO"):
        rr.log("events", rr.TextLog(text, level=level))

    def log_step(self, env, action: np.ndarray, info: dict):
        """Convenience: everything about one env step."""
        s = env.car.state.to_array()
        self.set_time(env.steps, env.t)
        self.log_car(s, env.car_params, collided=info.get("collided", False))
        self.log_trail(np.array(env.trail))
        self.log_image(env.observation().image)
        self.log_scalars(speed=s[IV], steer_angle=s[IS], steer_cmd=action[0], throttle_cmd=action[1],
                         goal_dist=info.get("goal_dist"))
        if info.get("collided"):
            self.log_event(f"collision with {', '.join(info['collision_objects'])}", "WARN")
        if info.get("reached"):
            self.log_event("goal reached")
