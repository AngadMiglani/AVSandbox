"""All Rerun drawing lives here.

Layout: top-down room (left) | first-person camera + time-series signals (right).
World coordinates are meters with y up; Rerun 2D views have y down, so y is flipped on log.

Entity tree:
  world/room/...      static walls + objects (+ labels)
  world/goal          goal marker
  world/car           car outline + heading arrow
  world/trail         executed path
  world/plan/...      imagined candidate paths (colored by cost) and the chosen plan
  camera/image        first-person frame
  plots/signals/...   car state and commands over time
  plots/cost/...      cost breakdown of the chosen plan over time
  plots/planner/...   planning time, fraction of collision-free candidates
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
                rrb.Tabs(rrb.Spatial2DView(origin="/camera", name="First-person camera"),
                         rrb.Spatial2DView(origin="/dream", name="Dream view (video models)")),
                rrb.Tabs(rrb.TimeSeriesView(origin="/plots/signals", name="Signals"),
                         rrb.TimeSeriesView(origin="/plots/planner", name="Planner")),
                rrb.TimeSeriesView(origin="/plots/cost", name="Chosen plan: cost breakdown"),
                rrb.TextLogView(origin="/events", name="Events"),
                row_shares=[3, 2, 2, 1],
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

    def log_dream(self, mosaic: np.ndarray):
        """Real frame + each candidate's imagined frames (sandbox/viz/dream.py)."""
        rr.log("dream/candidates", rr.Image(mosaic))

    def log_scalars(self, group: str = "signals", **values: float):
        for k, v in values.items():
            if v is not None:
                rr.log(f"plots/{group}/{k}", rr.Scalars(float(v)))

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

    def log_plan(self, plan, car: CarParams, safety_info: dict | None = None, max_drawn: int = 128,
                 reference_states: np.ndarray | None = None):
        """Every imagined candidate path colored by cost, the chosen plan highlighted, cost breakdown.

        reference_states: (H, D) the chosen plan rolled through the true physics. When the planner
        uses a learned model, the gap between this and the chosen (imagined) path is the model's
        error, live. Works for any DynamicsModel that predicts states; video-only models are
        drawn by the dream view (log_dream).
        """
        from sandbox.goals.geometry import body_centers

        roll, sc = plan.rollout, plan.score
        if roll.states is not None:
            paths = body_centers(roll.states, car)[:max_drawn]  # (N, H, 2)
            cost = sc.total[:max_drawn]
            ok = ~sc.collides[:max_drawn]
            colors = np.zeros((len(cost), 4), dtype=np.uint8)
            if ok.any():
                # rank-normalize among collision-free candidates: green (best) -> orange (worst)
                rank = np.argsort(np.argsort(cost[ok])) / max(ok.sum() - 1, 1)
                g = np.array([40, 180, 90]), np.array([245, 150, 40])
                colors[ok, :3] = ((1 - rank)[:, None] * g[0] + rank[:, None] * g[1]).astype(np.uint8)
                colors[ok, 3] = (200 - 120 * rank).astype(np.uint8)
            colors[~ok] = (220, 50, 50, 45)
            rr.log("world/plan/candidates", rr.LineStrips2D([_v(p) for p in paths], colors=colors, radii=0.006,
                                                            draw_order=20))
        else:
            rr.log("world/plan/candidates", rr.Clear(recursive=False))
        if plan.plan_states is not None:
            rr.log("world/plan/chosen", rr.LineStrips2D([_v(body_centers(plan.plan_states, car))],
                                                        colors=[(20, 90, 230)], radii=0.02, draw_order=45,
                                                        labels=[f"{plan.chose} cost={plan.plan_cost:.1f}"]))
        if reference_states is not None:
            ref = body_centers(reference_states, car)
            rr.log("world/plan/true_physics", rr.LineStrips2D([_v(ref)], colors=[(20, 20, 20)], radii=0.008,
                                                               draw_order=46, labels=["true physics"]))
            if plan.plan_states is not None:
                gap = np.linalg.norm(body_centers(plan.plan_states, car) - ref, axis=-1)
                self.log_scalars("planner", model_error_2s_m=float(gap[-1]), model_error_1s_m=float(gap[len(gap) // 2]))
        self.log_scalars("cost", total=plan.plan_cost, **plan.plan_terms)
        n = len(sc.total)
        self.log_scalars("planner", plan_ms=plan.plan_time * 1000.0,
                         collision_free_frac=float((~sc.collides).sum()) / max(n, 1))
        if safety_info and safety_info.get("emergency_stop"):
            self.log_event("safety filter: emergency stop", "WARN")
