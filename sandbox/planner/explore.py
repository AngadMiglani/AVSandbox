"""Find a named object with only the camera and the car's own sensors (EXPERIMENTS #11).

No floor plan, no goal coordinates, no true position:
  - where am I:        dead reckoning from the wheel encoder + gyro (sandbox/perception/odometry.py), start frame
  - what have I seen:  the car's own occupancy map, built from the clearance probe's rays at that estimated pose
  - where's the goal:  a detector on the camera; the box's floor contact gives the object's position

Behavior (the user's rule): if the object has been found, go to it and ignore everything else; otherwise drive toward
the nearest frontier (the edge of what the map knows). Either way the target is reached along a shortest path on the
car's own map, handed to the unchanged planner as a nearby waypoint. The safety brake stays on throughout.

Model-agnostic: the dynamics model (bicycle, reactive probe, Cosmos) only ever sees an observation whose state is the
estimate, so its paths, its clearance points and the goal are all in the same odometry frame.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from sandbox.env.camera import CameraParams
from sandbox.env.car import CarParams
from sandbox.goals.schema import Goal
from sandbox.perception.detector import locate
from sandbox.perception.occupancy import OccupancyGrid
from sandbox.perception.odometry import DeadReckoning, WheelGyroSensors


@dataclass
class ExploreConfig:
    detect_every: int = 10  # steps between detector calls (the detector is the slow part)
    min_score: float = 0.3
    lookahead_m: float = 0.8  # waypoint distance along the path on the car's own map
    frontier_reached_m: float = 0.4
    frontier_timeout_s: float = 6.0  # give up on a frontier target that isn't getting closer
    standoff_m: float = 0.15  # stop with the body center this far + half a car short of the object's floor point
    min_frontier_dist_m: float = 0.5
    trust_m: float = 2.2  # probe readings trusted up to here (spurious hits near its 3 m max range)
    stuck_s: float = 3.0  # moved less than stuck_m in this long: drop the current frontier, pick another
    stuck_m: float = 0.15
    # BUGS #17: also check every candidate against the car's own map (memory of obstacles it has seen) and forbid
    # reversing into space it has never seen or driven over (the camera only looks forward). False = the old behavior.
    own_map_collisions: bool = True
    # where the car's centerline must stay in seen-or-driven space: "reverse" (only when backing up) or "always" (also
    # forward turns, so the body never sweeps through space the camera hasn't looked at; hallway side-swipe, BUGS #17)
    blind_check: str = "always"
    # EXPERIMENTS #19: obstacles that appear on floor recently seen empty are moving things; the map keeps them only
    # this many seconds after last seeing them (OccupancyGrid.dynamic_ttl_s). None = remember everything (the original).
    forget_moving_s: float | None = None


class ObjectSeekingAgent:
    def __init__(self, inner, probe, detector, query: str, car: CarParams, cam: CameraParams,
                 sensors: WheelGyroSensors | None = None, config: ExploreConfig | None = None, grid_size_m=24.0,
                 surround=None):
        """surround: a SurroundSensor (EXPERIMENTS #21). The map, the planner's observation and the goal detector then use
        the 360 deg rig; None = the forward camera + probe, as before."""
        self.surround = surround
        self.inner, self.probe, self.detector, self.query = inner, probe, detector, query
        self.car, self.cam = car, cam
        self.sensors = sensors or WheelGyroSensors(car)
        self.cfg = config or ExploreConfig()
        self.grid_size_m = grid_size_m
        self.grid = None
        if self.cfg.own_map_collisions:  # the planner's models see the car's own map through this wrapper
            pl = inner.planner
            pl.model = OwnMapClearance(pl.model, self)
            if pl.prefilter_model is not None:
                pl.prefilter_model = OwnMapClearance(pl.prefilter_model, self)
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def set_room(self, room):
        self.inner.set_room(room)  # the scorer only uses the room for map-based options, which are off here
        self.reset()

    def reset(self):
        self.inner.reset()
        self.odom = DeadReckoning(self.car)
        self.grid = OccupancyGrid(self.grid_size_m, dynamic_ttl_s=self.cfg.forget_moving_s)
        self.sensors._prev_heading = None
        self.mode, self.object_xy, self.n_seen = "explore", None, 0
        self.frontier, self.frontier_t0, self.frontier_best = None, 0.0, np.inf
        self.blacklist: list[np.ndarray] = []
        self.k, self.t = 0, 0.0
        self.scans = []
        self.track: list[np.ndarray] = []
        self.last_detection = None
        self._last_goal = None
        # set by typed commands (sandbox/goals/command.py): stand still / drive to this point / keep this distance
        self.hold, self.fixed_goal, self.follow_m = False, None, None

    # ------------------------------------------------------------------ one step
    def act(self, env, goal_ignored: Goal = None):
        """goal_ignored: the env's goal is never read (it holds the true coordinates). The query names the object."""
        from sandbox.dynamics.reactive import HIT_FRACTION
        from sandbox.probe import N_RAYS, RAY_RANGE

        obs = env.observation()
        applied = obs.action_history[-1, 0] if obs.action_history is not None and len(obs.action_history) else 0.0
        if self.k > 0:
            self.odom.update(*self.sensors.read(env.car.state), applied_steer_cmd=applied)  # hardware sim -> estimate
        else:
            self.sensors.reset(env.car.state)
        est = self.odom.state()
        obs = replace(obs, state=est)
        s = est.to_array()

        if self.surround is not None:
            obs = self._sense_surround(obs, s)
            return self._decide(obs, est, s)
        rays = self.probe.outputs(np.asarray(obs.image)[None, None])[0, 0, :N_RAYS]
        origin = s[:2] + self.cam.mount_forward * np.array([np.cos(s[2]), np.sin(s[2])])
        self.grid.integrate_wedge(origin, s[2], np.radians(self.cam.hfov_deg), rays, RAY_RANGE, HIT_FRACTION,
                                  trust_m=self.cfg.trust_m, t=self.t)
        return self._decide(obs, est, s)

    def _sense_surround(self, obs, s):
        from sandbox.perception.surround import HIT, RAY_ANGLE, RAY_ORIGIN, SCAN_RANGE, Scan, to_world

        scan = Scan(self.t, s.copy(), self.surround.ranges())
        self.scans = [c for c in self.scans if c.t > self.t - 1.0] + [scan]
        self.grid.integrate_scan(to_world(RAY_ORIGIN, s), s[2] + RAY_ANGLE, scan.ranges, scan.ranges < HIT * SCAN_RANGE,
                                 trust_m=SCAN_RANGE - 0.2, t=self.t)
        return replace(obs, scans=self.scans)

    def _decide(self, obs, est, s):
        self.track.append(s[:2].copy())
        from sandbox.env.car import car_discs

        centers, radius = car_discs(s, self.car)
        self.grid.mark_driven(centers, radius)
        self._fields = None  # recomputed lazily when the planner plans

        replan = False
        if self.k % self.cfg.detect_every == 0 and self.fixed_goal is None and not self.hold:
            replan |= self._detect(obs.image, est)
        replan |= self._update_target(s)
        if replan:
            self.inner._queue = None  # a new target: plan now instead of finishing the old plan
        q, kk = self.inner._queue, self.inner._k
        if replan or q is None or kk >= min(self.inner.replan_every, len(q)) or self._last_goal is None:
            self._last_goal = self._goal(s)  # only needed when the planner is about to plan
        goal = self._last_goal
        self.k += 1
        self.t += self.car.dt
        return self.inner.act_obs(obs, goal)

    # ------------------------------------------------------------------ pieces
    def _detect(self, image, est) -> bool:
        if self.surround is not None:  # look through all four cameras, keep the best (then biggest) box
            from sandbox.perception.surround import view_state

            found = [(d.score, (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]), k, d)
                     for k, im in enumerate(self.surround.images()) for d in self.detector(im, self.query)]
            found = sorted((f for f in found if f[0] >= self.cfg.min_score), key=lambda f: f[:2], reverse=True)
            dets = [f[3] for f in found[:1]]
            if found:
                est = view_state(est.to_array(), found[0][2], self.cam.mount_forward)
        else:
            dets = [d for d in self.detector(image, self.query) if d.score >= self.cfg.min_score]
        self.last_detection = dets[0] if dets else None
        if not dets:
            return False
        p = locate(dets[0], est, self.cam)
        if p is None:
            return False
        first = self.object_xy is None
        self.n_seen += 1
        w = 1.0 / min(self.n_seen, 2 if self.follow_m else 5)  # running mean of the last few sightings (closer views are better)
        self.object_xy = p if first else (1 - w) * self.object_xy + w * p
        self.mode = "object"
        return first

    def _update_target(self, s) -> bool:
        if self.mode == "object" or self.fixed_goal is not None or self.hold:
            return False
        car_xy = s[:2]
        if self.frontier is not None:
            d = np.linalg.norm(self.frontier - car_xy)
            if d < self.frontier_best - 0.1:
                self.frontier_best, self.frontier_t0 = d, self.t
            stale = self.t - self.frontier_t0 > self.cfg.frontier_timeout_s
            n = int(self.cfg.stuck_s / self.car.dt)
            if len(self.track) > n and self.t - self.frontier_t0 > self.cfg.stuck_s:
                stale |= np.linalg.norm(self.track[-1] - self.track[-n]) < self.cfg.stuck_m
            if stale:
                self.blacklist.append(self.frontier)
            known = self.grid.seen[tuple(self.grid.cell(self.frontier))] and not self._is_frontier(self.frontier)
            if d > self.cfg.frontier_reached_m and not stale and not known:
                return False
        self.frontier = self._pick_frontier(s)
        self.frontier_t0, self.frontier_best = self.t, np.inf
        return True

    def _is_frontier(self, p) -> bool:
        i, j = self.grid.cell(p)
        win = self.grid.unknown[max(i - 1, 0): i + 2, max(j - 1, 0): j + 2]
        return bool(win.any())

    def _pick_frontier(self, s):
        car_xy, h = s[:2], s[2]
        best, best_cost = None, np.inf
        for p, size in self.grid.frontiers():
            v = p - car_xy
            d = np.linalg.norm(v)
            if d < self.cfg.min_frontier_dist_m or any(np.linalg.norm(p - b) < 0.8 for b in self.blacklist):
                continue
            turn = abs((np.arctan2(v[1], v[0]) - h + np.pi) % (2 * np.pi) - np.pi)
            cost = d + 0.6 * turn - 0.02 * min(size, 30)
            if cost < best_cost:
                best, best_cost = p, cost
        if best is None:  # nothing known yet (or all blacklisted): look around by heading off to one side
            best = car_xy + 1.0 * np.array([np.cos(h + 0.8), np.sin(h + 0.8)])
        return best

    def stop_point(self, car_xy) -> np.ndarray:
        """Where to stand next to the object."""
        v = self.object_xy - car_xy
        dist = np.linalg.norm(v)
        back = self.car.length / 2 + (self.follow_m or self.cfg.standoff_m)
        return self.object_xy - v / max(dist, 1e-6) * min(back, dist)

    def _goal(self, s) -> Goal:
        car_xy = s[:2]
        if self.hold:
            return Goal(tuple(car_xy), stop_at_goal=True)
        if self.fixed_goal is not None or self.mode == "object":
            stop = self.fixed_goal if self.fixed_goal is not None else self.stop_point(car_xy)
            wp = self.grid.waypoint(car_xy, stop, self.cfg.lookahead_m)
            final = np.linalg.norm(stop - car_xy) <= self.cfg.lookahead_m + 0.05
            return Goal(tuple(stop if final else wp), stop_at_goal=bool(final))
        wp = self.grid.waypoint(car_xy, self.frontier, self.cfg.lookahead_m)
        return Goal(tuple(wp), stop_at_goal=False)


class OwnMapClearance:
    """Wraps any dynamics model: each candidate's clearance becomes min(model's clearance, clearance from the car's own
    map along the path). Always: the disc cover's distance to obstacles the car has seen. Reversing, also: the disc
    centers (the car's centerline) must stay in cells it has seen or driven over; requiring the whole disc cover there
    would forbid backing up even along its own track, whose sides it never saw. Same clipping as the probe clearance,
    so the scorer is unchanged (BUGS #17)."""

    def __init__(self, model, agent: ObjectSeekingAgent, reverse_speed: float = -0.02):
        self.model, self.agent, self.reverse_speed = model, agent, reverse_speed

    def __getattr__(self, name):
        return getattr(self.model, name)

    def predict(self, obs, actions):
        from sandbox.env.car import IV, car_discs
        from sandbox.probe import CLEAR_MAX, CLEAR_MIN

        roll = self.model.predict(obs, actions)
        a, grid = self.agent, self.agent.grid
        if grid is None or roll.states is None:
            return roll
        if getattr(a, "_fields", None) is None:
            a._fields = grid.clearance_fields()
        d_occ, d_unseen = a._fields
        ex = dict(roll.extras or {})
        steps = ex.get("frame_steps", np.arange(roll.states.shape[1]))
        S = roll.states[:, steps]  # (N, F, D)
        centers, r = car_discs(S, a.car)  # (N, F, K, 2)
        ij = grid.cell(centers)
        c = d_occ[ij[..., 0], ij[..., 1]] - r - grid.res / 2  # (N, F, K) to remembered obstacles
        reversing = (S[..., IV] < self.reverse_speed)[..., None]  # (N, F, 1)
        blind = d_unseen[ij[..., 0], ij[..., 1]] - grid.res  # centerline into never-seen space -> negative
        check = np.ones_like(reversing) if a.cfg.blind_check == "always" else reversing
        c = np.where(check, np.minimum(c, blind), c)
        own = np.clip(c.min(axis=-1), CLEAR_MIN, CLEAR_MAX)  # (N, F)
        ex["clearance"] = np.minimum(ex["clearance"], own) if "clearance" in ex else own
        ex["frame_steps"] = steps
        ex["own_map_clearance"] = own
        return type(roll)(states=roll.states, frames=roll.frames, extras=ex)
