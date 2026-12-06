"""Scores imagined futures. Sees only a Goal and a Rollout (plus the map, unless camera-only), never language or motors.

Every term is returned separately so the visualizer can show *why* a plan won.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sandbox.dynamics.base import Rollout
from sandbox.env.car import IH, IV, CarParams, car_discs
from sandbox.env.room import Room
from sandbox.goals.geometry import body_centers, goal_distance_points
from sandbox.goals.schema import Goal
from sandbox.planner.costmap import GoalField

TERMS = ("collision", "goal", "heading", "proximity", "smoothness", "speed")


@dataclass
class ScoreWeights:
    collision: float = 1000.0  # per colliding candidate (+ more the sooner it hits)
    goal_terminal: float = 6.0  # geodesic distance at the end of the horizon
    goal_running: float = 2.0  # mean geodesic distance over the horizon (rewards getting there sooner)
    heading: float = 3.0  # facing-type relations: misalignment with the target
    proximity: float = 40.0  # squared intrusion into the safety margin, summed over steps x discs
    proximity_margin: float = 0.12  # m of clearance beyond the car's disc cover
    smoothness: float = 0.4  # squared action changes
    speed_limit: float = 0.8  # m/s
    speed: float = 20.0  # squared speed over the limit
    reverse: float = 1.0  # mild preference for driving forward
    stop: float = 8.0  # speed^2 near the goal when stop_at_goal
    stop_radius: float = 0.6  # m
    # Where collisions come from. "map": the car's disc cover vs. the room SDF (default). "probe": a video
    # model's per-frame clearance (rollout.extras["clearance"], e.g. from sandbox/probe.py) -- no map
    # needed for safety. "both": either one flags a hit.
    collision_source: str = "map"
    probe_hit_m: float = 0.02  # probe clearance below this = collision
    # Goal progress. "geodesic": shortest drivable route on the floor plan (default; uses the map).
    # "euclidean": straight-line distance to the destination point, like a GPS waypoint handed to the car;
    # no floor plan (EXPERIMENTS #9, camera-only driving).
    goal_source: str = "geodesic"
    # euclidean + an object target (e.g. "near red_backpack"): only the object's center is given, so aim to stop
    # this assumed object radius + half a car short of it instead of driving into it (BUGS #13)
    goal_standoff_m: float = 0.25


@dataclass
class ScoreResult:
    total: np.ndarray  # (N,)
    terms: dict[str, np.ndarray]  # term -> (N,)
    collides: np.ndarray  # (N,) bool
    first_collision: np.ndarray  # (N,) step index of first collision, H if none
    goal_dist: np.ndarray  # (N, H) geodesic distance along each candidate


class Scorer:
    def __init__(self, room: Room, car: CarParams, weights: ScoreWeights | None = None):
        self.room, self.car = room, car
        self.w = weights or ScoreWeights()
        self._field: GoalField | None = None
        self._field_key = None

    def set_room(self, room: Room):
        self.room, self._field, self._field_key = room, None, None

    def field(self, goal: Goal) -> GoalField:
        key = (id(self.room), repr(goal.to_dict()))
        if key != self._field_key:
            self._field, self._field_key = GoalField(self.room, goal, self.car), key
        return self._field

    def clearance(self, states: np.ndarray) -> np.ndarray:
        """Clearance (...,) of the car's disc cover from the nearest solid; < 0 counts as collision."""
        centers, radius = car_discs(np.asarray(states, dtype=float), self.car)
        return (self.room.sdf(centers) - radius).min(axis=-1)

    def score(self, rollout: Rollout, actions: np.ndarray, goal: Goal, prev_action: np.ndarray | None = None,
              start_state: np.ndarray | None = None) -> ScoreResult:
        if rollout.states is None:
            raise NotImplementedError("video rollouts need a frame-to-state probe (sandbox/probe.py)")
        w, car = self.w, self.car
        S = rollout.states  # (N, H, D)
        N, H, _ = S.shape

        # --- collisions + proximity from the disc cover vs. the SDF (skipped entirely without a map)
        if w.collision_source != "probe":
            centers, radius = car_discs(S, car)  # (N, H, K, 2)
            clearance = self.room.sdf(centers) - radius  # (N, H, K)
            # If noise already pushed the car inside the (conservative) disc margin, only count
            # futures that go deeper as collisions; otherwise every candidate "collides" at step 0,
            # all plans score the same, and the car can't choose the way out.
            threshold = 0.0
            if start_state is not None:
                threshold = min(0.0, float(self.clearance(start_state)) - 1e-3)
            hit = (clearance < threshold).any(axis=-1)  # (N, H)
            intrusion = np.clip(w.proximity_margin - clearance, 0, None)
            proximity = w.proximity * (intrusion**2).sum(axis=(1, 2)) / H
        if w.collision_source != "map":
            if "clearance" not in rollout.extras:
                raise ValueError("collision_source needs rollout.extras['clearance'] (a video model with a probe)")
            pc = np.asarray(rollout.extras["clearance"])  # (N, K) at the video frames
            steps = np.asarray(rollout.extras["frame_steps"])
            probe_hit = np.zeros((N, H), bool)
            probe_hit[:, steps] = pc < w.probe_hit_m
            probe_prox = w.proximity * (np.clip(w.proximity_margin - pc, 0, None) ** 2).sum(axis=1) / len(steps)
            if w.collision_source == "probe":
                hit, proximity = probe_hit, probe_prox
            else:
                hit, proximity = hit | probe_hit, proximity + probe_prox
        collides = hit.any(axis=1)
        first = np.where(collides, hit.argmax(axis=1), H)
        collision = w.collision * collides * (1.0 + (H - first) / H)

        # --- goal progress at the body center: geodesic (floor plan) or straight-line (destination point only)
        bc = body_centers(S, car)
        if w.goal_source == "euclidean":
            gd = np.linalg.norm(bc - self.room.goal_point(goal), axis=-1)  # the destination's coordinates only
            if isinstance(goal.target, str):
                gd = np.maximum(gd - (car.length / 2 + w.goal_standoff_m), 0.0)
        else:
            gd = self.field(goal)(bc)  # (N, H)
        goal_cost = w.goal_terminal * gd[:, -1] + w.goal_running * gd.mean(axis=1)

        # --- heading alignment: only for relations that care which way the car points
        heading = np.zeros(N)
        if goal.relation == "facing":
            tgt = self.room.goal_point(goal)
            bearing = np.arctan2(tgt[1] - bc[..., 1], tgt[0] - bc[..., 0])
            dist = gd if w.goal_source == "euclidean" else goal_distance_points(bc, goal, self.room, car)
            near = np.clip(1.0 - dist / 1.0, 0, 1)
            heading = w.heading * (near * (1 - np.cos(bearing - S[..., IH]))).mean(axis=1)

        # --- smoothness of the commands (including the jump from the last executed action)
        a = np.asarray(actions, dtype=float)
        prev = np.zeros(2) if prev_action is None else np.asarray(prev_action, dtype=float)
        da = np.diff(np.concatenate([np.broadcast_to(prev, (N, 1, 2)), a], axis=1), axis=1)
        smooth = w.smoothness * (da**2).sum(axis=(1, 2))

        # --- speed: over-limit, reversing, and stopping at the goal
        v = S[..., IV]
        speed = w.speed * (np.clip(np.abs(v) - w.speed_limit, 0, None) ** 2).sum(axis=1) / H * 10
        speed += w.reverse * np.clip(-v, 0, None).mean(axis=1)
        if goal.stop_at_goal:
            near_goal = np.clip(1.0 - gd / w.stop_radius, 0, 1)
            speed += w.stop * (near_goal * v**2).mean(axis=1)

        terms = {"collision": collision, "goal": goal_cost, "heading": heading, "proximity": proximity,
                 "smoothness": smooth, "speed": speed}
        total = sum(terms.values())
        return ScoreResult(total, terms, collides, first, gd)
