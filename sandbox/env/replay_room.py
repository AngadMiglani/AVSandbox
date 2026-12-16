"""Real places with real people's recorded walks, to drive in (EXPERIMENTS #24).

From a held-out EgoWalk recording: the fixed things the depth camera saw over ~20 s become the room (a floor plan grid), and
every person it tracked becomes a mover that replays their real path, speed, stops and turns included. The virtual car then
drives in closed loop from where the camera was to where it was ~12 s later. Nobody in the recording reacts to the car, so
this is harder than reality on that point: a real person would step aside.

Everything is stored at half size (real_scans.SHRINK): the sandbox's 0.4 m car at up to 1 m/s is a 0.8 m delivery robot at up
to 2 m/s in the real place. Space the camera never saw counts as blocked.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sandbox.env.movers import DynamicRoom
from sandbox.env.room import Circle
from sandbox.goals.schema import Goal
from sandbox.render.floorplan_room import room_from_grid


@dataclass
class TrackMover:
    """A person replaying a recorded path. Out of the recording's view: straight on for up to 2 s, then gone."""

    name: str
    t: np.ndarray  # (K,) s
    xy: np.ndarray  # (K, 2) room frame
    radius: float = 0.125
    color: str = "blue"
    height: float = 0.8
    AWAY = np.array([-50.0, -50.0])

    def center(self, t: float) -> np.ndarray:
        t = float(t)
        if t < self.t[0] - 2.0 or t > self.t[-1] + 2.0:
            return self.AWAY
        if self.t[0] <= t <= self.t[-1]:
            return np.array([np.interp(t, self.t, self.xy[:, 0]), np.interp(t, self.t, self.xy[:, 1])])
        k = min(5, len(self.t) - 1)
        if t < self.t[0]:
            return self.xy[0] + (self.xy[k] - self.xy[0]) / (self.t[k] - self.t[0]) * (t - self.t[0])
        return self.xy[-1] + (self.xy[-1] - self.xy[-1 - k]) / (self.t[-1] - self.t[-1 - k]) * (t - self.t[-1])

    def solid(self, t: float) -> Circle:
        return Circle(self.name, tuple(self.center(t)), self.radius, self.color, self.height)


def load_replay(path: str | Path) -> DynamicRoom:
    """A task file made by scripts/egowalk_replay.py."""
    d = np.load(path)
    base = room_from_grid(d["blocked"], float(d["res"]), Path(path).stem)
    movers = [TrackMover(f"mover_{i}", d["track_t"][a:b], d["track_xy"][a:b])
              for i, (a, b) in enumerate(d["track_range"])]
    room = DynamicRoom(base.name, base.size, base.walls, list(base.objects), tuple(d["start"]),
                       Goal(tuple(map(float, d["goal"])), tolerance_m=0.3), base.wall_height, movers)
    room.blocked, room.res = base.blocked, base.res  # for drawing
    return room
