"""Moving obstacles (EXPERIMENTS #17): balls that roll back and forth along a straight track across the room.

The point: in a static room the future is just the same room from another spot, so a depth reading and a map already
know it and imagining the future can't add anything. A ball crossing the car's route is different: where it *will*
be is not in the current frame. This is the test of whether imagination helps.

`DynamicRoom` is a `Room` whose solids include the movers at its current time (`set_time`): everything that reads
the room (collision referee, camera, sdf, raycasts) sees the movers where they are now. `at(t)` returns a plain
static snapshot at another time (the "perfect imagination" renderer draws future frames from it). The car's planner
never reads the room, only the camera.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sandbox.env.room import Circle, Room


@dataclass
class Mover:
    name: str
    a: tuple[float, float]  # the track's two ends; the ball goes a -> b -> a -> ... at constant speed
    b: tuple[float, float]
    radius: float = 0.12
    speed: float = 0.35  # m/s
    phase: float = 0.0  # fraction of the round trip already done at t = 0
    color: str = "blue"
    height: float = 0.25

    def center(self, t: float) -> np.ndarray:
        a, b = np.asarray(self.a, float), np.asarray(self.b, float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-9:
            return a
        s = (self.phase * 2 * L + self.speed * t) % (2 * L)
        return a + (b - a) / L * (s if s <= L else 2 * L - s)

    def solid(self, t: float) -> Circle:
        return Circle(self.name, tuple(self.center(t)), self.radius, self.color, self.height)


@dataclass
class DynamicRoom(Room):
    movers: list[Mover] = field(default_factory=list)

    def __post_init__(self):
        self.t = 0.0
        super().__post_init__()
        self.static_solids = list(self.solids)
        self.set_time(0.0)

    @property
    def moving_solids(self) -> list[Circle]:
        return [m.solid(self.t) for m in self.movers]

    def set_time(self, t: float):
        self.t = float(t)
        self.solids = self.static_solids + self.moving_solids
        self._build_arrays()

    def at(self, t: float) -> Room:
        """A static snapshot with the movers frozen where they are at time t."""
        snap = Room(self.name, self.size, self.walls, list(self.objects) + [m.solid(t) for m in self.movers],
                    self.start, self.goal, self.wall_height)
        return snap


def mover_hit(room: Room, names: list[str]) -> bool:
    return any(n.startswith("mover") for n in names) and isinstance(room, DynamicRoom)


def add_crossing_movers(room: Room, rng: np.random.Generator, start_xy, goal_xy, n: int = 2,
                        speed: tuple[float, float] = (0.25, 0.5), radius: tuple[float, float] = (0.1, 0.15),
                        min_len: float = 0.8, keep_clear_of_start_m: float = 0.7) -> DynamicRoom:
    """Room + n balls whose tracks cross the straight line from the start to the goal (so they cross the car's way),
    each track running through free space wall to obstacle, a random speed and phase. The ball never starts within
    keep_clear_of_start_m of the car."""
    start_xy, goal_xy = np.asarray(start_xy, float), np.asarray(goal_xy, float)
    d = goal_xy - start_xy
    movers: list[Mover] = []
    colors = ["blue", "yellow", "purple", "green"]
    for i in range(n):
        for _ in range(60):
            r = rng.uniform(*radius)
            mid = start_xy + rng.uniform(0.3, 0.75) * d
            ang = np.arctan2(d[1], d[0]) + np.pi / 2 + rng.uniform(-0.5, 0.5)
            u = np.array([np.cos(ang), np.sin(ang)])
            if room.sdf(mid[None])[0] < r + 0.05:
                continue
            ends = []
            for sgn in (1, -1):  # walk out from the middle until something is within the ball's radius
                k = 0.0
                while k < 3.0 and room.sdf((mid + sgn * (k + 0.05) * u)[None])[0] > r + 0.05:
                    k += 0.05
                ends.append(mid + sgn * k * u)
            a, b = ends
            if np.linalg.norm(b - a) < min_len:
                continue
            m = Mover(f"mover_{i}", tuple(a), tuple(b), r, rng.uniform(*speed), rng.uniform(0, 1),
                      colors[i % len(colors)])
            if np.linalg.norm(m.center(0.0) - start_xy) < keep_clear_of_start_m + r:
                continue
            if any(np.linalg.norm(m.center(0.0) - o.center(0.0)) < r + o.radius + 0.1 for o in movers):
                continue
            movers.append(m)
            break
    return DynamicRoom(room.name, room.size, room.walls, list(room.objects), room.start, room.goal,
                       room.wall_height, movers)
