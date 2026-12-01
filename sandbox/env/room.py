"""Rooms: outer walls, interior walls, named/colored obstacles (boxes and circles), start pose, goal.

All solids are either oriented boxes or circles. Two kinds of geometry queries:

* `collides(state)`   exact car-rectangle vs. solids test (used by the env, ground truth)
* `sdf(points)`       batched signed distance from points to the nearest solid
                      (used by the planner/scorer on thousands of imagined states)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from sandbox.env.car import CarParams, CarState, car_discs, car_footprint
from sandbox.goals.schema import Goal

# Flat-shading palette (RGB 0-255). Names are what language goals can refer to.
COLORS: dict[str, tuple[int, int, int]] = {
    "red": (210, 45, 45),
    "green": (50, 160, 70),
    "blue": (45, 85, 200),
    "yellow": (230, 200, 40),
    "orange": (235, 130, 30),
    "purple": (130, 60, 170),
    "white": (235, 235, 235),
    "black": (40, 40, 40),
    "brown": (140, 95, 55),
    "gray": (128, 128, 128),
    "wall": (200, 190, 170),
}

WALL_THICKNESS = 0.1


@dataclass
class Box:
    name: str
    center: tuple[float, float]
    size: tuple[float, float]  # full extent along local x, local y
    yaw: float = 0.0
    color: str = "brown"
    height: float = 0.3
    is_wall: bool = False

    @property
    def shape(self) -> str:
        return "box"

    def corners(self) -> np.ndarray:
        """(4, 2) corners counter-clockwise in world frame."""
        hx, hy = self.size[0] / 2, self.size[1] / 2
        local = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return local @ np.array([[c, -s], [s, c]]).T + np.asarray(self.center)


@dataclass
class Circle:
    name: str
    center: tuple[float, float]
    radius: float
    color: str = "red"
    height: float = 0.35
    is_wall: bool = False

    @property
    def shape(self) -> str:
        return "circle"


Solid = Box | Circle


@dataclass
class Room:
    name: str
    size: tuple[float, float]  # room spans [0, W] x [0, H]
    walls: list[Box] = field(default_factory=list)  # interior walls (outer ones are added automatically)
    objects: list[Solid] = field(default_factory=list)
    start: tuple[float, float, float] = (0.5, 0.5, 0.0)  # x, y, heading
    goal: Goal | None = None
    wall_height: float = 0.6

    def __post_init__(self):
        W, H, t = self.size[0], self.size[1], WALL_THICKNESS
        outer = [
            Box("wall_south", (W / 2, -t / 2), (W + 2 * t, t), 0.0, "wall", self.wall_height, True),
            Box("wall_north", (W / 2, H + t / 2), (W + 2 * t, t), 0.0, "wall", self.wall_height, True),
            Box("wall_west", (-t / 2, H / 2), (t, H), 0.0, "wall", self.wall_height, True),
            Box("wall_east", (W + t / 2, H / 2), (t, H), 0.0, "wall", self.wall_height, True),
        ]
        for w in self.walls:
            w.is_wall, w.color, w.height = True, "wall", self.wall_height
        self.solids: list[Solid] = outer + list(self.walls) + list(self.objects)
        self._build_arrays()

    # ------------------------------------------------------------------ arrays
    def _build_arrays(self):
        boxes = [s for s in self.solids if isinstance(s, Box)]
        circles = [s for s in self.solids if isinstance(s, Circle)]
        self.box_list, self.circle_list = boxes, circles
        self._box_c = np.array([b.center for b in boxes], dtype=float).reshape(-1, 2)
        self._box_half = np.array([b.size for b in boxes], dtype=float).reshape(-1, 2) / 2
        yaw = np.array([b.yaw for b in boxes], dtype=float)
        self._box_cos, self._box_sin = np.cos(yaw), np.sin(yaw)
        self._circ_c = np.array([c.center for c in circles], dtype=float).reshape(-1, 2)
        self._circ_r = np.array([c.radius for c in circles], dtype=float)

    def object(self, name: str) -> Solid:
        for s in self.solids:
            if s.name == name:
                return s
        raise KeyError(f"no object named {name!r} in room {self.name!r}")

    @property
    def named_objects(self) -> list[Solid]:
        """Non-wall objects (what goals can point at)."""
        return [s for s in self.solids if not s.is_wall]

    # ------------------------------------------------------------------ sdf
    def sdf_per_solid(self, points: np.ndarray) -> np.ndarray:
        """Signed distance from points (..., 2) to every solid -> (..., n_boxes + n_circles).

        Columns are ordered as self.box_list followed by self.circle_list.
        """
        p = np.asarray(points, dtype=float)[..., None, :]  # (..., 1, 2)
        out = []
        if len(self._box_c):
            d = p - self._box_c  # (..., B, 2)
            lx = d[..., 0] * self._box_cos + d[..., 1] * self._box_sin
            ly = -d[..., 0] * self._box_sin + d[..., 1] * self._box_cos
            qx = np.abs(lx) - self._box_half[:, 0]
            qy = np.abs(ly) - self._box_half[:, 1]
            outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
            inside = np.minimum(np.maximum(qx, qy), 0)
            out.append(outside + inside)
        if len(self._circ_c):
            out.append(np.linalg.norm(p - self._circ_c, axis=-1) - self._circ_r)
        return np.concatenate(out, axis=-1)

    @property
    def solid_order(self) -> list[Solid]:
        return self.box_list + self.circle_list

    def sdf(self, points: np.ndarray) -> np.ndarray:
        """Signed distance (..., ) from points (..., 2) to the nearest solid. Negative = inside."""
        return self.sdf_per_solid(points).min(axis=-1)

    # ------------------------------------------------------------------ exact collision
    def collisions(self, state: CarState | np.ndarray, car: CarParams) -> list[str]:
        """Names of all solids the car body rectangle overlaps."""
        s = state.to_array() if isinstance(state, CarState) else np.asarray(state)
        poly = car_footprint(s, car)
        hits = []
        for solid in self.solids:
            if isinstance(solid, Box):
                if _polygons_overlap(poly, solid.corners()):
                    hits.append(solid.name)
            elif _point_poly_distance(np.asarray(solid.center), poly) <= solid.radius:
                hits.append(solid.name)
        return hits

    def raycast(self, origin, angles, max_range: float = 3.0) -> np.ndarray:
        """Distance (R,) from `origin` along each world-frame angle to the first solid (a cheap lidar)."""
        o = np.asarray(origin, dtype=float)
        a = np.asarray(angles, dtype=float)
        d = np.stack([np.cos(a), np.sin(a)], axis=1)  # (R, 2)
        best = np.full(len(a), max_range)
        if len(self.box_list):
            p = np.array([b.corners() for b in self.box_list]).reshape(-1, 2)  # all edges' start points
            e = np.array([np.roll(b.corners(), -1, axis=0) - b.corners() for b in self.box_list]).reshape(-1, 2)
            po = p - o  # (S, 2)
            denom = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]  # (R, S)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (po[None, :, 0] * e[None, :, 1] - po[None, :, 1] * e[None, :, 0]) / denom
                u = (po[None, :, 0] * d[:, None, 1] - po[None, :, 1] * d[:, None, 0]) / denom
            ok = (np.abs(denom) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
            best = np.minimum(best, np.where(ok, t, np.inf).min(axis=1))
        if len(self.circle_list):
            oc = o - self._circ_c  # (C, 2)
            b = d @ oc.T  # (R, C)
            c = np.sum(oc**2, axis=1) - self._circ_r**2
            disc = b**2 - c
            tc = np.where(disc >= 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
            tc = np.where(tc > 0, tc, np.where(c <= 0, 0.0, np.inf))  # inside a circle -> 0
            best = np.minimum(best, tc.min(axis=1))
        return best

    def collides(self, state, car: CarParams) -> bool:
        return len(self.collisions(state, car)) > 0

    # ------------------------------------------------------------------ goals
    def goal_point(self, goal: Goal | None = None) -> np.ndarray:
        goal = goal or self.goal
        if goal is None:
            raise ValueError("room has no goal")
        if isinstance(goal.target, str):
            return np.asarray(self.object(goal.target).center, dtype=float)
        return np.asarray(goal.target, dtype=float)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, d: dict) -> "Room":
        walls = [
            Box(w.get("name", f"wall_{i}"), tuple(w["center"]), tuple(w["size"]), w.get("yaw", 0.0),
                "wall", d.get("wall_height", 0.6), True)
            for i, w in enumerate(d.get("walls", []))
        ]
        objects: list[Solid] = []
        for o in d.get("objects", []):
            if o["shape"] == "box":
                objects.append(Box(o["name"], tuple(o["center"]), tuple(o["size"]), o.get("yaw", 0.0),
                                   o.get("color", "brown"), o.get("height", 0.3)))
            elif o["shape"] == "circle":
                objects.append(Circle(o["name"], tuple(o["center"]), o["radius"], o.get("color", "red"),
                                      o.get("height", 0.35)))
            else:
                raise ValueError(f"unknown shape {o['shape']!r}")
        goal = Goal.from_dict(d["goal"]) if d.get("goal") else None
        return cls(d["name"], tuple(d["size"]), walls, objects, tuple(d.get("start", (0.5, 0.5, 0.0))),
                   goal, d.get("wall_height", 0.6))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Room":
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))


# ---------------------------------------------------------------------- geometry helpers
def _polygons_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test for two convex polygons (k, 2)."""
    for poly in (a, b):
        edges = np.roll(poly, -1, axis=0) - poly
        normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
        pa, pb = a @ normals.T, b @ normals.T
        if np.any((pa.max(0) < pb.min(0)) | (pb.max(0) < pa.min(0))):
            return False
    return True


def _point_poly_distance(pt: np.ndarray, poly: np.ndarray) -> float:
    """Distance from a point to a convex polygon (0 if inside)."""
    edges = np.roll(poly, -1, axis=0) - poly
    normals = np.stack([edges[:, 1], -edges[:, 0]], axis=1)  # outward for CCW polygons
    if np.all(np.sum((pt - poly) * normals, axis=1) <= 0):
        return 0.0
    t = np.clip(np.sum((pt - poly) * edges, axis=1) / np.sum(edges * edges, axis=1), 0, 1)
    closest = poly + t[:, None] * edges
    return float(np.min(np.linalg.norm(closest - pt, axis=1)))


# ---------------------------------------------------------------------- loading + random rooms
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "rooms"


def list_rooms() -> list[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))


def load_room(name_or_path: str) -> Room:
    p = Path(name_or_path)
    if not p.suffix:
        p = CONFIG_DIR / f"{name_or_path}.yaml"
    return Room.from_yaml(p)


def free_space_grid(room: Room, clearance: float, res: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean occupancy grid of cells whose center is at least `clearance` from any solid."""
    xs = np.arange(res / 2, room.size[0], res)
    ys = np.arange(res / 2, room.size[1], res)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    free = room.sdf(np.stack([gx, gy], axis=-1)) > clearance
    return free, xs, ys


def reachable(room: Room, a: np.ndarray, b: np.ndarray, clearance: float, res: float = 0.05) -> bool:
    """BFS on the free-space grid: is there a corridor of width 2*clearance from a to b?"""
    from collections import deque

    free, xs, ys = free_space_grid(room, clearance, res)
    ia = (int(np.clip(a[0] // res, 0, len(xs) - 1)), int(np.clip(a[1] // res, 0, len(ys) - 1)))
    ib = (int(np.clip(b[0] // res, 0, len(xs) - 1)), int(np.clip(b[1] // res, 0, len(ys) - 1)))
    if not free[ia] or not free[ib]:
        return False
    seen = np.zeros_like(free)
    seen[ia] = True
    q = deque([ia])
    while q:
        i, j = q.popleft()
        if (i, j) == ib:
            return True
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < free.shape[0] and 0 <= nj < free.shape[1] and free[ni, nj] and not seen[ni, nj]:
                seen[ni, nj] = True
                q.append((ni, nj))
    return False


_OBJ_KINDS = [
    # (base name, shape, size/radius range, height)
    ("box", "box", (0.25, 0.6), 0.30),
    ("crate", "box", (0.3, 0.5), 0.40),
    ("backpack", "circle", (0.12, 0.2), 0.35),
    ("chair_leg", "circle", (0.02, 0.03), 0.45),
    ("bin", "circle", (0.12, 0.18), 0.40),
]
_OBJ_COLORS = ["red", "green", "blue", "yellow", "orange", "purple", "white", "black", "brown"]


def random_room(rng: np.random.Generator, car: CarParams | None = None, n_objects: int | None = None,
                max_tries: int = 50) -> Room:
    """Random rectangular room, optional dividing wall with a doorway, scattered named obstacles.

    Guarantees a collision-free start, a free goal point, and a drivable corridor between them.
    """
    car = car or CarParams()
    clearance = car.width / 2 + 0.08
    for _ in range(max_tries):
        W, H = rng.uniform(4.0, 8.0), rng.uniform(3.0, 6.0)
        walls = []
        if rng.random() < 0.5:  # dividing wall with a door
            x = rng.uniform(0.35, 0.65) * W
            door = rng.uniform(0.6, 1.0)
            dy = rng.uniform(0.5, H - 0.5 - door)
            if dy > 0.05:
                walls.append(Box("divider_a", (x, dy / 2), (WALL_THICKNESS, dy)))
            top = H - dy - door
            if top > 0.05:
                walls.append(Box("divider_b", (x, dy + door + top / 2), (WALL_THICKNESS, top)))
        objects: list[Solid] = []
        counts: dict[str, int] = {}
        for _ in range(n_objects if n_objects is not None else rng.integers(3, 10)):
            base, shape, (lo, hi), height = _OBJ_KINDS[rng.integers(len(_OBJ_KINDS))]
            color = _OBJ_COLORS[rng.integers(len(_OBJ_COLORS))]
            stem = f"{color}_{base}"
            counts[stem] = counts.get(stem, 0) + 1
            name = stem if counts[stem] == 1 else f"{stem}_{counts[stem]}"
            c = (rng.uniform(0.3, W - 0.3), rng.uniform(0.3, H - 0.3))
            if shape == "box":
                objects.append(Box(name, c, (rng.uniform(lo, hi), rng.uniform(lo, hi)), rng.uniform(-np.pi, np.pi),
                                   color, height))
            else:
                objects.append(Circle(name, c, rng.uniform(lo, hi), color, height))
        room = Room("random", (W, H), walls, objects)
        task = sample_start_goal(room, rng, car, tries=5)
        if task is None:
            continue
        room.start, goal = task
        room.goal = Goal(target=goal)
        return room
    raise RuntimeError("could not generate a valid random room")


def sample_start_goal(room: Room, rng: np.random.Generator, car: CarParams | None = None, min_dist: float = 1.5,
                      tries: int = 50) -> tuple[tuple[float, float, float], tuple[float, float]] | None:
    """Random collision-free start pose and a reachable free goal point at least `min_dist` away."""
    car = car or CarParams()
    clearance = car.width / 2 + 0.08
    free, xs, ys = free_space_grid(room, clearance + 0.15)
    cells = np.argwhere(free)
    if len(cells) < 20:
        return None
    for _ in range(tries):
        a, b = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
        pa, pb = np.array([xs[a[0]], ys[a[1]]]), np.array([xs[b[0]], ys[b[1]]])
        if np.linalg.norm(pa - pb) < min_dist or not reachable(room, pa, pb, clearance):
            continue
        start = CarState(pa[0], pa[1], rng.uniform(-np.pi, np.pi))
        for _ in range(16):  # rotate the start heading until the car's disc cover is clear
            centers, r = car_discs(start.to_array(), car)
            if room.sdf(centers).min() - r > 0.03:
                return (float(start.x), float(start.y), float(start.heading)), (float(pb[0]), float(pb[1]))
            start.heading += np.pi / 8
    return None
