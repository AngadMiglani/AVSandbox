"""Realistic rooms (EXPERIMENTS #13): pure-numpy geometry shared by the Blender scripts and the tests.

- car_camera_pose: where the car's forward camera sits in a Blender room for a sim state (x, y, heading): 0.28 m ahead
  of the rear axle, 0.12 m above the floor, level, looking along the heading (same as CameraParams / COSMOS_CAMERA).
- slab_occupancy: the referee's floor plan. Every mesh triangle that reaches into the height slab the car occupies
  (default 0.02-0.15 m above the floor) is clipped to the slab and rasterized onto a grid (0.05 m). Rugs and the floor
  itself are below the slab, so the car can drive over them; table tops are above it, but their legs are inside.
  Used only to judge collisions / success, never shown to the car.
- floor_mask / estimate_floor_z: where the floor is (inside the room) and at what height.
- pick_poses: spread-out, collision-free car poses inside the room, facing its middle.

No Blender, no scipy (runs in Blender's bundled Python too).
"""

from __future__ import annotations

import numpy as np

CAMERA_FORWARD = 0.28  # sandbox.env.camera.CameraParams.mount_forward
CAMERA_HEIGHT = 0.12  # ... .mount_height
CAR_SLAB = (0.02, 0.15)  # m above the floor: the car body's height range


# ---------------------------------------------------------------------------------------------------- camera pose
def car_camera_pose(x: float, y: float, heading: float, floor_z: float = 0.0, forward: float = CAMERA_FORWARD,
                    height: float = CAMERA_HEIGHT) -> tuple[np.ndarray, np.ndarray]:
    """Blender camera (location, XYZ euler) for a car at (x, y, heading). A Blender camera looks down its local -Z
    with +Y up: rotating (90 deg, 0, heading - 90 deg) makes it look along `heading`, level."""
    loc = np.array([x + forward * np.cos(heading), y + forward * np.sin(heading), floor_z + height])
    return loc, np.array([np.pi / 2, 0.0, heading - np.pi / 2])


def euler_xyz_matrix(euler) -> np.ndarray:
    """Blender's XYZ euler -> rotation matrix (R = Rz @ Ry @ Rx)."""
    a, b, c = euler
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


# ---------------------------------------------------------------------------------------------------- slicing
def _clip(poly: np.ndarray, z: float, keep_above: bool) -> np.ndarray:
    """Sutherland-Hodgman: clip a polygon (K, 3) to z >= z (keep_above) or z <= z."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        pin = p[2] >= z if keep_above else p[2] <= z
        qin = q[2] >= z if keep_above else q[2] <= z
        if pin:
            out.append(p)
        if pin != qin:
            t = (z - p[2]) / (q[2] - p[2])
            out.append(p + t * (q - p))
    return np.array(out).reshape(-1, 3)


def clip_to_slab(tri: np.ndarray, z0: float, z1: float) -> np.ndarray:
    """The part (K, 3) of a triangle between heights z0 and z1 (empty if none)."""
    poly = _clip(np.asarray(tri, float), z0, True)
    return _clip(poly, z1, False) if len(poly) else poly


class Grid:
    """Square cells of size `res` covering [x0, x0 + nx*res) x [y0, y0 + ny*res); index [i, j] = (x, y)."""

    def __init__(self, x0: float, y0: float, nx: int, ny: int, res: float):
        self.x0, self.y0, self.nx, self.ny, self.res = x0, y0, nx, ny, res

    @classmethod
    def around(cls, xy_min, xy_max, res: float, pad: float = 0.25) -> "Grid":
        lo = np.asarray(xy_min, float) - pad
        n = np.ceil((np.asarray(xy_max, float) + pad - lo) / res).astype(int)
        return cls(lo[0], lo[1], int(n[0]), int(n[1]), res)

    def cell(self, xy) -> np.ndarray:
        ij = np.floor((np.asarray(xy, float) - [self.x0, self.y0]) / self.res).astype(int)
        return np.clip(ij, 0, [self.nx - 1, self.ny - 1])

    def center(self, ij) -> np.ndarray:
        return np.array([self.x0, self.y0]) + (np.asarray(ij, float) + 0.5) * self.res

    def empty(self) -> np.ndarray:
        return np.zeros((self.nx, self.ny), bool)


def _fill_polygon_xy(mask: np.ndarray, g: Grid, poly_xy: np.ndarray, outline: bool = True):
    """Mark cells whose center is inside a convex polygon, and (outline=True) every cell its edges touch."""
    k = len(poly_xy)
    if k == 0:
        return
    # outline: also catches vertical faces (walls), whose footprint has no area. Conservative for obstacles.
    for a, b in (zip(poly_xy, np.roll(poly_xy, -1, axis=0)) if outline else ()):
        n = max(int(np.ceil(np.linalg.norm(b - a) / (g.res / 3))), 1)
        ij = g.cell(a + np.linspace(0, 1, n + 1)[:, None] * (b - a))
        mask[ij[:, 0], ij[:, 1]] = True
    if k < 3:
        return
    lo, hi = g.cell(poly_xy.min(0)), g.cell(poly_xy.max(0))
    ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
    c = g.center(np.stack([ii, jj], -1))
    e = np.roll(poly_xy, -1, axis=0) - poly_xy  # (k, 2)
    cross = e[:, 0] * (c[..., None, 1] - poly_xy[:, 1]) - e[:, 1] * (c[..., None, 0] - poly_xy[:, 0])  # (.., k)
    inside = (cross >= -1e-12).all(-1) | (cross <= 1e-12).all(-1)
    mask[ii[inside], jj[inside]] = True


def slab_occupancy(tris: np.ndarray, g: Grid, z0: float, z1: float) -> np.ndarray:
    """(N, 3, 3) world triangles -> bool grid: cells where any geometry lies between heights z0 and z1."""
    tris = np.asarray(tris, float)
    zmin, zmax = tris[..., 2].min(1), tris[..., 2].max(1)
    occ = g.empty()
    for tri in tris[(zmax >= z0) & (zmin <= z1)]:
        poly = clip_to_slab(tri, z0, z1)
        if len(poly):
            _fill_polygon_xy(occ, g, poly[:, :2])
    return occ


def _normals(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    return n / np.maximum(2 * area[:, None], 1e-12), area


def estimate_floor_z(tris: np.ndarray, bin_m: float = 0.01, min_share: float = 0.25) -> float:
    """Height of the floor: the lowest height where horizontal surfaces add up to >= min_share of the largest
    horizontal layer's area (normals may point either way, so both are counted)."""
    tris = np.asarray(tris, float)
    n, area = _normals(tris)
    flat = np.abs(n[:, 2]) > 0.95
    z = tris[flat, :, 2].mean(1)
    if len(z) == 0:
        return float(tris[..., 2].min())
    bins = np.round(z / bin_m).astype(int)
    keys, inv = np.unique(bins, return_inverse=True)
    sums = np.bincount(inv, weights=area[flat])
    ok = keys[sums >= min_share * sums.max()]
    return float(ok.min() * bin_m)


def floor_mask(tris: np.ndarray, g: Grid, floor_z: float, tol: float = 0.02) -> np.ndarray:
    """Cells covered by horizontal surfaces at floor height (inside the room)."""
    tris = np.asarray(tris, float)
    n, _ = _normals(tris)
    sel = (np.abs(n[:, 2]) > 0.95) & (np.abs(tris[..., 2] - floor_z).max(1) <= tol)
    m = g.empty()
    for tri in tris[sel]:
        _fill_polygon_xy(m, g, tri[:, :2], outline=False)  # cell centers only: don't grow the room past its walls
    return m


# ---------------------------------------------------------------------------------------------------- poses
def dilate(mask: np.ndarray, cells: int) -> np.ndarray:
    """8-connected binary dilation by `cells` steps (numpy only)."""
    m = mask.copy()
    for _ in range(cells):
        p = np.pad(m, 1)
        m = np.zeros_like(m)
        for di in (0, 1, 2):
            for dj in (0, 1, 2):
                m |= p[di:di + mask.shape[0], dj:dj + mask.shape[1]]
    return m


def drivable(occ: np.ndarray, inside: np.ndarray, g: Grid, clearance_m: float) -> np.ndarray:
    """Inside the room and at least clearance_m from anything the car could hit (and from the room's edge)."""
    k = int(np.ceil(clearance_m / g.res))
    return inside & ~dilate(occ | ~inside, k)


def pick_poses(free: np.ndarray, g: Grid, n: int, seed: int = 0) -> np.ndarray:
    """(n, 3) rear-axle poses (x, y, heading) spread over the free cells (farthest-point sampling), each facing the
    middle of the free space. The camera is ahead of the axle, so the cell is the axle point."""
    ij = np.argwhere(free)
    if len(ij) == 0:
        return np.empty((0, 3))
    pts = g.center(ij)
    mid = pts.mean(0)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(pts)))]
    d = np.linalg.norm(pts - pts[chosen[0]], axis=1)
    while len(chosen) < min(n, len(pts)):
        k = int(np.argmax(d))
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(pts - pts[k], axis=1))
    p = pts[chosen]
    h = np.arctan2(mid[1] - p[:, 1], mid[0] - p[:, 0])
    return np.column_stack([p, h])
