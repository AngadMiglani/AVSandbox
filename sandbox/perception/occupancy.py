"""The car's own map, built from what its camera has seen (EXPERIMENTS #11). Not a floor plan: every cell starts
unknown, and only cells the camera has looked at become free or occupied.

Cells: log-odds occupancy on a square grid in the odometry (start) frame. Rays from the clearance probe (or, in real
scenes, a depth model) mark free space along each ray and an obstacle where it hits. Frontiers are free cells next to
unknown ones: the edge of what the car knows, where exploring goes next. Paths are planned on this map, with unknown
cells passable (optimistic) and known obstacles inflated by the car's half-width.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

L_FREE, L_OCC, L_MIN, L_MAX = -0.4, 0.9, -2.0, 3.0


class OccupancyGrid:
    def __init__(self, size_m: float = 24.0, res: float = 0.1):
        self.res = res
        self.n = int(round(size_m / res))
        self.origin = -size_m / 2  # the start frame's (0, 0) is the grid center
        self.logodds = np.zeros((self.n, self.n))
        self.seen = np.zeros((self.n, self.n), bool)

    # ------------------------------------------------------------------ geometry
    def cell(self, xy) -> np.ndarray:
        return np.clip(np.floor((np.asarray(xy, float) - self.origin) / self.res).astype(int), 0, self.n - 1)

    def center(self, ij) -> np.ndarray:
        return self.origin + (np.asarray(ij, float) + 0.5) * self.res

    @property
    def occupied(self) -> np.ndarray:
        return self.logodds > 0.6

    @property
    def free(self) -> np.ndarray:
        return self.seen & (self.logodds < -0.3)

    @property
    def unknown(self) -> np.ndarray:
        return ~self.seen

    # ------------------------------------------------------------------ updates
    def integrate_rays(self, origin, angles, ranges, hits, max_range: float):
        """origin (2,), angles/ranges/hits (R,): free along each ray, occupied at hits. Ranges are clipped."""
        origin = np.asarray(origin, float)
        add = np.zeros_like(self.logodds)
        for a, r, hit in zip(angles, np.minimum(ranges, max_range), hits):
            d = np.array([np.cos(a), np.sin(a)])
            ts = np.arange(0.0, max(r - self.res, 0.0), self.res / 2)
            ij = self.cell(origin + ts[:, None] * d)
            free = np.zeros_like(self.seen)
            free[ij[:, 0], ij[:, 1]] = True
            if hit:
                hij = self.cell(origin + r * d)
                free[hij[0], hij[1]] = False
                add[hij[0], hij[1]] = L_OCC
                self.seen[hij[0], hij[1]] = True
            add = np.where(free & (add <= 0), L_FREE, add)
            self.seen |= free
        self.logodds = np.clip(self.logodds + add, L_MIN, L_MAX)

    def integrate_wedge(self, origin, heading: float, hfov: float, rays, max_range: float, hit_fraction: float,
                        fill: int = 4, trust_m: float | None = None):
        """Probe rays (left to right across the field of view) -> fill the wedge between them (each in-between ray
        takes the shorter of its two neighbors: conservative about free space), hits only at the real rays.
        trust_m: readings are only trusted this far (the probe reports spurious hits near its maximum range);
        beyond it nothing is marked, so it stays unknown and can still be explored."""
        rays = np.asarray(rays, float)
        n = len(rays)
        ang = heading + np.linspace(hfov / 2, -hfov / 2, n)
        hits = rays < hit_fraction * max_range
        if trust_m is not None:
            hits &= rays <= trust_m
            rays = np.minimum(rays, trust_m)
            max_range = min(max_range, trust_m)
        sub_a, sub_r, sub_h = [], [], []
        for k in range(n):
            sub_a.append(ang[k]); sub_r.append(rays[k]); sub_h.append(hits[k])
            if k + 1 < n:
                for j in range(1, fill + 1):
                    sub_a.append(ang[k] + (ang[k + 1] - ang[k]) * j / (fill + 1))
                    sub_r.append(min(rays[k], rays[k + 1]) - self.res)
                    sub_h.append(False)
        self.integrate_rays(origin, sub_a, sub_r, sub_h, max_range)

    def mark_driven(self, centers, radius: float):
        """Cells under the car's own disc cover: it has been there, so they are known free (incl. behind the camera)."""
        for c in np.atleast_2d(centers):
            lo, hi = self.cell(c - radius), self.cell(c + radius)
            ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
            near = np.linalg.norm(self.center(np.stack([ii, jj], -1)) - c, axis=-1) <= radius
            self.seen[ii[near], jj[near]] = True
            self.logodds[ii[near], jj[near]] = np.minimum(self.logodds[ii[near], jj[near]], L_MIN)

    def clearance_fields(self) -> tuple[np.ndarray, np.ndarray]:
        """Distance (m) from each cell to the nearest known obstacle, and to the nearest unseen cell (for reversing,
        where the forward camera can't look)."""
        d_occ = ndimage.distance_transform_edt(~self.occupied) * self.res
        d_unseen = ndimage.distance_transform_edt(self.seen) * self.res
        return d_occ, d_unseen

    # ------------------------------------------------------------------ planning
    def blocked(self, inflate_m: float) -> np.ndarray:
        k = int(np.ceil(inflate_m / self.res))
        return ndimage.binary_dilation(self.occupied, iterations=k) if k > 0 else self.occupied

    def frontiers(self, inflate_m: float = 0.15, min_cells: int = 3) -> list[tuple[np.ndarray, int]]:
        """[(point (2,), size in cells)] for each cluster of known-free, reachable-looking cells bordering unknown."""
        free = self.free & ~self.blocked(inflate_m)
        unk_nb = ndimage.binary_dilation(self.unknown, structure=np.ones((3, 3)))
        front = free & unk_nb
        labels, n = ndimage.label(front, structure=np.ones((3, 3)))
        out = []
        for k in range(1, n + 1):
            ij = np.argwhere(labels == k)
            if len(ij) < min_cells:
                continue
            mid = ij[np.argmin(np.linalg.norm(ij - ij.mean(0), axis=1))]  # the cell nearest the cluster center
            out.append((self.center(mid), len(ij)))
        return out

    def distance_field(self, target_xy, inflate_m: float, unknown_cost: float = 1.5, also_passable=(),
                       keep_away_m: float = 0.4, keep_away_gain: float = 4.0) -> np.ndarray:
        """Shortest-path distance (m) to the target over cells that aren't known obstacles (8-connected Dijkstra).
        Moving through unknown cells costs `unknown_cost` per meter, so known-free routes are preferred."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        n = self.n
        passable = ~self.blocked(inflate_m)
        t = self.cell(target_xy)
        passable[t[0], t[1]] = True
        for p in also_passable:  # e.g. the car's own cell, which can sit inside the inflation near a wall
            c = self.cell(p)
            passable[c[0], c[1]] = True
        weight = np.where(self.seen, 1.0, unknown_cost) * self.res
        if keep_away_m > 0:  # extra cost near known obstacles: go through the middle of a gap, don't cut corners
            gap = ndimage.distance_transform_edt(~self.occupied) * self.res
            weight = weight * (1.0 + keep_away_gain * np.clip((keep_away_m - gap) / keep_away_m, 0.0, 1.0))
        idx = np.arange(n * n).reshape(n, n)
        rows, cols, vals = [], [], []
        for di, dj in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            a = (slice(0, n - di), slice(max(-dj, 0), n - max(dj, 0)))
            b = (slice(di, n), slice(max(dj, 0), n - max(-dj, 0)))
            ok = passable[a] & passable[b]
            w = 0.5 * (weight[a] + weight[b]) * np.hypot(di, dj)
            rows.append(idx[a][ok]); cols.append(idx[b][ok]); vals.append(w[ok])
        r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        graph = coo_matrix((v, (r, c)), shape=(n * n, n * n)).tocsr()
        d = dijkstra(graph, directed=False, indices=int(idx[t[0], t[1]]))
        return d.reshape(n, n)

    def waypoint(self, from_xy, target_xy, lookahead_m: float = 0.8, inflate_m: float = 0.12) -> np.ndarray:
        """A point ~lookahead_m along the shortest path on this map from `from_xy` toward `target_xy`."""
        d = self.distance_field(target_xy, inflate_m, also_passable=[from_xy])
        ij = self.cell(from_xy)
        if not np.isfinite(d[ij[0], ij[1]]):
            return np.asarray(target_xy, float)
        steps = int(np.ceil(lookahead_m / self.res))
        for _ in range(steps):
            i, j = ij
            win = d[max(i - 1, 0): i + 2, max(j - 1, 0): j + 2]
            di, dj = np.unravel_index(np.argmin(win), win.shape)
            nxt = np.array([max(i - 1, 0) + di, max(j - 1, 0) + dj])
            if (nxt == ij).all():
                break
            ij = nxt
        return self.center(ij)
