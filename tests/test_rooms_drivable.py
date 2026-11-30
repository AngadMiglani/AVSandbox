"""Every room layout must be drivable start -> goal by this car (turning radius, door widths).

Uses a grid A* path through free space plus a pure-pursuit tracker. This is only a feasibility
check for the layouts, not a planner.
"""

import heapq

import numpy as np
import pytest

from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import free_space_grid, list_rooms

RES = 0.05


def astar(free, penalty, a, b):
    openq, came, g = [(0.0, 0.0, a)], {a: None}, {a: 0.0}
    while openq:
        _, gc, cur = heapq.heappop(openq)
        if cur == b:
            break
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                n = (cur[0] + di, cur[1] + dj)
                if (di or dj) and 0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1] and free[n]:
                    ng = gc + np.hypot(di, dj) + penalty[n]
                    if ng < g.get(n, np.inf):
                        g[n], came[n] = ng, cur
                        heapq.heappush(openq, (ng + np.hypot(n[0] - b[0], n[1] - b[1]), ng, n))
    if b not in came:
        return None
    path = [b]
    while came[path[-1]] is not None:
        path.append(came[path[-1]])
    return path[::-1]


@pytest.mark.parametrize("name", list_rooms())
def test_room_is_drivable(name):
    env = RCCarEnv(name, use_camera=False)
    env.reset(seed=0)
    room, car = env.room, env.car_params
    free, xs, ys = free_space_grid(room, car.width / 2 + 0.03, RES)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    sd = room.sdf(np.stack([gx, gy], -1))
    goal = env.goal_point()
    if isinstance(env.goal.target, str):  # approach point just in front of the object
        cand = np.argwhere(free & (np.abs(sd - (car.length / 2 + 0.15)) < 0.06))
        i, j = cand[np.argmin([np.hypot(xs[i] - goal[0], ys[j] - goal[1]) for i, j in cand])]
        goal = np.array([xs[i], ys[j]])
    cell = lambda p: (int(p[0] // RES), int(p[1] // RES))  # noqa: E731
    path = astar(free, 3.0 * np.clip(0.45 - sd, 0, None), cell(room.start[:2]), cell(goal))
    assert path is not None
    pts = np.array([[xs[i], ys[j]] for i, j in path])

    k = 0
    for _ in range(1500):
        s = env.car.state
        p = np.array([s.x, s.y])
        k = max(k, int(np.argmin(np.linalg.norm(pts - p, axis=1))))
        tp = pts[min(k + 8, len(pts) - 1)]
        ang = (np.arctan2(tp[1] - p[1], tp[0] - p[0]) - s.heading + np.pi) % (2 * np.pi) - np.pi
        delta = np.arctan2(2 * car.wheelbase * np.sin(ang), max(np.linalg.norm(tp - p), 0.1))
        rem = np.linalg.norm(pts[-1] - p)
        thr = 0.5 if rem > 0.4 else (0.25 if rem > 0.15 else 0.0)
        _, _, term, trunc, info = env.step([np.clip(delta / car.max_steer, -1, 1), thr])
        assert not info["collided"], f"collided with {info['collision_objects']}"
        if info["reached"]:
            return
        assert not (term or trunc)
    pytest.fail("did not reach goal")
