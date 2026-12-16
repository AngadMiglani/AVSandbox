"""Build and run the real-place driving test (EXPERIMENTS #24; what it is: sandbox/env/replay_room.py).

    python scripts/egowalk_replay.py build --root /usr/xtmp/$USER/egowalk              # GPU (person detector)
    python scripts/egowalk_replay.py run --condition now --out outputs/replay/now      # CPU; now / velocity / learned / oracle
    python scripts/egowalk_replay.py table outputs/replay/*/
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FRAMES, BEFORE = 115, 15  # 23 s of recording; the car starts 3 s in, where the camera was then
GOAL_S = 12.0
RES = 0.05


def build(args):
    from sandbox.data.egowalk import HELDOUT_DAYS, recordings, to_cosmos
    from sandbox.env.car import CarParams
    from sandbox.env.replay_room import load_replay
    from sandbox.env.room import reachable
    from sandbox.perception.surround import SCAN_RANGE, to_world
    from sandbox.worldmodel.real_scans import GEOMETRY, SHRINK
    from scripts.egowalk_eval import track
    from scripts.egowalk_people import People

    det = People(0.5)
    args.tasks.mkdir(parents=True, exist_ok=True)
    made = 0
    for rec in recordings(args.root, depth=True):
        if rec.name[:10] not in HELDOUT_DAYS:
            continue
        people = json.loads((args.root / "people" / f"{rec.name}.json").read_text())
        near = {int(k) for k, v in people.items() if any(b[3] - b[1] > 120 for b in v)}
        scans = np.load(args.root / "scans" / f"{rec.name}.npz")
        n_rec = 0
        for s in range(0, len(rec.poses) - FRAMES, 60):
            if n_rec >= args.per_rec:
                break
            if not rec.good_poses(s, s + FRAMES) or len(near & set(range(s + BEFORE, s + BEFORE + 45))) < 3:
                continue
            cam = scans["states"][s:s + FRAMES].copy()
            cam[:, :2] *= SHRINK
            goal_k = BEFORE + int(GOAL_S * 5)
            if np.linalg.norm(cam[goal_k, :2] - cam[BEFORE, :2]) < 3.0:
                continue  # the person with the camera stood around: no drive to make
            boxes, dep = [], []
            rgb = [to_cosmos(f) for _, f in rec.frames(s, s + FRAMES)]
            for i in range(0, FRAMES, 15):
                boxes += det(rgb[i:i + 15])
            dep = [f for _, f in rec.frames(s, s + FRAMES, "depth")]
            tracks = [(np.flatnonzero(np.isfinite(p[:, 0])), p) for _, p in track(boxes, dep, rec.poses[s:s + FRAMES])]
            tracks = [(k, p[k, :2] * SHRINK) for k, p in tracks if len(k) >= 5]
            # the fixed things: cells hit often compared with how often they were seen empty, people left out
            R = scans["ranges"][s:s + FRAMES] * SHRINK
            lo = cam[:, :2].min(0) - SCAN_RANGE - 0.5
            size = np.ceil((cam[:, :2].max(0) + SCAN_RANGE + 0.5 - lo) / RES).astype(int)
            hit, free = np.zeros(size), np.zeros(size)
            origin, dirs = GEOMETRY
            for k in range(FRAMES):
                r = R[k]
                for f in np.arange(0, SCAN_RANGE, RES):
                    ok = f < r - 1.5 * RES
                    c = ((to_world(origin[ok] + f * dirs[ok], cam[k]) - lo) / RES).astype(int)
                    c = np.unique(c, axis=0)
                    free[c[:, 0], c[:, 1]] += 1
                ok = (r > 0) & (r < 0.97 * SCAN_RANGE)
                p = to_world(origin[ok] + r[ok, None] * dirs[ok], cam[k])
                for kk, q in tracks:
                    if len(p) and kk[0] - 2 <= k <= kk[-1] + 2:
                        c = np.array([np.interp(k, kk, q[:, 0]), np.interp(k, kk, q[:, 1])])
                        p = p[np.linalg.norm(p - c, axis=1) > 0.35]
                if len(p):
                    c = np.unique(((p - lo) / RES).astype(int), axis=0)
                    hit[c[:, 0], c[:, 1]] += 1
            blocked = ((hit >= 3) & (hit > 0.4 * (hit + free))) | ((free < 1) & (hit < 3))
            g = np.stack(np.meshgrid(*(np.arange(n) for n in size), indexing="ij"), -1) * RES + RES / 2 + lo
            for c in cam[:, :2]:  # the person with the camera walked here
                blocked[np.linalg.norm(g - c, axis=-1) < 0.15] = False
            rng_ = np.cumsum([0] + [len(k) for k, _ in tracks])
            f = args.tasks / f"replay_{rec.name}_{s:06d}.npz"
            start = np.array([*(cam[BEFORE, :2] - lo), cam[BEFORE, 2], 0.0, 0.0])
            goal = cam[goal_k, :2] - lo
            np.savez_compressed(f, blocked=blocked, res=RES, start=start, goal=goal, cam=cam[:, :3] - [*lo, 0],
                                track_t=np.concatenate([k for k, _ in tracks] or [[]]) / 5 - BEFORE / 5,
                                track_xy=np.concatenate([q - lo for _, q in tracks] or [np.zeros((0, 2))]),
                                track_range=np.stack([rng_[:-1], rng_[1:]], 1), rec=rec.name, first=s)
            room = load_replay(f)
            car = CarParams()
            away = all(np.linalg.norm(m.center(0.0) - start[:2]) > 0.6 for m in room.movers)
            close = min((np.linalg.norm(m.center(t) - cam[BEFORE + int(t * 5), :2] + lo)
                         for m in room.movers for t in np.arange(0, GOAL_S, 0.2)), default=9)
            base = room.at(-99.0)  # without people
            if not away or close > 0.9 or base.collides(start, car) or \
                    not reachable(base, start[:2], goal, car.width / 2 + 0.06):
                f.unlink()
                continue
            n_rec, made = n_rec + 1, made + 1
        print(rec.name, n_rec, "tasks; total", made, flush=True)


def run(args):
    from sandbox.dynamics.bicycle import BicycleDynamics
    from sandbox.dynamics.surround import SurroundDynamics
    from sandbox.env.car import CarParams
    from sandbox.env.rc_env import RCCarEnv
    from sandbox.env.replay_room import load_replay
    from sandbox.perception.odometry import WheelGyroSensors
    from sandbox.perception.surround import Scan, SurroundSensor, hit_points
    from sandbox.planner.explore import ExploreConfig, ObjectSeekingAgent
    from sandbox.planner.mpc import MPCConfig
    from sandbox.planner.runner import Agent, run_episode
    from sandbox.planner.safety import SafetyConfig
    from sandbox.planner.sampler import SamplerConfig
    from sandbox.planner.scorer import ScoreWeights
    from scripts.camera_only import CAMERA_WEIGHTS, COSMOS_CAMERA

    i, n = map(int, args.shard.split("/"))
    files = sorted(args.tasks.glob("replay_*.npz"))[: args.limit][i::n]
    if args.only:
        files = [f for f in files if any(o in f.stem for o in args.only)]
    args.out.mkdir(parents=True, exist_ok=True)
    car, rows = CarParams(), []
    for f in files:
        room = load_replay(f)
        env = RCCarEnv(room, car_params=car, camera_params=COSMOS_CAMERA, max_steps=int(args.seconds / car.dt), use_camera=False)
        env.reset(seed=0)
        forecaster, oracle = None, None
        if args.condition == "learned":
            from sandbox.worldmodel.occupancy import OccupancyForecaster

            forecaster = OccupancyForecaster(args.occ_model)
        if args.condition == "oracle":
            def oracle(pts, dt):
                est, true = agent.scans[-1], env.car.state.to_array()
                tp, a, out = hit_points(Scan(est.t, true, est.ranges)), est.state[2] - true[2], pts.copy()
                rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                for m in env.room.movers:
                    on = np.linalg.norm(tp - m.center(env.t), axis=-1) < m.radius + 0.1
                    out[on] += rot @ (m.center(env.t + dt) - m.center(env.t))
                return out
        rng = np.random.default_rng(0)
        mpc = MPCConfig(method="random", delay_steps=car.delay_steps, sampler=SamplerConfig(n_candidates=96, horizon=40))
        inner = Agent(env, SurroundDynamics(args.condition, forecaster, car, oracle=oracle), mpc,
                      ScoreWeights(**CAMERA_WEIGHTS), SafetyConfig(clearance_source="scan", lookahead_steps=4), rng=rng,
                      replan_every=4, safety_model=BicycleDynamics(car))
        agent = ObjectSeekingAgent(inner, None, None, "", car, COSMOS_CAMERA, sensors=WheelGyroSensors(car, seed=0),
                                   config=ExploreConfig(),
                                   surround=SurroundSensor(env, COSMOS_CAMERA, None, 0.03, np.random.default_rng(5),
                                                           scale_error=args.range_error))
        s = env.car.state.to_array()
        d = np.asarray(room.goal.target) - s[:2]
        c, sn = np.cos(s[2]), np.sin(s[2])
        point = np.array([c * d[0] + sn * d[1], -sn * d[0] + c * d[1]])  # "15 m ahead, 1 m left": from the start pose
        reset = agent.reset

        def reset_with_goal(reset=reset, agent=agent, point=point):
            reset()
            agent.fixed_goal = point

        agent.reset = reset_with_goal
        hits, states, rec = [], [], None
        if args.video:
            from sandbox.data.egowalk import Recording
            from sandbox.viz.surround_video import SurroundRecorder

            t = np.load(f)
            first = int(t["first"])
            shots = [im for _, im in Recording(args.root, str(t["rec"])).frames(first, first + FRAMES)]
            names = dict(now="assumes nothing moves", velocity="plain physics", learned="learned forecast",
                         oracle="perfect foresight")
            rec = SurroundRecorder(env, car, agent, f"Driving through a real place: {names[args.condition]}",
                                   photo=lambda t, shots=shots: shots[min(BEFORE + int(t * 5), len(shots) - 1)])
            rec.note = "Map and people (blue) rebuilt from the recording. The car sees only distances around it."

        def on_step(env, action, plan, sinfo, info):
            states.append(env.car.state.to_array()[:4])
            if rec is not None:
                rec.on_step(env, action, plan, sinfo, info)
            if info["collided"] and not hits:
                hits.append((info["collision_objects"], env.last_hit_speed))

        t0 = time.perf_counter()
        r = run_episode(env, agent, seed=0, on_step=on_step)
        rows.append(dict(room=f.stem, condition=args.condition, success=r.success, collided=r.collided,
                         timeout=not (r.reached or r.collided), sim_seconds=r.time_s, final_goal_dist=r.final_goal_dist,
                         hit=hits[0][0] if hits else [], hit_speed=hits[0][1] if hits else None,
                         wall_seconds=time.perf_counter() - t0))
        if rec is not None:
            rec.save(args.out / f"{f.stem}_{args.condition}.mp4", "reached the goal" if r.success else "hit a person" if
                     hits and any(h.startswith("mover") for h in hits[0][0]) else "hit something" if hits else "out of time",
                     r.success)
        np.savez_compressed(args.out / f"{f.stem}.npz", states=np.array(states))
        (args.out / (f"results_{i}.json" if n > 1 else "results.json")).write_text(json.dumps(rows, indent=1, default=float))
        print(f.stem, "reached" if r.success else f"COLLIDED {hits[0]}" if r.collided else "timeout", f"{r.time_s:.1f} s", flush=True)


def table(args):
    from scipy.stats import binomtest

    res = {}
    for d in args.runs:
        rows = [r for f in sorted(Path(d).glob("results*.json")) for r in json.loads(f.read_text())]
        res[Path(d).name] = {r["room"]: r for r in rows}
    common = sorted(set.intersection(*(set(r) for r in res.values())))
    print(f"{len(common)} real-place drives\n\n| condition | reached (95% CI) | hit a person | of them standing still | hit a fixed thing | timeout |\n|---|---|---|---|---|---|")
    first = next(iter(res))
    for name, rs in res.items():
        rs = [rs[c] for c in common]
        k = sum(r["success"] for r in rs)
        ci = binomtest(k, len(rs)).proportion_ci(method="wilson")
        person = [r for r in rs if any(h.startswith("mover") for h in r["hit"])]
        print(f"| {name} | {k / len(rs):.0%} ({ci.low:.0%}-{ci.high:.0%}) | {len(person)} | "
              f"{sum(abs(r['hit_speed']) < 0.05 for r in person)} | {sum(r['collided'] for r in rs) - len(person)} | "
              f"{sum(r['timeout'] for r in rs)} |")
    print()
    for name in list(res)[1:]:
        a = sum(res[name][c]["success"] and not res[first][c]["success"] for c in common)
        b = sum(res[first][c]["success"] and not res[name][c]["success"] for c in common)
        p = binomtest(a, a + b).pvalue if a + b else 1.0
        print(f"{name} vs {first}: {a} tasks only {name} solves, {b} only {first}; exact McNemar p = {p:.3g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["build", "run", "table"])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--root", type=Path)
    ap.add_argument("--tasks", type=Path, default=Path("outputs/replay/tasks"))
    ap.add_argument("--per-rec", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--condition", choices=["now", "velocity", "learned", "oracle"], default="now")
    ap.add_argument("--occ-model", default="models/occ_forecast.pt")
    ap.add_argument("--range-error", type=float, default=0.0,
                    help="distances also wrong by this fraction, smoothly (lidar/depth camera ~0.02-0.05, photos ~0.25)")
    ap.add_argument("--only", nargs="*", default=[], help="only tasks whose name contains one of these")
    ap.add_argument("--video", action="store_true", help="also save an mp4 per drive (needs --root)")
    ap.add_argument("--seconds", type=float, default=19.0, help="the recording lasts 20 s after the start")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, default=Path("outputs/replay/now"))
    args = ap.parse_args()
    {"build": build, "run": run, "table": table}[args.what](args)


if __name__ == "__main__":
    main()
