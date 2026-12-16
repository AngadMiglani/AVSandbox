"""EXPERIMENTS #9: does imagining the future from the camera help when the car has no floor plan?

Same rooms, same planner (random shooting, same candidates / horizon / replan rate), only the information changes:

  map_oracle          floor plan for collisions and the route (today's planner: the upper bound)
  map_straight        floor plan for collisions, straight-line goal (isolates what the route knowledge is worth)
  camera_reactive     camera only, no imagination: candidate paths checked against what the probe sees *now*
  camera_imagine_sim  camera only + a *perfect* video model (renders each candidate's future): the ceiling of
                      imagination
  camera_cosmos       camera only + Cosmos imagining each candidate's future (cluster GPU; --cosmos-model)
  camera_distilled    camera only + Cosmos's distilled student (fast, no video; --student)
  surround_now        360 deg rig, everything assumed to stay where it is now (EXPERIMENTS #21; object goals only)
  surround_velocity   360 deg rig + plain physics: what moved in the last 0.4 s keeps going at that speed
  surround_learned    360 deg rig + the occupancy world model's forecast (--occ-model)
  surround_oracle     360 deg rig + where the seen surfaces will really be: the ceiling of any forecast

Camera-only conditions: goal = straight-line distance to the destination point (a GPS-like waypoint), collisions =
clearance probe on frames, safety filter = probe on the current frame. No map reaches the decision.

    python scripts/camera_only.py                                  # laptop: the first four conditions, config rooms
    python scripts/camera_only.py --conditions camera_cosmos --cosmos-model nvidia/Cosmos3-Edge   # cluster
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.dynamics.cosmos import COSMOS_CAMERA, CosmosDynamics, DiffusersBackend, SimRenderBackend
from sandbox.dynamics.reactive import ReactiveProbeDynamics
from sandbox.env.car import CarParams
from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import Circle, Room, list_rooms, load_room
from sandbox.goals.schema import Goal
from sandbox.planner.mpc import MPCConfig
from sandbox.planner.runner import Agent, run_episode
from sandbox.planner.safety import SafetyConfig
from sandbox.planner.sampler import SamplerConfig
from sandbox.planner.scorer import ScoreWeights

CONDITIONS = ["map_oracle", "map_straight", "camera_reactive", "camera_imagine_sim", "camera_cosmos", "camera_distilled",
              "surround_now", "surround_velocity", "surround_learned", "surround_oracle"]
CAMERA_WEIGHTS = dict(collision_source="probe", goal_source="euclidean")


class DriveRecorder:
    """One 1280x720 frame per sim step: top-down map (display only), the real camera, the latest dream view."""

    def __init__(self, env: RCCarEnv, car: CarParams, title: str):
        from sandbox.viz.topdown import TopDownRenderer

        self.env, self.car, self.title = env, car, title
        self.top = TopDownRenderer(env.room, px_per_m=80)
        self.frames, self.paths, self.dream = [], [], None
        self.agent = None  # set to an ObjectSeekingAgent to also draw the car's own map

    def on_step(self, env, action, plan, sinfo, info):
        from PIL import Image, ImageDraw

        from sandbox.viz.dream import dream_mosaic

        if plan is not None:
            S = plan.rollout.states
            best = int(np.argmin(plan.score.total))
            self.paths = [(S[n, :, :2], (220, 60, 50) if plan.score.collides[n] else (60, 170, 90))
                          for n in range(len(S)) if n != best] + [(S[best, :, :2], (20, 90, 230))]
            if plan.rollout.frames is not None:
                self.dream = dream_mosaic(plan.obs.image, plan.rollout, plan.score, chosen=best, max_rows=4)
        top = Image.fromarray(self.top.render(env.car.state, self.car, trail=np.array(env.trail),
                                              goal=env.goal_point(), paths=self.paths))
        canvas = Image.new("RGB", (1280, 720), (255, 255, 255))
        own = getattr(self.agent, "grid", None) is not None
        top.thumbnail((640, 340) if own else (640, 690))
        canvas.paste(top, (0, 30))
        if own:
            from sandbox.viz.ownmap import render_own_map

            canvas.paste(Image.fromarray(render_own_map(self.agent)), (0, 376))
        cam = Image.fromarray(env.observation().image).resize((624, 360))
        canvas.paste(cam, (648, 30))
        if self.dream is not None:
            dream = Image.fromarray(self.dream)
            dream.thumbnail((624, 320))
            canvas.paste(dream, (648, 396))
        d = ImageDraw.Draw(canvas)
        d.text((8, 8), f"{self.title}    t = {env.t:4.1f} s", fill=(20, 20, 20))
        d.text((648, 18), "camera (what the car sees)", fill=(80, 80, 80))
        if self.dream is not None:
            d.text((648, 392 - 10), "imagined futures of the candidate plans (chosen in green)", fill=(80, 80, 80))
        d.text((8, 18 if own else 704), "true map, for you only: candidate plans green = OK, red = predicted crash, "
               "blue = chosen", fill=(80, 80, 80))
        self.frames.append(np.asarray(canvas))

    def save(self, path: Path, outcome: str) -> Path:
        import imageio.v3 as iio
        from PIL import Image, ImageDraw

        last = Image.fromarray(self.frames[-1])
        ImageDraw.Draw(last).text((900, 8), outcome.upper(), fill=(0, 140, 0) if "reached" in outcome else (200, 0, 0))
        frames = self.frames + [np.asarray(last)] * 40  # hold the last frame 2 s
        iio.imwrite(path, np.stack(frames), fps=int(round(1 / self.car.dt)), codec="libx264", plugin="pyav")
        return path


TARGET = "red_backpack"


def object_goal_room(name: str) -> Room:
    """EXPERIMENTS #11 tasks: the goal is the red backpack, never coordinates. Rooms without one get it placed at their
    old goal point (corridor, dead_end), so the task layouts stay comparable with #9."""
    room = load_room(name)
    if not any(o.name == TARGET for o in room.objects):
        room = Room(room.name, room.size, room.walls,
                    room.objects + [Circle(TARGET, tuple(room.goal_point()), 0.16, "red", 0.35)],
                    room.start, room.goal, room.wall_height)
    room.goal = Goal(TARGET, relation="near", tolerance_m=0.3)
    return room


def realistic_room(room_dir: str, grid: str = "grid"):
    """EXPERIMENTS #13 driving test in a held-out Infinigen room: the referee is the room's floor plan (FloorplanRoom),
    the goal is a real object of the room (<dir>/goal.json, scripts/render/set_goal.py) and the camera is the
    prerendered driving grid (PrerenderedCamera, <dir>/grid). Returns (room, goal info, camera)."""
    from sandbox.render.floorplan_room import add_goal_object, load_floorplan_room
    from sandbox.render.prerendered import PrerenderedCamera

    d = Path(room_dir)
    g = json.loads((d / "goal.json").read_text())
    room = add_goal_object(load_floorplan_room(d / "camera" / "floorplan.npz"), g["name"], g["slab_min_xy"],
                           g["slab_max_xy"])
    room.goal = Goal(g["name"], relation="near", tolerance_m=0.3)
    room.start = tuple(g["start"])
    return room, g, PrerenderedCamera(d / grid)


TASK_SEED = 100_000  # benchmark tasks (EXPERIMENTS #16): disjoint from every clip / teacher seed range


def object_task_room(seed: int, car: CarParams | None = None) -> Room:
    """Seeded benchmark task: a freshly generated random room, the red backpack at a random reachable spot >= 2 m from
    the start, and no other red object (so the detector has one answer)."""
    from sandbox.env.room import random_room, sample_start_goal

    car = car or CarParams()
    rng = np.random.default_rng(seed)
    for _ in range(20):
        room = random_room(rng, car)
        ss = sample_start_goal(room, rng, car, min_dist=2.0)
        if ss is not None:
            break
    for o in room.objects:
        if o.color == "red":
            o.color = "orange"
    task = Room(f"task_{seed}", room.size, room.walls,
                room.objects + [Circle(TARGET, tuple(ss[1]), 0.16, "red", 0.35)], tuple(ss[0]), None, room.wall_height)
    task.goal = Goal(TARGET, relation="near", tolerance_m=0.3)
    return task


def make_detector(kind: str):
    from sandbox.perception.detector import ColorDetector, OwlDetector

    return ColorDetector("red") if kind == "color" else OwlDetector()


def build_agent(cond: str, env: RCCarEnv, car: CarParams, probe, args, rng, detector=None, query=None):
    if cond.startswith("surround"):
        return build_surround_agent(cond, env, car, args, rng, detector, query or args.query)
    agent = _build_agent(cond, env, car, probe, args, rng)
    if args.goal == "object" and cond.startswith("camera"):
        from sandbox.perception.odometry import WheelGyroSensors
        from sandbox.planner.explore import ObjectSeekingAgent

        from sandbox.planner.explore import ExploreConfig

        cfg = ExploreConfig(own_map_collisions=args.own_map != "off", blind_check=args.own_map
                            if args.own_map != "off" else "reverse", forget_moving_s=args.forget_moving)
        return ObjectSeekingAgent(agent, probe, detector, query or args.query, car, COSMOS_CAMERA,
                                  sensors=WheelGyroSensors(car, seed=args.seed), config=cfg)
    return agent


def build_surround_agent(cond, env, car, args, rng, detector, query):
    """EXPERIMENTS #21. Same planner, scorer, goal logic and odometry as the camera conditions; only the sensing (360 deg
    scans) and the forecast change."""
    from sandbox.dynamics.surround import SurroundDynamics
    from sandbox.perception.odometry import WheelGyroSensors
    from sandbox.perception.surround import SurroundSensor, hit_points, Scan
    from sandbox.planner.explore import ExploreConfig, ObjectSeekingAgent

    dense = None
    if args.scan == "probe":
        from sandbox.perception.dense_probe import DenseProbe

        dense = DenseProbe(args.dense_probe)
    sensor = SurroundSensor(env, COSMOS_CAMERA, dense, args.scan_noise, np.random.default_rng(args.seed + 5))
    forecaster, oracle = None, None
    if cond == "surround_learned":
        from sandbox.worldmodel.occupancy import OccupancyForecaster

        forecaster = OccupancyForecaster(args.occ_model)
    if cond == "surround_oracle":
        def oracle(pts, dt):
            """Points on a ball move with the ball. pts are in the car's odometry frame, the room is in the true one."""
            out = pts.copy()
            est = agent.scans[-1]
            true = env.car.state.to_array()
            tp = hit_points(Scan(est.t, true, est.ranges))
            a = est.state[2] - true[2]
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            for m in getattr(env.room, "movers", []):
                on = np.linalg.norm(tp - m.center(env.t), axis=-1) < m.radius + 0.1
                out[on] += R @ (m.center(env.t + dt) - m.center(env.t))
            return out
    model = SurroundDynamics(cond.split("_")[1], forecaster, car, oracle=oracle)
    mpc = MPCConfig(method="random", delay_steps=car.delay_steps,
                    sampler=SamplerConfig(n_candidates=args.candidates, horizon=args.horizon))
    inner = Agent(env, model, mpc, ScoreWeights(**CAMERA_WEIGHTS), SafetyConfig(clearance_source="scan", lookahead_steps=4),
                  rng=rng, replan_every=args.replan_every, safety_model=BicycleDynamics(car))
    agent = ObjectSeekingAgent(inner, None, detector, query, car, COSMOS_CAMERA,
                               sensors=WheelGyroSensors(car, seed=args.seed), config=ExploreConfig(), surround=sensor)
    return agent


def _build_agent(cond: str, env: RCCarEnv, car: CarParams, probe, args, rng):
    mpc = MPCConfig(method="random", delay_steps=car.delay_steps, prefilter_k=args.imagine_top_k,
                    sampler=SamplerConfig(n_candidates=args.candidates, horizon=args.horizon))
    common = dict(rng=rng, replan_every=args.replan_every, safety_model=BicycleDynamics(car))
    if cond == "map_oracle":
        return Agent(env, BicycleDynamics(car), mpc, ScoreWeights(), **common)
    if cond == "map_straight":
        return Agent(env, BicycleDynamics(car), mpc, ScoreWeights(goal_source="euclidean"), **common)
    camera = dict(weights=ScoreWeights(**CAMERA_WEIGHTS), safety=SafetyConfig(clearance_source="probe",
                                                                                  probe_confirm_rays_m=args.brake_confirm_rays),
                  safety_probe=probe)
    if cond == "camera_reactive":
        model = ReactiveProbeDynamics(probe, car)
    elif cond == "camera_imagine_sim":
        sim = SimRenderBackend(env.room, COSMOS_CAMERA)
        sim.true_state = lambda: env.car.state.to_array()  # an oracle; the car itself plans in its odometry frame
        if type(env.camera).__name__ == "PrerenderedCamera":
            sim.camera = env.camera  # realistic room: perfect imagination = the prerendered frames of the future poses
        model = CosmosDynamics(sim, probe=probe, seed=args.seed, clearance_mode=args.clearance, car=car,
                               now_horizon_s=args.now_horizon)
    elif cond == "camera_cosmos":
        model = CosmosDynamics(DiffusersBackend(args.cosmos_model, steps=args.cosmos_steps), probe=probe, seed=args.seed,
                               clearance_mode=args.clearance, car=car, now_horizon_s=args.now_horizon)
    elif cond == "camera_distilled":  # EXPERIMENTS #15: Cosmos's small student, no video drawn
        from sandbox.dynamics.distilled import DistilledDynamics

        model = DistilledDynamics(args.student, car=car, probe=probe, now_horizon_s=args.now_horizon)
    else:
        raise ValueError(cond)
    prefilter = ReactiveProbeDynamics(probe, car) if args.imagine_top_k else None  # bicycle path + rays seen now
    return Agent(env, model, mpc, **camera, **common, prefilter_model=prefilter)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS[:4], choices=CONDITIONS)
    ap.add_argument("--rooms", nargs="+", default=list_rooms(),
                    help="config rooms, or task_<seed> for a benchmark task (see --tasks)")
    ap.add_argument("--grid", default="grid", help="--room-dir: which prerendered grid folder (grid, grid20, ...)")
    ap.add_argument("--room-dir", nargs="+", default=None,
                    help="held-out realistic rooms (EXPERIMENTS #13): <dir> with camera/floorplan.npz, goal.json and "
                         "a prerendered grid/; replaces --rooms. --goal object needs --detector owl (query from goal.json)")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--candidates", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=40)
    ap.add_argument("--replan-every", type=int, default=10)
    ap.add_argument("--probe", default="models/probe.pt")
    ap.add_argument("--cosmos-model", default="nvidia/Cosmos3-Edge")
    ap.add_argument("--now-horizon", type=float, default=None,
                    help="imagination conditions: obstacles seen in the CURRENT frame only count for the plan's first N s; "
                         "imagination decides the rest (EXPERIMENTS #16). Default: the whole plan")
    ap.add_argument("--brake-confirm-rays", type=float, default=None,
                    help="safety brake fires only if the probe's rays also put an obstacle within this many m of the "
                         "car's front (BUGS #19; 0.2 for realistic rooms). Default: the front-clearance head alone")
    ap.add_argument("--forget-moving", type=float, default=None,
                    help="own map: obstacles that appear on floor recently seen empty are moving things, kept only this "
                         "many s after last seen (EXPERIMENTS #19). Default: remember everything as walls")
    ap.add_argument("--movers", type=int, default=0,
                    help="benchmark tasks: add N balls rolling back and forth across the route (EXPERIMENTS #17). "
                         "Default 0 = static rooms")
    ap.add_argument("--tasks", type=int, default=0,
                    help="seeded benchmark: N random rooms with the red backpack (overrides --rooms; implies --goal object)")
    ap.add_argument("--task-seed", type=int, default=TASK_SEED)
    ap.add_argument("--scan", choices=["exact", "probe"], default="exact",
                    help="surround conditions: true distances (+ --scan-noise), or the dense probe on rendered pictures")
    ap.add_argument("--scan-noise", type=float, default=0.03, help="std (m) of the exact scan's range noise")
    ap.add_argument("--dense-probe", default="models/dense_probe.pt")
    ap.add_argument("--occ-model", default="models/occ_forecast.pt")
    ap.add_argument("--student", default="models/student_v2_teacher.pt",
                    help="camera_distilled: the distilled student checkpoint (EXPERIMENTS #15)")
    ap.add_argument("--cosmos-steps", type=int, default=30,
                    help="denoising steps per imagined future (EXPERIMENTS #14: 4 is 1.8x faster, no less accurate)")
    ap.add_argument("--imagine-top-k", type=int, default=0,
                    help="imagine only the k best candidates (pre-ranked by the no-imagination model); 0 = all")
    ap.add_argument("--clearance", choices=["rays", "probe"], default="rays",
                    help="imagined frames -> clearance: same ray checker as camera_reactive (rays) or front probe")
    ap.add_argument("--goal", choices=["coords", "object"], default="coords",
                    help="coords: the destination's (x, y) and the true position are given (#9). object: find the red "
                         "backpack with a detector, own odometry + own map, explore when it's not in view (#11)")
    ap.add_argument("--detector", choices=["color", "owl"], default="color",
                    help="object goal: color = sim-only red-blob stand-in (fast); owl = OWLv2 open-vocabulary")
    ap.add_argument("--query", default="red object", help="detector text query (OWLv2)")
    ap.add_argument("--own-map", choices=["off", "reverse", "always"], default="always",
                    help="object goal: also check plans against the car's own map; the centerline must stay in "
                         "seen/driven space when reversing (reverse) or always (always). off = #11 v1 (BUGS #17)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rerun", action="store_true", help="watch each run live in Rerun (map, plans, dream view)")
    ap.add_argument("--video", action="store_true",
                    help="save <out>/<condition>_<room>.mp4: map (display only) + camera + dream view, real time")
    ap.add_argument("--out", default="outputs/camera_only")
    args = ap.parse_args()
    if args.tasks:
        args.goal = "object"
        args.rooms = [f"task_{args.task_seed + i}" for i in range(args.tasks)]

    import torch

    from sandbox.probe import ClearanceProbe

    probe = ClearanceProbe(args.probe, device="cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    car = CarParams()
    detector = make_detector(args.detector) if args.goal == "object" else None
    rows = []
    if args.room_dir and args.goal == "object" and args.detector != "owl":
        raise SystemExit("realistic rooms: the goal is a real object, use --detector owl")
    for cond in args.conditions:
        for room in args.room_dir or args.rooms:
            query = None
            if args.room_dir:
                spec, ginfo, cam = realistic_room(room, args.grid)
                query, room = ginfo["query"], Path(room).name
            elif room.startswith("task_"):
                spec = object_task_room(int(room.split("_")[1]), car)
                if args.movers:
                    from sandbox.env.movers import add_crossing_movers

                    seed = int(room.split("_")[1])
                    spec = add_crossing_movers(spec, np.random.default_rng(seed + 7), spec.start[:2],
                                               spec.object(TARGET).center, n=args.movers)
            else:
                spec = object_goal_room(room) if args.goal == "object" else room
            env = RCCarEnv(spec, car_params=car, camera_params=COSMOS_CAMERA, max_steps=int(args.seconds / car.dt),
                           use_camera=not (cond.startswith("surround") and not (args.video or args.rerun)))
            if args.room_dir:
                env.camera = cam
            env.reset(seed=args.seed)
            agent = build_agent(cond, env, car, probe, args, np.random.default_rng(args.seed), detector, query)
            viz, on_step, recorder = None, None, None
            if args.video:
                recorder = DriveRecorder(env, car, f"{cond} in {room}: the car sees only the camera "
                                                   "(the map is for display)")
                on_step = recorder.on_step
                recorder.agent = agent
            if args.rerun:
                from sandbox.viz.dream import dream_mosaic
                from sandbox.viz.rerun_viz import RerunViz

                viz = RerunViz(app_id=f"camera_only_{cond}_{room}")

                def on_step(env, action, plan, sinfo, info, viz=viz):
                    if plan is not None and plan.rollout.frames is not None:
                        viz.log_dream(dream_mosaic(plan.obs.image, plan.rollout, plan.score,
                                                   chosen=int(np.argmin(plan.score.total))))
            t0 = time.perf_counter()
            hits = []  # what the car hit first, and its speed then (~0 = a ball ran into the stopped car)
            closest = [np.inf, None]  # closest the car's disc cover came to a moving ball (m), and when (s)

            def on_step_hits(env, action, plan, sinfo, info, inner=on_step):
                if info["collided"] and not hits:
                    hits.append((info["collision_objects"], env.last_hit_speed))
                if getattr(env.room, "movers", None):
                    from sandbox.env.car import car_discs

                    c, r = car_discs(env.car.state.to_array(), car)
                    d = min(float((np.linalg.norm(c - m.center(env.t), axis=-1) - r - m.radius).min())
                            for m in env.room.movers)
                    if d < closest[0]:
                        closest[:] = [d, env.t]
                if inner is not None:
                    inner(env, action, plan, sinfo, info)

            r = run_episode(env, agent, seed=args.seed, viz=viz, on_step=on_step_hits)
            if recorder is not None:
                outcome = "reached the goal" if r.success else "COLLIDED" if r.collided else "did not reach the goal"
                path = recorder.save(out / f"{cond}_{room}.mp4", f"{outcome} in {r.time_s:.1f} s")
                print(f"  video: {path}", flush=True)
            row = dict(condition=cond, room=room, goal=args.goal, success=r.success, collided=r.collided,
                       timeout=not (r.reached or r.collided), sim_seconds=r.time_s, final_goal_dist=r.final_goal_dist,
                       emergency_stops=r.n_emergency_stops, wall_seconds=time.perf_counter() - t0,
                       hit=hits[0][0] if hits else [], hit_speed=hits[0][1] if hits else None,
                       closest_ball_m=None if closest[1] is None else closest[0], closest_ball_t=closest[1])
            rows.append(row)
            what = "reached" if r.success else "COLLIDED" if r.collided else "timeout"
            print(f"{cond:20s} {room:14s} {what:8s} {r.time_s:5.1f}s sim  goal dist {r.final_goal_dist:4.2f} m  "
                  f"{r.n_emergency_stops:3d} safety stops  {row['wall_seconds']:6.0f}s wall", flush=True)
            (out / "results.json").write_text(json.dumps(rows, indent=1, default=float))

    print("\ncondition             success  collision  timeout")
    for cond in args.conditions:
        rs = [r for r in rows if r["condition"] == cond]
        n = len(rs)
        print(f"{cond:20s} {sum(r['success'] for r in rs):3d}/{n}    {sum(r['collided'] for r in rs):3d}/{n}     "
              f"{sum(r['timeout'] for r in rs):3d}/{n}")
    print(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
