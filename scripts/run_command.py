"""Give the 360 deg car a typed command and watch it carry it out (EXPERIMENTS #23).

    python scripts/run_command.py "go to the red backpack, wait 2 seconds, then come back" --room task_100003 --movers 2
    python scripts/run_command.py "find the blue box" --room living_room --condition surround_now --scan exact

In the sandbox the objects are plain coloured shapes, so the detector goes by the colour word in the command; with
--detector owl the whole description goes to OWLv2, which is what real pictures need (GPU).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from sandbox.env.car import CarParams
    from sandbox.env.movers import add_crossing_movers
    from sandbox.env.rc_env import RCCarEnv
    from sandbox.env.room import load_room
    from sandbox.goals.command import CommandAgent, parse
    from sandbox.goals.schema import Goal
    from scripts.camera_only import COSMOS_CAMERA, TARGET, build_surround_agent, object_task_room
    from sandbox.perception.detector import ColorDetector, OwlDetector

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command")
    ap.add_argument("--room", default="living_room", help="a config room, or task_<seed>")
    ap.add_argument("--movers", type=int, default=0)
    ap.add_argument("--condition", default="surround_learned", choices=["surround_now", "surround_learned", "surround_oracle"])
    ap.add_argument("--scan", choices=["exact", "probe"], default="probe")
    ap.add_argument("--scan-noise", type=float, default=0.03)
    ap.add_argument("--dense-probe", default="models/dense_probe.pt")
    ap.add_argument("--occ-model", default="models/occ_forecast.pt")
    ap.add_argument("--detector", choices=["color", "owl"], default="color")
    ap.add_argument("--candidates", type=int, default=96)
    ap.add_argument("--horizon", type=int, default=40)
    ap.add_argument("--replan-every", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", type=Path, default=None)
    args = ap.parse_args()

    steps = parse(args.command)  # refuse before moving
    car = CarParams()
    if args.room.startswith("task_"):
        seed = int(args.room.split("_")[1])
        room = object_task_room(seed, car)
        if args.movers:
            room = add_crossing_movers(room, np.random.default_rng(seed + 7), room.start[:2], room.object(TARGET).center, n=args.movers)
    else:
        room = load_room(args.room)
    room.goal = Goal((-99.0, -99.0))  # the sandbox's own goal is off: only the command counts
    env = RCCarEnv(room, car_params=car, camera_params=COSMOS_CAMERA, max_steps=int(args.seconds / car.dt), use_camera=False)
    env.reset(seed=args.seed)
    seeker = build_surround_agent(args.condition, env, car, args, np.random.default_rng(args.seed),
                                  ColorDetector("red") if args.detector == "color" else OwlDetector(), "")
    agent = CommandAgent(seeker, steps)
    agent.reset()
    rec = None
    if args.video:
        from sandbox.viz.surround_video import SurroundRecorder

        rec = SurroundRecorder(env, car, seeker, f"“{args.command}”", status=lambda: agent.status)
    said, collided = None, False
    for _ in range(env.max_steps):
        action, plan, sinfo = agent.act(env)
        if agent.status != said:
            said = agent.status
            print(f"{env.t:5.1f} s  {said}", flush=True)
        if agent.done:
            break
        _, _, term, _, info = env.step(action)
        if rec:
            rec.on_step(env, action, plan, sinfo, info)
        if info["collided"]:
            collided = True
            print(f"{env.t:5.1f} s  COLLIDED with {info['collision_objects']}")
            break
    outcome = "done" if agent.done else "collided" if collided else "ran out of time"
    back = float(np.linalg.norm(env.car.state.to_array()[:2] - np.asarray(room.start[:2])))
    print(f"{outcome} in {env.t:.1f} s; {back:.2f} m from the start")
    if rec:
        print("video:", rec.save(args.video, f"{outcome} in {env.t:.1f} s", agent.done))
    return 0 if agent.done else 1


if __name__ == "__main__":
    raise SystemExit(main())
