"""Autonomous MPC driving with live visualization.

Every step the planner imagines N candidate futures with the dynamics model, scores them, and
executes the first action of the best. Rerun shows every candidate (colored by cost), the chosen
plan, the executed trail, and the cost breakdown over time.

Examples:
  python scripts/run_mpc.py --room dead_end
  python scripts/run_mpc.py --room living_room --method random
  python scripts/run_mpc.py --room dead_end --model mlp           # plan with the learned model
  python scripts/run_mpc.py --room doorway --policy outputs/ppo/lidar/final.zip --click   # watch a PPO policy
  python scripts/run_mpc.py --room doorway --goal 7 4
  python scripts/run_mpc.py --room living_room --goal-object blue_backpack
  python scripts/run_mpc.py --room random --episodes 5          # new random room + task each episode
  python scripts/run_mpc.py --room corner --random-task --episodes 5
  python scripts/run_mpc.py --room hallway_rooms --click         # click the map window to set goals live
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.env.car import CarParams
from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import list_rooms, sample_start_goal
from sandbox.goals.schema import Goal
from sandbox.planner.costmap import snap_goal
from sandbox.planner.mpc import MPCConfig
from sandbox.planner.runner import Agent, _goal_label
from sandbox.planner.sampler import SamplerConfig


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--room", default="dead_end", help=f"one of {list_rooms()} or 'random'")
    ap.add_argument("--method", default="mppi", choices=["mppi", "random"])
    ap.add_argument("--model", default="bicycle", help="dynamics model: bicycle | mlp | path/to/model.npz")
    ap.add_argument("--policy", help="drive with a trained PPO policy (.zip) instead of the planner")
    ap.add_argument("--epsilon", type=float, default=0.0,
                    help="PPO epsilon-greedy: chance per step of a 0.5 s random-command burst")
    ap.add_argument("--n", type=int, default=64, help="candidates per step")
    ap.add_argument("--horizon", type=int, default=40, help="steps (20 Hz), 40 = 2 s")
    ap.add_argument("--goal", type=float, nargs=2, metavar=("X", "Y"))
    ap.add_argument("--goal-object", help="drive up to a named object")
    ap.add_argument("--random-task", action="store_true", help="random start + goal in the chosen room")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", action="store_true", help="action + state noise (evaluation setting)")
    ap.add_argument("--fast", action="store_true", help="don't pace to real time")
    ap.add_argument("--click", action="store_true", help="pygame map window; click to set a new goal")
    ap.add_argument("--no-rerun", action="store_true")
    ap.add_argument("--save", help="write a .rrd recording instead of opening the viewer")
    return ap.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    car = CarParams(action_noise=0.05, state_noise_pos=0.002, state_noise_heading=0.004) if args.noise else CarParams()
    env = RCCarEnv(args.room, car_params=car, max_steps=900)
    mpc = MPCConfig(method=args.method, sampler=SamplerConfig(n_candidates=args.n, horizon=args.horizon),
                    delay_steps=car.delay_steps)
    truth = BicycleDynamics(CarParams())  # true physics (noise-free) for the overlay
    if args.model == "bicycle":
        model = truth
    else:
        from sandbox.dynamics.learned_state import DEFAULT_PATH, LearnedStateDynamics

        model = LearnedStateDynamics(DEFAULT_PATH if args.model == "mlp" else args.model)
    if args.policy:
        from sandbox.rl.nav_env import PPOAgent

        agent = PPOAgent(args.policy, epsilon=args.epsilon, seed=args.seed)  # no imagination: plan is None
    else:
        agent = Agent(env, model, mpc, rng=rng)

    viz = None
    if not args.no_rerun:
        from sandbox.viz.rerun_viz import RerunViz

        viz = RerunViz("rc_sandbox_mpc", save_path=args.save)

    win = MapWindow() if args.click else None
    if win:
        env.max_steps = 10**9  # interactive: run until the window is closed
    for ep in range(args.episodes):
        options = {}
        if args.room == "random" and ep > 0:
            options["room"] = "random"
        env.reset(seed=args.seed + ep, options=options or None)
        if args.random_task or (args.room == "random" and ep > 0):
            task = sample_start_goal(env.room, rng, car)
            if task:
                env.reset(seed=args.seed + ep, options={"start": task[0], "goal": Goal(task[1])})
        if args.goal:
            set_point_goal(env, args.goal, viz, win)
        if args.goal_object:
            env.set_goal(Goal(args.goal_object, relation="near"))
        agent.set_room(env.room)
        if viz:
            viz.log_room(env.room)
            viz.log_goal(env.goal_point(), _goal_label(env.goal), env.goal.tolerance_m)
            viz.log_event(f"episode {ep}: room={env.room.name} goal={_goal_label(env.goal)} method={args.method}")
        if win:
            win.set_room(env.room)

        result = "timeout"
        plan_ms = []
        while True:
            t0 = time.perf_counter()
            action, plan, sinfo = agent.act(env, env.goal)
            plan_ms.append(plan.plan_time * 1000 if plan is not None else 0.0)
            _, _, term, trunc, info = env.step(action)
            if viz:
                # Plans are logged at the step they were made, alongside the state they started from.
                viz.log_step(env, action, info)
                ref = None
                if plan is not None and model is not truth:  # overlay where the true physics says the chosen plan goes
                    ref = truth.predict(plan.obs, plan.applied_sequence()[None]).states[0]
                if plan is not None:
                    viz.log_plan(plan, car, sinfo, reference_states=ref)
            if not args.fast:
                time.sleep(max(0.0, car.dt - (time.perf_counter() - t0)))
            if win:
                new_goal = win.update(env, plan)
                if new_goal is None and win.closed:
                    return
                if new_goal is not None:
                    set_point_goal(env, new_goal, viz, win)
                    agent.reset()
                    continue
            if info["reached"]:
                result = "reached goal"
                if win:  # stay parked and wait for the next click
                    continue
                break
            if term:
                result = f"collision with {info['collision_objects']}"
                break
            if trunc:
                break
        print(f"episode {ep}: {env.room.name:14s} {result:24s} t={env.t:5.1f}s  "
              f"plan {np.mean(plan_ms):.1f} ms/step (max {np.max(plan_ms):.1f})")
        if viz:
            viz.log_event(f"episode {ep} ended: {result}")


def set_point_goal(env, point, viz=None, win=None):
    """Set a point goal, moved to the nearest spot the car can reach and fit in (see snap_goal)."""
    st = env.car.state
    goal, moved = snap_goal(env.room, point, env.car_params, (st.x, st.y))
    env.set_goal(Goal(tuple(float(v) for v in goal)))
    msg = f"new goal {_goal_label(env.goal)}"
    if moved > 0:
        msg += (f" (you picked ({point[0]:.2f}, {point[1]:.2f}); moved {moved:.2f} m to where the car "
                f"can reach and fit)")
    print(msg)
    if win:
        win.click = np.asarray(point, dtype=float) if moved > 0 else None
    if viz:
        viz.log_goal(env.goal_point(), _goal_label(env.goal), env.goal.tolerance_m)
        viz.log_event(msg)


class MapWindow:
    """Optional pygame top-down window for click-to-set-goal."""

    def __init__(self):
        import pygame

        self.pg = pygame
        pygame.init()
        self.closed = False
        self.td = None
        self.screen = None
        self.click = None  # where the user clicked, if the goal had to be moved

    def set_room(self, room):
        from sandbox.viz.topdown import TopDownRenderer

        self.td = TopDownRenderer(room, px_per_m=min(90.0, 800.0 / max(room.size)))
        self.screen = self.pg.display.set_mode(self.td.size)
        self.pg.display.set_caption(f"MPC — {room.name} — click to set goal")

    def update(self, env, plan):
        pg = self.pg
        new_goal = None
        for ev in pg.event.get():
            if ev.type == pg.QUIT or (ev.type == pg.KEYDOWN and ev.key in (pg.K_q, pg.K_ESCAPE)):
                self.closed = True
            elif ev.type == pg.MOUSEBUTTONDOWN:
                x = ev.pos[0] / self.td.s - self.td.m
                y = (self.td.size[1] - ev.pos[1]) / self.td.s - self.td.m
                new_goal = (x, y)
        from sandbox.goals.geometry import body_centers

        paths = []
        if plan is not None and plan.rollout.states is not None:
            bc = body_centers(plan.rollout.states, env.car_params)
            order = np.argsort(-plan.score.total)  # worst first, best drawn last
            for rank, i in enumerate(order):
                c = (230, 80, 80) if plan.score.collides[i] else (
                    int(245 - 200 * rank / len(order)), int(150 + 30 * rank / len(order)), 60)
                paths.append((bc[i], c))
            paths.append((body_centers(plan.plan_states, env.car_params), (20, 90, 230)))
        if self.click is not None:  # gray line from the clicked point to the reachable goal
            paths.append((np.array([self.click, env.goal_point()]), (120, 120, 120)))
        img = self.td.render(env.car.state, env.car_params, np.array(env.trail), env.goal_point(), paths=paths)
        self.screen.blit(pg.surfarray.make_surface(img.swapaxes(0, 1)), (0, 0))
        if self.click is not None:
            cx, cy = self.td.to_px(self.click)
            pg.draw.line(self.screen, (120, 120, 120), (cx - 6, cy - 6), (cx + 6, cy + 6), 2)
            pg.draw.line(self.screen, (120, 120, 120), (cx - 6, cy + 6), (cx + 6, cy - 6), 2)
        pg.display.flip()
        return new_goal


if __name__ == "__main__":
    main()
