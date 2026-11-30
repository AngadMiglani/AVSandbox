"""Drive the car with the keyboard.

A small pygame window captures keys and shows the top-down map + camera; the same run is
streamed to the Rerun viewer (disable with --no-rerun).

Keys:
  arrows       steer / throttle (down = reverse)       space   brake
  [ / ]        lower / raise max throttle              R       reset
  N / P        next / previous room                    G       random room
  B            toggle bump vs. terminate-on-collision  Q, Esc  quit
  mouse click  on the map sets a new goal point

Usage:
  python scripts/run_manual.py --room corridor
"""

from __future__ import annotations

import argparse

import numpy as np

from sandbox.env.rc_env import RCCarEnv
from sandbox.env.room import list_rooms, load_room
from sandbox.goals.schema import Goal
from sandbox.viz.topdown import TopDownRenderer


class KeyboardController:
    """Turns digital key states into smooth analog commands (testable without pygame)."""

    def __init__(self, dt: float, steer_rate: float = 4.0, max_throttle: float = 0.6):
        self.dt, self.steer_rate, self.max_throttle = dt, steer_rate, max_throttle
        self.steer = 0.0

    def update(self, left: bool, right: bool, up: bool, down: bool, brake: bool) -> np.ndarray:
        target = (1.0 if left else 0.0) - (1.0 if right else 0.0)  # +steer = turn left
        step = self.steer_rate * self.dt
        self.steer = float(np.clip(target, self.steer - step, self.steer + step))
        throttle = 0.0 if brake else self.max_throttle * ((1.0 if up else 0.0) - (1.0 if down else 0.0))
        return np.array([self.steer, throttle])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--room", default="corridor", help=f"one of {list_rooms()} or 'random'")
    ap.add_argument("--no-rerun", action="store_true")
    ap.add_argument("--scale", type=int, default=3, help="camera upscale in the pygame window")
    ap.add_argument("--max-frames", type=int, default=0, help="quit after N frames (0 = run until closed)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import pygame

    rooms = list_rooms()
    room_idx = rooms.index(args.room) if args.room in rooms else 0
    env = RCCarEnv(args.room, terminate_on_collision=False)
    env.reset(seed=args.seed)
    ctrl = KeyboardController(env.car_params.dt)

    viz = None
    if not args.no_rerun:
        from sandbox.viz.rerun_viz import RerunViz

        viz = RerunViz("rc_sandbox_manual")

    pygame.init()
    font = pygame.font.SysFont("menlo,monospace", 14)
    clock = pygame.time.Clock()
    screen = None
    td: TopDownRenderer | None = None
    episode = 0

    def new_room(room):
        nonlocal td, screen, episode
        env.reset(seed=args.seed + episode, options={"room": room})
        episode += 1
        td = TopDownRenderer(env.room, px_per_m=min(90.0, 700.0 / max(env.room.size)))
        cam_w, cam_h = env.camera_params.width * args.scale, env.camera_params.height * args.scale
        w = td.size[0] + cam_w + 30
        h = max(td.size[1], cam_h + 230) + 20
        screen = pygame.display.set_mode((w, h))
        pygame.display.set_caption(f"RC sandbox — {env.room.name}")
        if viz:
            viz.log_room(env.room)
            viz.log_goal(env.goal_point())
            viz.log_event(f"room: {env.room.name}")

    new_room(env.room if args.room == "random" else rooms[room_idx])
    flash = 0
    frames = 0
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif k == pygame.K_r:
                    new_room(env.room)
                elif k == pygame.K_n:
                    room_idx = (room_idx + 1) % len(rooms)
                    new_room(rooms[room_idx])
                elif k == pygame.K_p:
                    room_idx = (room_idx - 1) % len(rooms)
                    new_room(rooms[room_idx])
                elif k == pygame.K_g:
                    new_room("random")
                elif k == pygame.K_b:
                    env.terminate_on_collision = not env.terminate_on_collision
                elif k == pygame.K_LEFTBRACKET:
                    ctrl.max_throttle = max(0.1, ctrl.max_throttle - 0.1)
                elif k == pygame.K_RIGHTBRACKET:
                    ctrl.max_throttle = min(1.0, ctrl.max_throttle + 0.1)
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.pos[0] < td.size[0]:
                px, py = ev.pos[0] - 10, ev.pos[1] - 10
                x = px / td.s - td.m
                y = (td.size[1] - py) / td.s - td.m
                env.set_goal(Goal((x, y)))
                if viz:
                    viz.log_goal(env.goal_point())

        keys = pygame.key.get_pressed()
        action = ctrl.update(keys[pygame.K_LEFT], keys[pygame.K_RIGHT], keys[pygame.K_UP], keys[pygame.K_DOWN],
                             keys[pygame.K_SPACE])
        obs, _, term, trunc, info = env.step(action)
        if info["collided"]:
            flash = 6
        if viz:
            viz.log_step(env, action, info)

        # ---- draw
        screen.fill((25, 25, 30))
        top = td.render(env.car.state, env.car_params, np.array(env.trail), env.goal_point())
        screen.blit(pygame.surfarray.make_surface(top.swapaxes(0, 1)), (10, 10))
        cam = np.kron(obs["image"], np.ones((args.scale, args.scale, 1), dtype=np.uint8))
        cx = td.size[0] + 20
        screen.blit(pygame.surfarray.make_surface(cam.swapaxes(0, 1)), (cx, 10))
        if flash > 0:
            pygame.draw.rect(screen, (230, 40, 40), (cx - 3, 7, cam.shape[1] + 6, cam.shape[0] + 6), 3)
            flash -= 1
        s = env.car.state
        gd = info["goal_dist"]
        lines = [
            f"room: {env.room.name}   t={env.t:6.2f}s",
            f"x={s.x:5.2f}  y={s.y:5.2f}  heading={np.degrees(s.heading):6.1f} deg",
            f"speed={s.speed:5.2f} m/s  steer={np.degrees(s.steer):5.1f} deg",
            f"cmd: steer={action[0]:+.2f} throttle={action[1]:+.2f} (max {ctrl.max_throttle:.1f})",
            f"goal dist: {gd:.2f} m" if gd is not None else "goal: none (click map)",
            f"collisions: {env.n_collisions}   mode: {'TERMINATE' if env.terminate_on_collision else 'bump'}",
            "GOAL REACHED" if info["reached"] else "",
            "",
            "arrows drive | space brake | R reset | N/P room | G random",
            "B collision mode | [ ] throttle | click = set goal | Q quit",
        ]
        for i, line in enumerate(lines):
            color = (120, 230, 120) if line == "GOAL REACHED" else (220, 220, 220)
            screen.blit(font.render(line, True, color), (cx, cam.shape[0] + 25 + 18 * i))
        pygame.display.flip()

        if term or trunc:
            if viz:
                viz.log_event("episode ended: " + ("goal reached" if info["reached"] else "collision/timeout"))
            pygame.time.wait(600)
            new_room(env.room)
        frames += 1
        if args.max_frames and frames >= args.max_frames:
            running = False
        clock.tick(int(round(1 / env.car_params.dt)))

    pygame.quit()


if __name__ == "__main__":
    main()
