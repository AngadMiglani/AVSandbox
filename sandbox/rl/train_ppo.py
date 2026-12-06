"""PPO stage: a policy trained with stable-baselines3 on the same tasks the planner is evaluated on.

Trains a policy, saves checkpoints, then for every checkpoint:
  - evaluates it on the fixed eval tasks (success / collision rate)  -> learning curve
  - records a top-down GIF of it driving a fixed showcase task         -> "watch it improve"

Examples:
  python -m sandbox.rl.train_ppo --name lidar                   # rays + goal vector only
  python -m sandbox.rl.train_ppo --name lidar_map --nav-hint    # + the map's which-way hint
  python -m sandbox.rl.train_ppo --name lidar_stuck --stuck     # + no-progress penalty and stuck timer
  python -m sandbox.rl.train_ppo --name lidar_exp_prox --reward exp_prox   # exponential + wall-clearance
  python -m sandbox.rl.train_ppo --plot outputs/ppo/lidar outputs/ppo/lidar_map   # combined curve
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sandbox.env.car import CarParams
from sandbox.env.rc_env import RCCarEnv
from sandbox.evaluation import EVAL_NOISE, evaluate, make_tasks, summarize
from sandbox.rl.nav_env import REWARDS, NavEnv, NavObsConfig, PPOAgent, RewardConfig, save_obs_config
from sandbox.viz.topdown import TopDownRenderer

SHOWCASE = dict(room="doorway")
DISPLAY = {"lidar": "lidar, original reward", "lidar_stuck": "+ lingering penalty",
           "lidar_exp_prox": "+ exp. stuck & wall clearance", "lidar_map": "+ map hint"}  # its config start/goal: through the doorway into the other room


def make_env(cfg: NavObsConfig, seed: int, reward: RewardConfig | None = None):
    def thunk():
        env = NavEnv(cfg, reward=reward)
        env.reset(seed=seed)
        return env

    return thunk


def train(name: str, cfg: NavObsConfig, steps: int, n_envs: int, ckpt_every: int, out: Path, seed: int = 0,
          reward: RewardConfig | None = None):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

    run = out / name
    (run / "ckpts").mkdir(parents=True, exist_ok=True)
    save_obs_config(cfg, run / "obs_config.json")
    (run / "reward_config.json").write_text(json.dumps(asdict(reward or RewardConfig())))
    venv = SubprocVecEnv([make_env(cfg, 10_000 * (seed + 1) + i, reward) for i in range(n_envs)])
    venv = VecNormalize(VecMonitor(venv), norm_obs=False, norm_reward=True, gamma=0.99)
    model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=512, n_epochs=10, learning_rate=3e-4, gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=seed, device="cpu", verbose=0,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])))
    ckpt = CheckpointCallback(save_freq=max(ckpt_every // n_envs, 1), save_path=str(run / "ckpts"), name_prefix="ppo")
    t0 = time.perf_counter()
    model.learn(total_timesteps=steps, callback=ckpt, progress_bar=False)
    model.save(run / "final.zip")
    venv.close()
    print(f"[{name}] trained {steps} steps in {time.perf_counter() - t0:.0f}s -> {run / 'final.zip'}")
    return run


def checkpoints(run: Path) -> list[tuple[int, Path]]:
    cks = []
    for p in (run / "ckpts").glob("ppo_*_steps.zip"):
        cks.append((int(re.search(r"ppo_(\d+)_steps", p.name).group(1)), p))
    return sorted(cks)


def record_gif(policy_path: Path, out_gif: Path, caption: str, max_steps: int = 600):
    car = CarParams(**EVAL_NOISE)
    env = RCCarEnv(SHOWCASE["room"], car_params=car, use_camera=False, max_steps=max_steps)
    env.reset(seed=0)
    agent = PPOAgent(policy_path)
    agent.reset()
    td = TopDownRenderer(env.room, px_per_m=45)
    frames = []
    result = "timeout"
    for k in range(max_steps):
        a, _, _ = agent.act(env, env.goal)
        _, _, term, trunc, info = env.step(a)
        if info["reached"]:
            result = "reached goal"
        elif info["collided"]:
            result = f"collision ({info['collision_objects'][0]})"
        if k % 3 == 0 or term or trunc:
            img = Image.fromarray(td.render(env.car.state, car, np.array(env.trail), env.goal_point()))
            d = ImageDraw.Draw(img)
            d.rectangle([0, 0, img.width, 16], fill=(255, 255, 255))
            d.text((4, 2), f"{caption}   t={env.t:4.1f}s   {result if (term or trunc) else ''}", fill=(20, 20, 20))
            frames.append(img)
        if term or trunc:
            break
    frames += [frames[-1]] * 10  # hold the last frame
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    return result


def evaluate_run(run: Path, eval_runs: int):
    tasks = make_tasks(eval_runs)
    curve = []
    for steps, path in checkpoints(run) + [(None, run / "final.zip")]:
        if steps is None:
            steps = (checkpoints(run)[-1][0] if checkpoints(run) else 0)
            label = "final"
        else:
            label = f"{steps // 1000}k"
        s = summarize(evaluate("-", f"ppo:{path}", tasks, True, 900, False))
        gif = run / "videos" / f"ppo_{label}.gif"
        showcase = record_gif(path, gif, f"PPO after {steps // 1000}k steps")
        curve.append(dict(steps=steps, label=label, success=s["success"], collision=s["collision"],
                          timeout=s["timeout"], time_to_goal=s["time_to_goal"], showcase=showcase, gif=str(gif)))
        print(f"[{run.name}] {label:>6s}: success {s['success']:4.0%}  collision {s['collision']:4.0%}  "
              f"showcase: {showcase}")
    (run / "learning_curve.json").write_text(json.dumps(curve, indent=1, default=float))
    return curve


def plot_curves(runs: list[Path], out_png: Path, mpc_success: float | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#00b894", "#f2a600", "#ee7fac"]  # categorical slots 1, 3, 4, 5 (orange = reference)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for i, run in enumerate(runs):
        curve = [c for c in json.loads((run / "learning_curve.json").read_text()) if c["label"] != "final"]
        x = [c["steps"] / 1e6 for c in curve]
        y = [100 * c["success"] for c in curve]
        name = DISPLAY.get(run.name, run.name)
        ax.plot(x, y, color=colors[i % len(colors)], linewidth=2, marker="o", markersize=4, label=f"PPO: {name}")
        ax.text(x[-1] + 0.04, y[-1], f"{y[-1]:.0f}%", color="#1f1f1f", fontsize=8, ha="left", va="center")
    if mpc_success is not None:
        ax.axhline(100 * mpc_success, color="#f47230", linewidth=2, linestyle=(0, (5, 3)), label="MPPI + true physics")
        ax.text(0.01, 100 * mpc_success - 2, "MPC (true physics)", color="#1f1f1f", fontsize=8, va="top",
                transform=ax.get_yaxis_transform())
    ax.set_ylim(0, 105)
    ax.set_xlim(0, 2.3)
    ax.set_xlabel("PPO training steps (millions)", fontsize=9, color="#6b6b6b")
    ax.set_title("Closed-loop success rate (%) on the eval tasks", fontsize=10, color="#1f1f1f", loc="left")
    ax.grid(True, axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#6b6b6b", labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor="white")
    plt.close(fig)
    print(f"wrote {out_png}")


def montage_gif(runs: list[Path], out_gif: Path, cols: int = 2):
    """Grid GIF of each run's final showcase GIF (same doorway task), padded to the longest."""
    from PIL import ImageSequence

    clips = []
    for run in runs:
        im = Image.open(run / "videos" / "ppo_final.gif")
        frames = [f.convert("RGB") for f in ImageSequence.Iterator(im)]
        for f in frames:
            d = ImageDraw.Draw(f)
            d.rectangle([0, f.height - 16, f.width, f.height], fill=(255, 255, 255))
            d.text((4, f.height - 14), f"PPO: {DISPLAY.get(run.name, run.name)}", fill=(20, 20, 20))
        clips.append(frames)
    n = max(len(c) for c in clips)
    w, h = clips[0][0].size
    rows = (len(clips) + cols - 1) // cols
    out = []
    for k in range(n):
        canvas = Image.new("RGB", (w * cols, h * rows), (255, 255, 255))
        for i, c in enumerate(clips):
            canvas.paste(c[min(k, len(c) - 1)], ((i % cols) * w, (i // cols) * h))
        out.append(canvas)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(out_gif, save_all=True, append_images=out[1:], duration=100, loop=0, optimize=True)
    print(f"wrote {out_gif} ({len(out)} frames)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="lidar")
    ap.add_argument("--nav-hint", action="store_true", help="add the geodesic which-way hint to the observation")
    ap.add_argument("--stuck", action="store_true", help="shorthand for --reward stuck")
    ap.add_argument("--reward", choices=list(REWARDS), default="default",
                    help="default | stuck (constant no-progress penalty) | exp_prox (exponential no-progress "
                         "penalty + outline-to-wall clearance penalty); non-default adds the stuck timer input")
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=250_000)
    ap.add_argument("--eval-runs", type=int, default=50)
    ap.add_argument("--out", default="outputs/ppo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="skip training; evaluate existing checkpoints")
    ap.add_argument("--plot", nargs="+", metavar="RUN_DIR", help="only draw the combined learning curve")
    ap.add_argument("--figure", default="docs/figures/ppo_learning.png")
    ap.add_argument("--mpc-success", type=float, default=1.0)
    args = ap.parse_args()

    if args.plot:
        runs = [Path(p) for p in args.plot]
        plot_curves(runs, Path(args.figure), args.mpc_success)
        if all((r / "videos" / "ppo_final.gif").exists() for r in runs):
            montage_gif(runs, Path(args.figure).with_name("ppo_doorway.gif"))
        return
    out = Path(args.out)
    run = out / args.name
    if not args.eval_only:
        reward = "stuck" if args.stuck else args.reward
        cfg = NavObsConfig(nav_hint=args.nav_hint, stuck_timer=reward != "default")
        run = train(args.name, cfg, args.steps, args.envs, args.ckpt_every, out, args.seed, REWARDS[reward])
    evaluate_run(run, args.eval_runs)


if __name__ == "__main__":
    main()
