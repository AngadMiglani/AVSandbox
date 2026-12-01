# Experiments log

Ideas tried in this sandbox, what was changed, and what was measured. Every idea stays in the
code as an option (never silently replacing the default), so results remain comparable.
Bugs go in `docs/BUGS.md`; this file is for design ideas and their outcomes.

| # | Date | Idea | Where (option) | Status |
|---|---|---|---|---|
| 2 | 2026-11-30 | PPO reward: penalize lingering without progress, + stuck timer input | `train_ppo.py --stuck` | training |
| 1 | 2026-11-30 | PPO epsilon-greedy: random bursts so the greedy policy can't stay wedged | `--epsilon`, `ppo:<zip>@<eps>` | measured: no real gain |

---

## 2. Penalize lingering in the same spot (no-progress penalty)

**Proposed by:** the user, after watching the lidar PPO policy circle on the wrong side of the
doorway divider for minutes instead of trying the door.

**Problem it targets:** the original reward pays for geodesic progress and charges only 0.005 per
step. Circling for 30 s without progress costs ~3 in total, less than a collision (5), so
hovering in place is a "safe" strategy the policy learned to prefer over trying something new.

**Change (`RewardConfig` / `STUCK_REWARD` in `sandbox/rl/nav_env.py`):**
- "Stuck" = the car hasn't beaten its best geodesic distance to the goal by 5 cm. Moving around
  without getting closer counts as stuck, which is what was observed.
- After 2 s stuck, every further step costs an extra 0.02.
- After 15 s stuck, the episode ends.
- Collision penalty raised from 5 to 10, so the most the stuck penalty can add up to
  (260 steps x 0.025 = 6.5) is always less than crashing. Otherwise crashing on purpose would be
  the cheapest way out.
- Observation gains a stuck timer (time since last progress), so the policy can tell "just got
  here" from "been circling for 10 s" and learn to switch behavior. Without it the penalty would
  depend on something the policy can't see.

**Run:** `python -m sandbox.rl.train_ppo --name lidar_stuck --stuck` (2M steps), then the doorway
split test (goal through the door vs. same room) and the 50-task eval.

**Result:** pending.

---

## 1. Epsilon-greedy for the PPO policy

**Proposed by:** the user ("need it to be greedy then, have an epsilon"), after the lidar PPO policy
got stuck against the doorway divider.

**Change (`PPOAgent(epsilon=..., burst=10)`):** at run time the policy is greedy (deterministic). With
probability epsilon per step it instead holds one random command for 10 steps (0.5 s); a single
random 50 ms step barely moves the car. Only at run time: adding epsilon-greedy to PPO *training*
would make it learn from actions it didn't choose, which breaks PPO's update (PPO already
explores during training by sampling from its own action distribution).

**Result** (lidar policy, 2M steps, 40 doorway tasks, eval noise on):

| epsilon | goal through the door (31) | same room (9) |
|---|---|---|
| 0 | 9 reached, 9 crash, 13 stuck | 7 reached |
| 0.02 | 9 reached, 14 crash, 8 stuck | 7 reached |
| 0.05 | 11 reached, 8 crash, 12 stuck | 8 reached |
| 0.1 | 6 reached, 17 crash, 8 stuck | 4 reached |
| 0.2 | 0 reached, 25 crash, 6 stuck | 1 reached |

**Takeaway:** random bursts turn "stuck" into "crash" (no safety filter on PPO, and the policy still
doesn't know where the door is). 0.05 is the best setting but within noise of 0. The bottleneck is
information (where is the door?) and the reward (hovering was cheap), not exploration at run time;
that led to idea 2 and the map-hint variant.

---

## Template

```markdown
## N. <idea>

**Proposed by:** who, and what prompted it.
**Problem it targets:** why the current behavior happens.
**Change:** what was added and where (as an option, default unchanged).
**Run:** the exact command(s).
**Result:** numbers, before vs. after, same tasks.
**Takeaway:** what it tells us, what to try next.
```
