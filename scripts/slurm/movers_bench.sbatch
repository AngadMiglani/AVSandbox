#!/bin/bash
# EXPERIMENTS #17: does imagining the future help when things move? 50 seeded benchmark tasks (random room, red
# backpack goal, no coordinates), each driven 5 ways on CPU (the sandbox raycaster; no GPU, no Cosmos):
#   movers/<cond>   2 balls rolling across the route: no imagination, perfect imagination (the sim renders the true
#                   future, balls included), perfect imagination with --now-horizon 0.5
#   static/<cond>   the same rooms without balls (control): no imagination, perfect imagination --now-horizon 0.5
#   sbatch --array=0-49 scripts/slurm/movers_bench.sbatch                 all 5 per task (~4 h of CPU per task)
#   for r in movers/reactive movers/imagine movers/imagine_now05 static/reactive static/imagine_now05; do
#     RUN=$r sbatch --array=0-49 --job-name=rc-movers-${r//\//-} scripts/slurm/movers_bench.sbatch; done   # 250 jobs
#   more tasks: TASK_SEED=100050 RUN=... sbatch --array=0-149 ... (seeds 100050-100199, same output folders)
#   then: .venv/bin/python scripts/merge_runs.py outputs/movers_bench && compare_runs.py (printed by merge_runs)
#SBATCH --job-name=rc-movers
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=8:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=4
SEED=$(( ${TASK_SEED:-100000} + SLURM_ARRAY_TASK_ID ))
ROOT=${OUT_ROOT:-outputs/movers_bench}
COMMON="--rooms task_$SEED --goal object --detector color --seconds ${SECONDS_:-120} ${ARGS:-}"
run() {  # <group> <name> <condition> <extra args>; RUN=<group>/<name> runs only that one
  [ -n "${RUN:-}" ] && [ "$RUN" != "$1/$2" ] && return 0
  .venv/bin/python -u scripts/camera_only.py $COMMON --conditions "$3" $4 --out "$ROOT/$1/$2/task_$SEED"
}
run movers reactive        camera_reactive    "--movers 2"
run movers imagine         camera_imagine_sim "--movers 2"
run movers imagine_now05   camera_imagine_sim "--movers 2 --now-horizon 0.5"
run movers reactive_nomap  camera_reactive    "--movers 2 --own-map off"   # no memory of seen obstacles: a ball
run movers imagine_nomap   camera_imagine_sim "--movers 2 --own-map off"   # isn't remembered as a wall where it was
run movers reactive_forget camera_reactive    "--movers 2 --forget-moving 1.0"   # EXPERIMENTS #19: the map
run movers imagine_forget  camera_imagine_sim "--movers 2 --forget-moving 1.0"   # forgets moving things
run static reactive_forget camera_reactive    "--forget-moving 1.0"              # ...without losing static memory
run static reactive        camera_reactive    ""
run static imagine_now05   camera_imagine_sim "--now-horizon 0.5"
