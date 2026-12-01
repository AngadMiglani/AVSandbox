# Running this project on Duke compute

Researched 2026-12-01 from Duke's public docs (links below). Things the docs don't say are marked
**unverified**; confirm them before relying on them.

## What this project needs

| Phase | Compute | Laptop OK? |
|---|---|---|
| 1-3 (sandbox, MPC, MLP dynamics) | CPU, minutes | yes |
| 4 (PPO) | CPU, ~10-20 min per 2M-step run on 4 cores | yes; a CPU node with 16+ cores runs several variants at once |
| 5 (Cosmos3-Edge 4B) | one large-memory GPU: zero-shot inference may fit in 48 GB; LoRA fine-tuning wants ~80 GB-class | **no** |

So the cluster matters for Phase 5, and it's a nice speedup for Phase 4 sweeps.

## Your options, best fit first

### 1. Duke CS department cluster (best fit, needs a faculty sponsor)

- **Account:** students can't self-request. A primary or secondary CS faculty member requests it
  for you through the Standard Account form (apps.cs.duke.edu/accounts/individual) and keeps
  sponsoring it. Whether CS majors get one automatically is **not stated**.
  ([accounts](https://computing.cs.duke.edu/access/accounts), [CSL accounts](https://cs.duke.edu/csl/accounts))
- **Login:** `ssh <netid>@login.cs.duke.edu` (NetID + password). Submit Slurm jobs from there.
- **Partitions:** `compsci` (CPU; "if unsure, use compsci") and `compsci-gpu` (GPU only; don't
  put CPU jobs there). Research-group partitions exist but are for their groups.
  ([Slurm](https://computing.cs.duke.edu/compute/slurm), [GPU computing](https://computing.cs.duke.edu/compute/gpu-computing/))
- **Limits:** 500 CPUs, 50 GPUs, 10 TB RAM per user across compsci + compsci-gpu. Default job time
  4 days (the partition allows up to 90). **Not backed up**: keep code in git, copy results off.
- **GPUs listed** ([hardware](https://computing.cs.duke.edu/compute/cluster)):

  | GPU | memory | count | useful for |
  |---|---|---|---|
  | RTX PRO 6000 | 96 GB | 20 | **Phase 5 fine-tuning** |
  | RTX A6000 | 48 GB | 16 | Phase 5 zero-shot / probe training |
  | RTX 5000 Ada | 32 GB | 5 | |
  | RTX A5000 | 24 GB | 124 | small models |
  | V100 / P100 / 2080 Ti | 32 / 12 / 11 GB | 10 / 26 / 30 | small models |

  **Unverified:** which partition holds the 96 GB nodes and their Slurm GPU names. Once logged in:
  `sinfo -p compsci-gpu -o "%N %G"`.
- **Personal projects:** the pages say accounts are for "students, guests and research
  associates" and neither allow nor forbid personal work. The clean way is to run it as research
  with your sponsor (see the email below).

### 2. Duke Compute Cluster (DCC), university-wide (needs a lab / PI)

- **Access:** any NetID can be *added*, via Research Toolkits, by a lab group's point of contact.
  PhD students can claim their own allocation; undergrads aren't addressed. The DCC "is intended
  for Duke-sponsored, faculty-led research." ([access](https://dcc.duke.edu/dcc/access/))
- **GPU partitions** ([partitions](https://dcc.duke.edu/dcc/partitions)):
  - `gpu-common`: Duke-owned GPUs (RTX 5000 Ada 32 GB, A5000 24 GB, 2080 Ti), max 2 days.
  - `scavenger-gpu`: lab-owned GPUs incl. 48 GB A6000 / RTX 6000 Ada, preemptible, max 7 days.
  - `h200-shared`: **H200 141 GB** (72 GPUs), by request form, max 2 days. The best Phase 5 option
    if you get a PI's allocation.
  - A100 80 GB / H100 94 GB nodes exist but belong to specific labs.
- Course-only DCC access can't use `common` / `gpu-common`.

### 3. OIT VCM "UndergradGPU" containers (self-service, start today)

- OIT runs an **undergrad-only GPU cluster** of JupyterLab containers "aimed at student projects",
  launched as **"UndergradGPU"** containers from https://cmgr.oit.duke.edu.
  ([VCM GPU help](https://vcm.duke.edu/help/30))
- **Unverified:** GPU model, memory, and session limits. Good for checking PyTorch/CUDA and
  small experiments, probably not Cosmos fine-tuning. "GPUscavenger" containers also exist but can
  be killed when courses need capacity.

### 4. NCShare (lead, not checked)

Duke's DCC page mentions NCShare: Duke users can sign up with their NetID for non-commercial
research and education. **Unverified**; see https://ncshare.org.

## Recommended path

1. **Today:** launch an UndergradGPU container at cmgr.oit.duke.edu, check what GPU you get
   (`nvidia-smi`), and run this repo's tests there.
2. **This week:** email a CS professor whose work is near this project (robotics, RL, world
   models, vision) to sponsor a CS account, ideally as independent study / research. That gives
   you the CS cluster (96 GB GPUs) and a legitimate home for the project. If they also have a DCC
   group, ask about H200 access for Phase 5.
3. **Before Phase 5:** move the repo to a private GitHub repo (or `git bundle`), set it up on the
   cluster as below, and run the GPU check job.

### Draft email to a potential sponsor

> Subject: Sponsoring a CS account for an independent world-model / MPC project
>
> Hi Professor ___,
>
> I'm a CS undergrad working on a self-directed project: a simulated RC car that plans by
> imagining futures with a learned dynamics model (MPC with sampling), comparing a hand-written
> physics model, a learned MLP, and a PPO baseline. The next step is swapping in NVIDIA's Cosmos 3
> video world model and fine-tuning it on the simulator's driving logs, which needs a single
> ~80-96 GB GPU.
>
> Would you be willing to sponsor a CS department account so I can use the compsci-gpu partition,
> possibly as an independent study? I'm happy to share the repo and results so far (planner
> reaches 100% of evaluation goals; learned dynamics within 4 cm of true physics over 2 s).
>
> Thanks, [name]

## Setting this repo up on a cluster

```bash
ssh <netid>@login.cs.duke.edu
git clone <your private repo url> rc-sandbox && cd rc-sandbox
curl -LsSf https://astral.sh/uv/install.sh | sh          # installs uv to ~/.local/bin
~/.local/bin/uv venv --python 3.13 .venv
~/.local/bin/uv pip install -e ".[dev,learn,rl]"         # no pygame needed on a cluster
.venv/bin/python -m pytest -q
```

Job scripts are in `scripts/slurm/` (submit from the repo root):

```bash
sbatch scripts/slurm/gpu_check.sbatch                               # what GPU did I get? does torch see it?
NAME=lidar_stuck ARGS="--stuck" sbatch scripts/slurm/train_ppo.sbatch
sbatch scripts/slurm/evaluate.sbatch
squeue -u $USER          # your jobs
tail -f slurm-*.out      # follow output
```

No GUI on the cluster: use `--save run.rrd` with `run_mpc.py` and open the `.rrd` locally in
Rerun, or rely on the GIFs and tables the scripts write.
