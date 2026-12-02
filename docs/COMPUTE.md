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

### 1. Duke CS department cluster (best fit; CS students have access)

- **Account:** declared CS majors should already have one (per a CS course setup page,
  [CS 372](https://sites.duke.edu/cs372s26/setup/)); students in a CS course get one
  automatically in the second week of classes. Faculty can also request one (Standard Account
  form, apps.cs.duke.edu/accounts/individual) for anyone else. No separate step for GPUs: pick
  `--partition=compsci-gpu` in the job script.
- **Prereqs:** Duke NetID password + Duo MFA (no separate CS password). Optional: add an SSH key
  at the OIT Account Self-Service portal (idms-web-selfservice.oit.duke.edu/advanced).
- **Web option:** JupyterLab via Open OnDemand at https://ondemand.cs.duke.edu (pick
  compsci-gpu and 1 GPU).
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

  **Checked on the cluster** (`sinfo -p compsci-gpu -o "%N %G"`, 2026-12-01), all in `compsci-gpu`:

  | Slurm GPU name | nodes | request with |
  |---|---|---|
  | `rtx_pro_6000` (96 GB) | compsci-cluster-fitz-[45-49], 4 each | `--gres=gpu:rtx_pro_6000:1` |
  | `a6000` (48 GB) | compsci-cluster-fitz-[05-08], 4 each | `--gres=gpu:a6000:1` |
  | `a5000` (24 GB) | compsci-cluster-fitz-[01-04,09-34] + some linux nodes | `--gres=gpu:a5000:1` |
  | `rtx_5000`, `v100`, `p100`, `rtx_2080` | linux*, gpu-compute* | |
- **Personal projects:** the pages say accounts are for "students, guests and research
  associates" and neither allow nor forbid personal work. Be a good citizen on shared GPUs: short
  jobs, release GPUs when done, don't park interactive sessions on them.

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

1. **Done:** logged in and listed the GPU types (table above).
   **Done (2026-12-01):** repo cloned on the cluster, 75/75 tests pass, and `gpu_check.sbatch` with
   `--gres=gpu:rtx_pro_6000:1` got an *NVIDIA RTX PRO 6000 Blackwell Max-Q* (97,887 MiB), driver
   595.84 / CUDA 13.2, `torch 2.15.0+cu132`, `cuda True`. Note for Phase 5: Blackwell is compute
   capability 12.x, so any compiled CUDA extensions (flash-attention, Transformer Engine) need
   builds that support it.
2. **Before Phase 5:** move the repo to a private GitHub repo (or `git bundle` / `rsync`), set it
   up on the cluster as below, and run the GPU check job.
3. **Optional:** if you later want H200s on the DCC or a research home for the project, email a
   professor whose work is close (robotics, RL, world models, vision); draft below.

### Draft email to a potential advisor (optional)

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
> Would you be open to advising it, possibly as an independent study, and do you know if your
> group has DCC GPU allocation (H200) I could use for the fine-tuning runs? I'm happy to share the repo and results so far (planner
> reaches 100% of evaluation goals; learned dynamics within 4 cm of true physics over 2 s).
>
> Thanks, [name]

## Setting this repo up on a cluster

Tested on the CS cluster. The repo is private, so the cluster first needs its own GitHub SSH key
(`ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""`, add `~/.ssh/id_ed25519.pub` at
github.com/settings/ssh/new, then `ssh -T git@github.com` and answer `yes`). Tests take ~2 min on
the login node (1 CPU) vs ~7 s on a laptop; that's expected.

```bash
ssh <netid>@login.cs.duke.edu
git clone git@github.com:AngadMiglani/AVSandbox.git && cd AVSandbox   # private: needs a GitHub SSH key on the cluster
curl -LsSf https://astral.sh/uv/install.sh | sh          # installs uv to ~/.local/bin
~/.local/bin/uv venv --python 3.13 .venv
~/.local/bin/uv pip install -e ".[dev,learn,rl]"         # no pygame needed on a cluster
.venv/bin/python -m pytest -q
```

Job scripts are in `scripts/slurm/` (submit from the repo root):

```bash
sbatch scripts/slurm/gpu_check.sbatch                               # what GPU did I get? does torch see it?
sbatch --gres=gpu:rtx_pro_6000:1 scripts/slurm/gpu_check.sbatch    # ask for a 96 GB card specifically
NAME=lidar_stuck ARGS="--stuck" sbatch scripts/slurm/train_ppo.sbatch
sbatch scripts/slurm/evaluate.sbatch
squeue -u $USER          # your jobs
tail -f slurm-*.out      # follow output
```

No GUI on the cluster: use `--save run.rrd` with `run_mpc.py` and open the `.rrd` locally in
Rerun, or rely on the GIFs and tables the scripts write.

### Disk on the CS cluster

- **Home** (`/home/users/<netid>`): 100 GB quota (`quota -s`). Python envs, the uv cache, and the
  cosmos-framework checkout (~35 GB with its env and converted checkpoints) live here.
- **Scratch** (`/usr/xtmp/<netid>`, shared, ~186 TB free): model downloads (`HF_HOME`) and
  `outputs/cosmos` (symlinked there by `night.sh`: clips, fine-tune data, fine-tune checkpoints,
  which are ~24 GB each with optimizer state). Home and xtmp are both NFS, and uv's build cleanup can
  fail on either (`Device or resource busy` / `Directory not empty`). Install with a node-local cache:
  `UV_CACHE_DIR=/tmp/$USER-uv UV_LINK_MODE=copy ~/.local/bin/uv pip install -e ".[...]"`.
- `/tmp` on the nodes is a RAM disk (tmpfs): big temporary files there count against the job's memory
  (an Apptainer image build OOM-killed a 32 GB job). Use `/usr/xtmp/$USER/...` for those.
- Apptainer is installed (`apptainer pull docker://...` runs Docker images without root); Docker isn't.
- `scripts/slurm/night.sh` queues all the Phase 5 jobs at once. Run `git pull` *before* it: bash
  reads a script as it runs, so a pull inside it doesn't apply to the run already started.
- Blender (headless rendering, docs/RENDER.md): `bash scripts/render/install_blender.sh` installs the pinned
  4.5.17 LTS tarball to `/usr/xtmp/$USER/blender` (no root). Cycles finds the RTX PRO 6000 via OptiX; Eevee runs
  headless on the GPU through EGL. Jobs: `scripts/slurm/render.sbatch`.
