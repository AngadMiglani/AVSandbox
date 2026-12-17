# Cosmos 3 facts

Checked 2026-12-01 against NVIDIA's model card, the NIM action docs, and the Cosmos Framework source
(`github.com/NVIDIA/cosmos-framework`, files named below). Anything marked **assumed** is our choice,
not NVIDIA's.

## Model

- `nvidia/Cosmos3-Edge` on Hugging Face: ~4B parameters, license OpenMDW-1.1 (commercial and
  non-commercial use). Gating: not stated. Only BF16 is tested.
- Tested GPUs include the **RTX PRO 6000 Blackwell** (our CS-cluster card), H100, B200.
- Model card benchmark, AV forward dynamics (one 61-frame clip at 480p, batch 1): **5.3 s** with PyTorch on an
  RTX PRO 6000 Blackwell, 3.7 s on an H100. So 8 candidates is ~40 s of thinking per replan.
- GPU memory for Edge: not published. Measure with `torch.cuda.max_memory_allocated()`.

## Forward dynamics, AV domain

"Forward dynamics predicts future visual observations from an initial image and an action trajectory."

| | value | source |
|---|---|---|
| domain | `domain_name="av"`, `view_point="ego_view"` | diffusers FD notebook |
| action row | 9 numbers: translation (3) + rot6d (6) | `pose_utils.py`, NIM docs |
| what a row means | relative camera pose `delta = T_i^-1 @ T_(i+1)` between consecutive frames (`backward_framewise`) | `pose_utils.py` |
| pose frame | camera-to-world, **OpenCV camera axes: x right, y down, z forward**, meters | framework FD notebook |
| rot6d | first two **columns** of the 3x3 rotation, `[R[:,0], R[:,1]]` | `pose_utils.convert_rotation` |
| translation scale | AV actions store translation x **1.35** (decoders divide by 1.35) | FD + ID notebooks |
| chunk | 60 rows -> 61 frames (frame 0 = the conditioning image); chunk must be a multiple of 4 | NIM, notebooks |
| fps | 10 | AV preset |
| resolution | tier 480 (sample image 832x480); Edge also supports tier 256 | AV preset, model card |
| prompt | `"You are an autonomous vehicle planning system."` | notebooks |
| sampling | 30 steps, guidance 1.0, UniPC with `flow_shift=10.0`, `use_system_prompt=False` | diffusers notebook |

Sanity check on NVIDIA's sample `av_traj_left.json`: last row `[-0.105, -0.012, 1.153, 0.9995, -0.0025,
0.0327, ...]`, i.e. moving forward (+z), drifting left (-x), and the right axis rotating toward forward
(col0.z > 0) = turning left. Our encoder reproduces those signs (`tests/test_cosmos.py`).

## Diffusers call (from the framework's diffusers FD notebook)

```python
pip install "diffusers @ git+https://github.com/huggingface/diffusers.git" accelerate av imageio imageio-ffmpeg
from diffusers import Cosmos3OmniPipeline, CosmosActionCondition
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

pipe = Cosmos3OmniPipeline.from_pretrained("nvidia/Cosmos3-Edge", torch_dtype=torch.bfloat16,
                                           safety_checker=None, enable_safety_checker=False).to("cuda")
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=10.0, use_karras_sigmas=False)
out = pipe(prompt=..., action=CosmosActionCondition(mode="forward_dynamics", chunk_size=60, domain_name="av",
           resolution_tier=480, raw_actions=torch.tensor(a, dtype=torch.float32), image=pil_image,
           view_point="ego_view"),
           fps=10, num_inference_steps=30, guidance_scale=1.0, use_system_prompt=False,
           generator=torch.Generator("cuda").manual_seed(0))
frames = out.video   # 61 frames; frame 0 is the conditioning frame
```

Note: the framework's diffusers notebook lists only Nano/Super in `MODEL_IDS`; Edge is said to work by
swapping the model name ("nothing else changes"). Its *TensorRT-LLM* path does **not** serve Edge's action
weights. If Edge fails in diffusers, fall back to `nvidia/Cosmos3-Nano` (16B) for the zero-shot test.

## Fine-tuning

The cookbook has a "Forward dynamics: post-train a forward-dynamics model on DROID" recipe and a
"Generation: full SFT or LoRA" recipe in `cosmos-framework`. Nothing AV-specific; we'll adapt the FD recipe.

## Our mapping (sandbox -> AV actions)

- **World scale (assumed):** our car is 1/10 scale with the camera 0.12 m up. Pictures are unchanged if
  the whole world is scaled up, so we report translations x10 (`world_scale=10`): the camera becomes 1.2 m
  high and 0.5 m/s becomes 5 m/s, both close to what the AV data looks like. `world_scale=1` is kept as an
  option to compare.
- **Timing:** the sim runs at 20 Hz; AV actions are at 10 fps, so we take every second state.
- **Pose:** camera pose from the car state (mount 0.28 m ahead of the rear axle, 0.12 m up), world z up,
  camera axes: right = (sin h, -cos h, 0), down = (0, 0, -1), forward = (cos h, sin h, 0).
- **Resolution:** the sandbox camera renders at 832x480 (same 90° horizontal FOV) for Cosmos.

## Zero-shot results (2026-12-01, CS cluster, RTX PRO 6000)

`scripts/cosmos_zero_shot.py --backend diffusers --clips 8` (Cosmos3-Edge, 30 steps): frame 0 + the
car's actual motion as AV actions, 60 predicted frames compared with the real ones.

- **Speed:** 8.5 s per 60-frame clip (~0.14 s per frame); first call ~18 s (warm-up). Peak GPU memory
  12.2 GiB, so Edge fits easily on the 48 GB and 96 GB cards.
- **Quality:** coarse PSNR 17.3 / 14.4 / 13.5 dB at 1 / 3 / 6 s, vs 17.6 / 14.3 / 13.9 for repeating
  frame 0. Zero-shot is no better than standing still in pixel terms.
- **Fine-tuned** (4 GPUs x 7,500 steps on 2,000 expert clips; `export_iter_*/planner`, BUGS #14-16), the same 8
  clips, coarse PSNR at 1 / 3 / 6 s: 2,500 steps 21.2 / 16.8 / 16.5, 5,000 steps 22.4 / 17.0 / 16.6, **7,500 steps
  24.5 / 18.5 / 17.0** (full res 22.9 / 18.0 / 16.7). Every checkpoint beats both zero-shot and the frozen frame, and
  more training is better throughout: +7 dB over zero-shot at 1 s, +3.5 dB at 6 s. 25 s per 60-frame clip on an
  A5000 (`outputs/cosmos/ft_eval/iter_*` on the cluster).
- **Unseen rooms** (`cosmos_zero_shot.py --held-out --clips 24`: freshly generated random rooms, seeds 60000+,
  layouts in no training set; 7 of the 8 clips above are in rooms the fine-tune saw): fine-tuned (7,500 steps) coarse
  PSNR **24.3 / 18.4 / 17.6** at 1 / 3 / 6 s vs zero-shot 18.7 / 14.6 / 14.2 and frozen 18.1 / 15.2 / 14.8. Same as
  in the seen rooms (24.5 / 18.5 / 17.0): the gain is not memorized layouts; it carries over to new rooms of the same
  style (~3.6x lower MSE than zero-shot at 1 s).
- **Unseen realistic rooms** (40 clips in the 2 held-out Infinigen rooms, EXPERIMENTS #13), full-res PSNR at
  1 / 3 / 6 s: frozen 17.6 / 15.4 / 15.4, zero-shot 18.6 / 15.2 / 14.3, v2 (cartoon clips only) 16.1 / 14.3 / 12.8,
  **v3 (v2 + 1,000 realistic clips, 40k steps on one RTX PRO 6000) 21.8 / 19.5 / 18.6**. The new look needs
  realistic fine-tuning data; with it, the gain carries over to rooms the model never saw.
  v4m (v3's data + 4,000 ball clips, 40k steps) on the same rooms: 21.6 / 19.3 / 18.4, i.e. no realism lost; on
  held-out ball clips it stops freezing balls but doesn't yet predict where they go (EXPERIMENTS #17).
- **What the GIFs show** (`outputs/cosmos/zero_shot/*.gif` on the cluster):
  - Motion direction is right. Turns move the scene the right way, so the action encoding works.
  - Appearance drifts once new parts of the room come into view: wrong colors and objects, a person,
    and in the corridor clip a real outdoor road by 3 s (the AV data prior).
- **World scale 1 vs 10:** no real difference (EXPERIMENTS #5).
- **Video MPC with Cosmos** (`run_cosmos_mpc.py --backend diffusers --room corridor --collision map`,
  12 candidates, 2 s horizon, replan every 0.5 s): **reached the goal** in 14.8 s of driving, no
  collisions, 0 safety stops, 30 plans, ~35 s of thinking per plan (12 x ~2.9 s per 20-frame chunk),
  18 min wall time. Caveat: with `--collision map` the scorer reads the commanded path and the map,
  so Cosmos's video doesn't change the decision yet. The run that tests the video is
  `--collision probe` (queued, zero-shot) and the same after fine-tuning.

Next: fine-tune on 2,000 sandbox clips (`cosmos_ft/`) and repeat this test.

## What Cosmos can and can't predict (2026-12-17)

- **It needs to see the past.** Forward dynamics conditions on ONE clean frame, in NVIDIA's recipe and in diffusers; nothing in
  one picture says how things move (BUGS #22). `history=8` gives it 9 frames (any multiple of 4, plus 1).
- **Balls in sandbox rooms, retrained with the past:** right place in 72% of frames 0-1 s ahead, 39% at 1-2 s, chance beyond
  (EXPERIMENTS #20). With one picture: 31% after 40,000 steps.
- **Real people:** stock Cosmos finds 14% of them 1-2 s ahead, fine-tuned for 4,000 steps on real walking video 22%: still no
  better than "nothing moves" (24%) and far less than the
  1.5 M-parameter occupancy forecast (67%), which is also ~1,000x faster (EXPERIMENTS #22).
- **So, in this project:** the occupancy forecast drives; Cosmos is the research track. As a teacher it can't beat the car's own
  later scans, which are free and correct labels.

## Fine-tuning runs (2026-12-01, one RTX PRO 6000)

Full fine-tune of Cosmos3-Edge forward dynamics (AV domain) on 2,000 sandbox clips, 20-action chunks
(21 frames, 832x480), batch 1, `scripts/slurm/cosmos_ft.sbatch`:

- **Speed / memory:** 0.61 s per step, peak 31 GiB GPU memory; 24 GB per checkpoint (with optimizer).
- **10,000 steps** (~1 pass over the 2,000 clips x 5 windows), 1 h 46 min. Training loss (noisy per step,
  so averaged per 1,000 steps): 0.75, 0.74, 0.58, 0.60, 0.65, 0.61, 0.43, 0.47, 0.42, 0.48. It falls
  ~40%, mostly in the second half as the learning rate decays.
- Checkpoints: `outputs/cosmos/ft_runs/iters_10000/.../checkpoints/iter_0000{02500,05000,07500,10000}`.
- Not yet measured: prediction quality. Needs the checkpoint converted for inference
  (`cosmos_framework/scripts/convert_model_to_diffusers.py`) and the zero-shot test re-run on the same clips.
