"""Cosmos 3 (or any action-conditioned video model) behind the DynamicsModel interface.

How a prediction works:
  1. The candidate commands are turned into the car's path with a state model (bicycle by default;
     on a real car this would be the learned MLP). Cosmos's AV domain is conditioned on *ego motion*,
     not on steering/throttle, so this step is required by the model's input format.
  2. The path becomes AV action rows (sandbox/dynamics/cosmos_actions.py, 10 fps).
  3. The video backend imagines what the camera sees along that path, starting from the current frame.
  4. Rollout.states = the commanded path; Rollout.frames = the imagined video at the backend's fps.
     A frame-to-clearance probe (sandbox/probe.py) turns the frames into extras["clearance"].

Backends:
  SimRenderBackend  a stand-in "perfect video model" that renders the path with the sandbox camera.
                    Runs on a laptop; used for tests, the dream view, and as the upper bound.
  DiffusersBackend  Cosmos3-Edge via Hugging Face diffusers (needs an NVIDIA GPU; see docs/COSMOS.md).
"""

from __future__ import annotations

import time
from typing import Protocol

import numpy as np

from sandbox.dynamics.base import Observation, Rollout
from sandbox.dynamics.bicycle import BicycleDynamics
from sandbox.dynamics.cosmos_actions import (
    AV_FPS,
    WORLD_SCALE,
    av_actions_to_poses,
    camera_poses,
    pad_chunk,
    states_to_av_actions,
)
from sandbox.env.camera import Camera, CameraParams
from sandbox.env.car import STATE_DIM, CarParams

COSMOS_CAMERA = CameraParams(width=832, height=480)  # the AV preset's 480p canvas (sample image 832x480)
AV_PROMPT = "You are an autonomous vehicle planning system."


class VideoBackend(Protocol):
    fps: int

    def generate(self, image: np.ndarray, av_actions: np.ndarray, seed: int = 0) -> np.ndarray:
        """image (H, W, 3) uint8, av_actions (K, 9) -> (K + 1, H', W', 3) uint8; frame 0 = the input."""
        ...


def poses_to_states(poses: np.ndarray, cam: CameraParams, world_scale: float) -> np.ndarray:
    """Inverse of camera_poses for a car on the floor: (..., 4, 4) -> (..., STATE_DIM), speed/steer = 0."""
    fwd = poses[..., :3, 2]
    h = np.arctan2(fwd[..., 1], fwd[..., 0])
    pos = poses[..., :3, 3] / world_scale
    out = np.zeros(poses.shape[:-2] + (STATE_DIM,))
    out[..., 0] = pos[..., 0] - cam.mount_forward * np.cos(h)
    out[..., 1] = pos[..., 1] - cam.mount_forward * np.sin(h)
    out[..., 2] = h
    return out


class SimRenderBackend:
    """Renders the path the AV actions describe, using the true room: what a perfect model would imagine.

    It sees only what Cosmos sees (the start pose implied by `state0` and the AV actions) plus the
    room, so it exercises exactly the same action encoding.
    """

    fps = AV_FPS

    def __init__(self, room, cam: CameraParams = COSMOS_CAMERA, world_scale: float = WORLD_SCALE):
        self.camera = Camera(room, cam)
        self.cam, self.world_scale = cam, world_scale
        self.state0 = None  # set by CosmosDynamics before each call
        self.t0 = 0.0  # the env time of the first frame (moving obstacles, EXPERIMENTS #17)
        # BUGS #20: the car may plan in its own odometry frame (start = origin, EXPERIMENTS #11), but this backend
        # draws the true room. true_state() -> the car's true pose now; each plan's relative motion (the AV actions)
        # is applied to it. None = state0 is already a true room pose (sim views, map-based runs).
        self.true_state = None

    def set_room(self, room):
        self.camera.set_room(room)

    def generate(self, image: np.ndarray, av_actions: np.ndarray, seed: int = 0) -> np.ndarray:
        s0 = self.state0 if self.true_state is None else np.asarray(self.true_state(), float)
        first = camera_poses(s0, self.cam, self.world_scale)
        states = poses_to_states(av_actions_to_poses(av_actions, first), self.cam, self.world_scale)
        room = getattr(self.camera, "room", None)
        if room is None or not hasattr(room, "at"):
            frames = [np.asarray(image)] + [self.camera.render(s) for s in states[1:]]
            return np.stack(frames)
        frames = [np.asarray(image)]  # moving obstacles: each future frame shows them where they will be then
        for k, s in enumerate(states[1:], 1):
            self.camera.set_room(room.at(self.t0 + k / self.fps))
            frames.append(self.camera.render(s))
        self.camera.set_room(room)
        return np.stack(frames)


def allow_history(pipeline_cls):
    """Let diffusers' forward dynamics see several past frames (BUGS #22, EXPERIMENTS #20).

    The pipeline hard-codes "latent frame 0 is given, the rest is generated": one still image, so how fast anything
    moves is unknowable. The model itself takes any clean prefix (the denoising loop reads the condition mask), so this
    re-compiles `prepare_latents` with that one line reading `pipe.history_latents` (default 1 = the old behavior).
    Latent 0 is one frame and each further latent is 4 frames: n latents = 4 (n - 1) + 1 real frames."""
    import inspect
    import sys
    import textwrap

    if getattr(pipeline_cls, "_history_patched", False):
        return
    old = ("vision_condition_frames = [0]\n"
           "                action_condition_frames = list(range(action.chunk_size))")
    new = old.replace("[0]", "list(range(getattr(self, 'history_latents', 1)))")
    src = inspect.getsource(pipeline_cls.prepare_latents)
    # getsource keeps the method's own 4-space indent, so `old` matches as written in the file
    if src.count(old) != 1:
        raise RuntimeError("diffusers' prepare_latents changed: can't add history frames (docs/COSMOS.md)")
    scope: dict = {}
    exec(compile(textwrap.dedent(src.replace(old, new)), "<cosmos history patch>", "exec"),
         sys.modules[pipeline_cls.__module__].__dict__, scope)
    pipeline_cls.prepare_latents = scope["prepare_latents"]
    pipeline_cls._history_patched = True


class DiffusersBackend:
    """Cosmos3 forward dynamics through diffusers (docs/COSMOS.md). Loads the model on first use."""

    fps = AV_FPS

    def __init__(self, model: str = "nvidia/Cosmos3-Edge", steps: int = 30, guidance: float = 1.0,
                 flow_shift: float = 10.0, resolution_tier: int = 480, prompt: str = AV_PROMPT):
        self.model, self.steps, self.guidance, self.flow_shift = model, steps, guidance, flow_shift
        self.resolution_tier, self.prompt = resolution_tier, prompt
        self.pipe = None
        self.last_seconds = 0.0

    def load(self):
        import torch
        from diffusers import Cosmos3OmniPipeline
        from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

        pipe = Cosmos3OmniPipeline.from_pretrained(self.model, torch_dtype=torch.bfloat16, safety_checker=None,
                                                   enable_safety_checker=False)
        pipe.to("cuda")
        allow_history(type(pipe))
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=self.flow_shift,
                                                             use_karras_sigmas=False)
        self.pipe = pipe
        return pipe

    def generate(self, image: np.ndarray, av_actions: np.ndarray, seed: int = 0) -> np.ndarray:
        """image: the current frame (H, W, 3), or the last 4 n + 1 frames (4 n + 1, H, W, 3), oldest first, with
        av_actions then starting at the oldest frame (the motion already driven, then the plan). The returned video
        starts at the oldest frame too."""
        import torch
        from diffusers import CosmosActionCondition
        from PIL import Image

        image = np.asarray(image, dtype=np.uint8)
        past = image if image.ndim == 4 else image[None]
        if len(past) % 4 != 1:
            raise ValueError(f"history must be 4 n + 1 frames (one per latent), got {len(past)}")
        pipe = self.pipe or self.load()
        pipe.history_latents = (len(past) - 1) // 4 + 1
        t0 = time.perf_counter()
        out = pipe(
            prompt=self.prompt,
            action=CosmosActionCondition(mode="forward_dynamics", chunk_size=len(av_actions), domain_name="av",
                                         resolution_tier=self.resolution_tier, view_point="ego_view",
                                         raw_actions=torch.as_tensor(av_actions, dtype=torch.float32),
                                         video=[Image.fromarray(f) for f in past]),
            fps=self.fps, num_inference_steps=self.steps, guidance_scale=self.guidance, use_system_prompt=False,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        )
        self.last_seconds = time.perf_counter() - t0
        return frames_to_uint8(out.video)


    def policy(self, image: np.ndarray, prompt: str, chunk: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Policy mode (EXPERIMENTS #10): first frame + a language goal -> (AV action rows (chunk, 9), the video of
        that motion (chunk + 1, H, W, 3) uint8). Needs a general-purpose checkpoint with an AV policy
        (Cosmos3-Nano or Super; Edge has none, docs/NUREC.md)."""
        import torch
        from diffusers import CosmosActionCondition
        from PIL import Image

        pipe = self.pipe or self.load()
        t0 = time.perf_counter()
        out = pipe(
            prompt=prompt,
            action=CosmosActionCondition(mode="policy", chunk_size=chunk, domain_name="av",
                                         resolution_tier=self.resolution_tier, view_point="ego_view",
                                         image=Image.fromarray(np.asarray(image, dtype=np.uint8))),
            fps=self.fps, num_inference_steps=self.steps, guidance_scale=self.guidance, use_system_prompt=False,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        )
        self.last_seconds = time.perf_counter() - t0
        actions = out.action[0].float().numpy()[:chunk]
        return actions, frames_to_uint8(out.video)


def frames_to_uint8(video) -> np.ndarray:
    """diffusers returns a list of PIL images or a float array in [0, 1]; normalize to (T, H, W, 3) uint8."""
    if isinstance(video, (list, tuple)) and len(video) and hasattr(video[0], "size"):
        return np.stack([np.asarray(f.convert("RGB")) for f in video])
    arr = np.asarray(video)
    if arr.ndim == 5:  # (batch, T, H, W, 3)
        arr = arr[0]
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr * 255.0 if arr.max() <= 1.0 else arr), 0, 255).astype(np.uint8)
    return arr


class CosmosDynamics:
    """DynamicsModel that imagines video along each candidate's path. Slow: use 8-16 candidates."""

    def __init__(self, backend: VideoBackend, path_model=None, world_scale: float = WORLD_SCALE,
                 cam: CameraParams = COSMOS_CAMERA, probe=None, sim_dt: float = 0.05, seed: int = 0,
                 clearance_mode: str = "probe", car: CarParams | None = None, now_horizon_s: float | None = None):
        """clearance_mode: how the probe turns frames into extras['clearance'].
        "probe": the probe's front-of-car clearance on each imagined frame (default).
        "rays": the probe's 9 rays on the current frame and on every imagined frame, placed at the camera pose each
        frame was imagined from, then the car's whole disc cover checked against those points along the path. The
        same checker as ReactiveProbeDynamics, so imagination only adds viewpoints (EXPERIMENTS #9)."""
        self.car = car or CarParams()
        self.backend, self.path_model = backend, path_model or BicycleDynamics(self.car)
        self.world_scale, self.cam, self.probe, self.sim_dt, self.seed = world_scale, cam, probe, sim_dt, seed
        self.clearance_mode = clearance_mode
        self.now_horizon_s = now_horizon_s  # rays mode: current-frame points only for this long (EXPERIMENTS #16)

    def set_room(self, room):
        if hasattr(self.backend, "set_room"):
            self.backend.set_room(room)

    def predict(self, obs: Observation, actions: np.ndarray) -> Rollout:
        if obs.state is None or obs.image is None:
            raise ValueError("CosmosDynamics needs obs.state (for the path) and obs.image (the first frame)")
        actions = np.asarray(actions, dtype=np.float64)
        path = self.path_model.predict(obs, actions).states  # (N, H, STATE_DIM)
        s0 = obs.state.to_array()
        av = states_to_av_actions(s0, path, self.sim_dt, self.backend.fps, self.world_scale, self.cam)
        k = av.shape[1]
        if hasattr(self.backend, "state0"):
            self.backend.state0 = s0
            self.backend.t0 = float(obs.t)
        t0 = time.perf_counter()
        frames = np.stack([self.backend.generate(obs.image, pad_chunk(a), seed=self.seed + i)[1:k + 1]
                           for i, a in enumerate(av)])
        stride = int(round(1.0 / (self.backend.fps * self.sim_dt)))
        extras = dict(av_actions=av, video_fps=self.backend.fps, gen_seconds=time.perf_counter() - t0,
                      frame_steps=np.arange(k) * stride + stride - 1)  # sim step index each frame shows
        if self.probe is not None and self.clearance_mode == "rays":
            extras["clearance"], extras["front_clearance"] = self._ray_clearance(obs, path, frames, extras)
        elif self.probe is not None:
            extras["clearance"] = self.probe(frames)
        return Rollout(states=path, frames=frames, extras=extras)

    def _ray_clearance(self, obs: Observation, path: np.ndarray, frames: np.ndarray, extras: dict):
        from sandbox.dynamics.reactive import current_points, plan_clearance, ray_points
        from sandbox.probe import N_RAYS

        out = self.probe.outputs(frames)  # (N, K, N_RAYS + 1)
        steps = extras["frame_steps"]
        now = current_points(self.probe, obs, self.cam)
        clear = np.empty(out.shape[:2])
        times = (steps + 1) * self.sim_dt
        for n in range(len(path)):
            fut = [ray_points(out[n, j, :N_RAYS], path[n, steps[j]], self.cam) for j in range(len(steps))]
            clear[n] = plan_clearance(path[n, steps], now, np.concatenate(fut), self.car, times, self.now_horizon_s)
        return clear, out[..., N_RAYS]
