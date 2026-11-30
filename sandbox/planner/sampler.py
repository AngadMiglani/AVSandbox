"""Candidate action-sequence generation: (N, H, 2) arrays of [steering, throttle] in [-1, 1]."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SamplerConfig:
    n_candidates: int = 64
    horizon: int = 40
    frac_random: float = 0.25  # fully random smooth sequences
    noise_std: tuple[float, float] = (0.45, 0.35)  # steering, throttle noise around the nominal plan
    n_knots: int = 5  # smoothness: noise/random sequences are interpolated between this many knots
    include_primitives: bool = True


# name -> (steering, throttle), held constant for the whole horizon
PRIMITIVES: dict[str, tuple[float, float]] = {
    "hard_left": (1.0, 0.5),
    "straight": (0.0, 0.5),
    "hard_right": (-1.0, 0.5),
    "brake": (0.0, 0.0),
    "reverse_left": (1.0, -0.6),
    "reverse": (0.0, -0.6),
    "reverse_right": (-1.0, -0.6),
}


def smooth_noise(rng: np.random.Generator, n: int, horizon: int, n_knots: int, std) -> np.ndarray:
    """(n, horizon, 2) noise, piecewise-linear between random knots (cheap low-pass)."""
    knots = rng.normal(0.0, 1.0, (n, n_knots, 2)) * np.asarray(std)
    kt = np.linspace(0, horizon - 1, n_knots)
    t = np.arange(horizon)
    out = np.empty((n, horizon, 2))
    for c in range(2):
        out[..., c] = np.array([np.interp(t, kt, k) for k in knots[..., c]])
    return out


class CandidateSampler:
    def __init__(self, config: SamplerConfig | None = None, rng: np.random.Generator | None = None):
        self.cfg = config or SamplerConfig()
        self.rng = rng or np.random.default_rng()

    def primitives(self) -> np.ndarray:
        H = self.cfg.horizon
        return np.array([np.tile(a, (H, 1)) for a in PRIMITIVES.values()], dtype=float)

    def sample(self, nominal: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Returns (actions (N, H, 2), source labels (N,)): 0 = nominal, 1 = noisy nominal, 2 = random, 3 = primitive."""
        cfg, rng = self.cfg, self.rng
        H, N = cfg.horizon, cfg.n_candidates
        nominal = np.zeros((H, 2)) if nominal is None else nominal
        parts, labels = [nominal[None]], [0]
        prims = self.primitives() if cfg.include_primitives else np.empty((0, H, 2))
        n_rand = int(round(cfg.frac_random * N))
        n_noisy = N - 1 - len(prims) - n_rand
        if n_noisy < 0:
            raise ValueError("n_candidates too small for primitives + random fraction")
        parts.append(nominal[None] + smooth_noise(rng, n_noisy, H, cfg.n_knots, cfg.noise_std))
        labels += [1] * n_noisy
        rand = smooth_noise(rng, n_rand, H, cfg.n_knots, (0.8, 0.8))
        parts.append(rand)
        labels += [2] * n_rand
        parts.append(prims)
        labels += [3] * len(prims)
        return np.clip(np.concatenate(parts), -1.0, 1.0), np.array(labels)
