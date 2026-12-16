"""Find the goal object in a camera frame, and place it on the floor (EXPERIMENTS #11).

Detectors (all permissive licenses; Ultralytics YOLO is AGPL-3.0, which this MIT repo can't take as a dependency):
  OwlDetector    OWLv2 (google/owlv2-base-patch16-ensemble, Apache-2.0) via transformers (Apache-2.0):
                 open vocabulary, any text query ("red backpack", "stop sign"). ~7 s per 832x480 frame on a laptop
                 CPU, fast on a GPU. In our sim the "backpack" is a red cylinder, so OWLv2 fires on "red object",
                 not "backpack" (2026-12-05 test: 0.87 near, 0.70 at 2.8 m, 0.50 half out of view, nothing when out
                 of view); real objects come with NuRec / Blender scenes.
  ColorDetector  sim-only stand-in for fast development: the largest blob of one flat sim color. It is NOT object
                 understanding; results with it are labeled as such.

locate() turns a box into a floor point with ground-plane geometry: the object stands on the floor, so the bottom
edge of its box is where it touches the floor, and a level pinhole camera at a known height sees a floor point at
depth f * height / (pixels below the horizon). No map, no depth sensor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sandbox.env.camera import CameraParams
from sandbox.env.room import COLORS
from sandbox.env.car import IH, IX, IY


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels
    score: float
    label: str = ""


class OwlDetector:
    def __init__(self, model: str = "google/owlv2-base-patch16-ensemble", threshold: float = 0.3, device=None):
        import torch
        from transformers import pipeline

        dev = device if device is not None else (0 if torch.cuda.is_available() else -1)
        self.pipe = pipeline("zero-shot-object-detection", model=model, device=dev)
        self.threshold = threshold

    def __call__(self, image: np.ndarray, query: str) -> list[Detection]:
        from PIL import Image

        out = self.pipe(Image.fromarray(np.asarray(image)), candidate_labels=[query], threshold=self.threshold)
        dets = [Detection((o["box"]["xmin"], o["box"]["ymin"], o["box"]["xmax"], o["box"]["ymax"]), float(o["score"]),
                          o["label"]) for o in out]
        return sorted(dets, key=lambda d: -d.score)


class ColorDetector:
    """Sim-only stand-in: largest connected blob of pixels whose hue matches a flat sim color (any shading)."""

    def __init__(self, color: str = "red", min_pixels: int = 40, tol: float = 0.06):
        rgb = np.asarray(COLORS[color], float)
        self.chroma = rgb / max(rgb.sum(), 1.0)
        self.color, self.min_pixels, self.tol = color, min_pixels, tol

    def __call__(self, image: np.ndarray, query: str = "") -> list[Detection]:
        from scipy import ndimage

        named = [c for c in COLORS if c in query.lower().split()]  # "find the blue box" (typed commands)
        rgb = np.asarray(COLORS[named[0]], float) if named else None
        chroma = self.chroma if rgb is None else rgb / rgb.sum()
        img = np.asarray(image, float)
        s = img.sum(-1, keepdims=True)
        mask = (np.abs(img / np.maximum(s, 1.0) - chroma).max(-1) < self.tol) & (s[..., 0] > 60)
        labels, n = ndimage.label(mask)
        if n == 0:
            return []
        sizes = ndimage.sum(mask, labels, range(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if sizes[k - 1] < self.min_pixels:
            return []
        ys, xs = np.nonzero(labels == k)
        return [Detection((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), 1.0, self.color)]


def locate(det: Detection, state, cam: CameraParams, min_below_horizon: float = 2.0) -> np.ndarray | None:
    """Floor point (2,) under the bottom-center of the box, in the frame of `state` (the car's odometry frame).
    None if the box bottom is at/above the horizon (too far to range)."""
    s = state.to_array() if hasattr(state, "to_array") else np.asarray(state, float)
    x0, _, x1, y1 = det.box
    f = cam.focal
    v = y1 - cam.height / 2  # pixels below the horizon
    if v < min_below_horizon:
        return None
    depth = f * cam.mount_height / v  # forward distance from the camera
    right = ((x0 + x1) / 2 - cam.width / 2) * depth / f
    h = s[IH]
    fwd, rgt = np.array([np.cos(h), np.sin(h)]), np.array([np.sin(h), -np.cos(h)])
    cam_xy = np.array([s[IX], s[IY]]) + cam.mount_forward * fwd
    return cam_xy + depth * fwd + right * rgt
