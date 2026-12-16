"""Photo -> distances with a pretrained depth model instead of one trained here (EXPERIMENTS #25).

Depth Anything V2 (small, Apache-2.0) has seen millions of pictures, so it copes with new places; what one picture can't tell
is the absolute scale. The floor fixes that: the camera's height above it is known, so the depth is stretched until the
visible floor lies that far below the camera. Then real_scans.depth_to_scan makes the same virtual lidar as a depth camera's.

    python -m sandbox.perception.depth_scan --root /usr/xtmp/$USER/egowalk              # error against the depth camera
    python -m sandbox.perception.depth_scan --root ... --write scans_rgb                # every held-out frame
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sandbox.data.egowalk import HELDOUT_DAYS, K, recordings
from sandbox.worldmodel.real_scans import depth_to_scan

MODELS = {"indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
          "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"}


def floor_scale(depth: np.ndarray, pose: np.ndarray, cam_height: float) -> float:
    """Factor that puts the visible floor cam_height below the camera. 1 if no floor is found."""
    v, u = np.mgrid[300:depth.shape[0]:6, 0:depth.shape[1]:6]
    z = depth[300::6, ::6]
    c = np.stack([(u - K[2]) / K[0] * z, (v - K[3]) / K[1] * z, z], -1)
    w = c @ pose[:3, :3].T
    below, far = -w[..., 2], np.hypot(w[..., 0], w[..., 1])
    steep = below / np.maximum(far, 1e-6)                # only rays that look well down
    b = below[(steep > 0.25) & (z > 0.2)]
    if len(b) < 100:
        return 1.0
    # the floor is the flat thing everything else stands on: the densest level among the lowest
    hist, edges = np.histogram(np.log(np.clip(b, 0.2, 6)), bins=60, range=(np.log(0.2), np.log(6)))
    smooth = np.convolve(hist, np.ones(3), "same")
    level = np.exp((edges[:-1] + edges[1:]) / 2)
    ok = np.flatnonzero(smooth > 0.5 * smooth.max())
    return float(np.clip(cam_height / level[ok[-1]], 0.3, 3.0))


class DepthScanner:
    def __init__(self, kind: str = "outdoor", device: str = "cuda"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        name = MODELS.get(kind, kind)
        self.torch, self.device = torch, device
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.net = AutoModelForDepthEstimation.from_pretrained(name).to(device).eval()

    def depth(self, frames: list[np.ndarray]) -> np.ndarray:
        """RGB uint8 pictures -> (n, H, W) metric depth as the model guesses it."""
        t = self.torch
        with t.no_grad(), t.autocast(self.device, enabled=self.device == "cuda"):
            x = self.proc(images=list(frames), return_tensors="pt").to(self.device)
            d = self.net(**x).predicted_depth.float()
        return t.nn.functional.interpolate(d[:, None], frames[0].shape[:2], mode="bilinear")[:, 0].cpu().numpy()

    def scans(self, frames, poses, cam_height: float, fix_scale: bool = True) -> np.ndarray:
        out = []
        for d, T in zip(self.depth(frames), poses):
            out.append(depth_to_scan(d * (floor_scale(d, T, cam_height) if fix_scale else 1.0), T, cam_height))
        return np.stack(out)


def main():
    from sandbox.perception.real_probe import metrics

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["indoor", "outdoor"])
    ap.add_argument("--every", type=int, default=60)
    ap.add_argument("--write", default=None, help="write scans for every held-out frame to <root>/<this>")
    args = ap.parse_args()
    heights = json.loads((args.root / "meta/heights.json").read_text())
    recs = [r for r in recordings(args.root, depth=True) if r.name[:10] in HELDOUT_DAYS]
    if args.write:
        scanner = DepthScanner(args.models[0])
        (args.root / args.write).mkdir(exist_ok=True)
        for r in recs:
            d = dict(np.load(args.root / "scans" / f"{r.name}.npz"))
            P, buf = np.zeros_like(d["ranges"]), []

            def flush():
                P[[k for k, _ in buf]] = scanner.scans([f for _, f in buf], [r.poses[k] for k, _ in buf], heights[r.name])
                buf.clear()

            for k, f in r.frames(0, len(P)):
                if not np.isnan(r.poses[k, 0, 0]):
                    buf.append((k, f))
                if len(buf) == 16:
                    flush()
            if buf:
                flush()
            np.savez_compressed(args.root / args.write / f"{r.name}.npz", **{**d, "ranges": P})
            print(r.name, metrics(P, d["ranges"]), flush=True)
        return
    data = []
    for r in recs:
        Y = np.load(args.root / "scans" / f"{r.name}.npz")["ranges"]
        data += [(r, k, f, Y[k]) for k, f in r.frames(0, len(Y)) if k % args.every == 0 and (Y[k] > 0).mean() > 0.3]
    Y = np.stack([d[3] for d in data])
    print(len(data), "held-out pictures")
    for m in args.models:
        scanner = DepthScanner(m)
        for fix in (False, True):
            P = np.concatenate([scanner.scans([d[2] for d in data[i:i + 16]], [d[0].poses[d[1]] for d in data[i:i + 16]], 1.3, fix)
                                for i in range(0, len(data), 16)])
            print(f"{m}, scale from the floor: {fix}", {k: round(v, 3) for k, v in metrics(P, Y).items()}, flush=True)


if __name__ == "__main__":
    main()
