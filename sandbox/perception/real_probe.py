"""Real dense probe (EXPERIMENTS #25): one ordinary photo of a real place -> 96 distances across it (a virtual lidar).

The sandbox's dense probe has only seen rendered rooms. This one learns from EgoWalk: 65 recordings of malls, streets, parks,
corridors and stations with a depth camera, whose depth gives the answer for free (real_scans.depth_to_scan: the nearest
surface 0.3-1.7 m above the floor, out to 8 m, +-52 deg). A car with plain cameras can then use everything that needs
distances. An ImageNet ResNet-34 looks, a small head reads the columns.

    python -m sandbox.perception.real_probe data  --root /usr/xtmp/$USER/egowalk --workers 32        # pictures + answers
    python -m sandbox.perception.real_probe train --root ... --out outputs/real_probe/v1             # one GPU
    python -m sandbox.perception.real_probe scans --root ... --model outputs/real_probe/v1/real_probe.pt   # all held-out frames
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from sandbox.data.egowalk import HELDOUT_DAYS, Recording, recordings
from sandbox.perception.surround import SCAN_RANGE
from sandbox.worldmodel.real_scans import RAYS, SHRINK

INPUT_HW = (256, 416)
FAR = SCAN_RANGE / SHRINK  # 8 m


def prepare(frame: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(np.asarray(frame)).resize(INPUT_HW[::-1], Image.BILINEAR))


def build_model(pretrained: bool = False):
    import torch
    import torch.nn as nn
    from torchvision.models import ResNet34_Weights, resnet34

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)  # /8: 32 x 52
            self.l3, self.l4 = r.layer3, r.layer4  # /16, /32: 8 x 13
            self.up = nn.Upsample(size=52, mode="linear", align_corners=False)
            self.a, self.b, self.c = nn.Conv1d(128 * 32, 192, 1), nn.Conv1d(256 * 16, 192, 1), nn.Conv1d(512 * 8, 192, 1)
            self.head = nn.Sequential(nn.ReLU(True), nn.Dropout(0.1), nn.Conv1d(576, 256, 5, padding=2), nn.ReLU(True),
                                      nn.Conv1d(256, 256, 5, padding=2), nn.ReLU(True),
                                      nn.Upsample(size=RAYS, mode="linear", align_corners=False),
                                      nn.Conv1d(256, 128, 3, padding=1), nn.ReLU(True), nn.Conv1d(128, 1, 1))
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

        def forward(self, x):
            h2 = self.stem((x - self.mean) / self.std)
            h3 = self.l3(h2)
            h4 = self.l4(h3)
            f = [self.a(h2.flatten(1, 2)), self.up(self.b(h3.flatten(1, 2))), self.up(self.c(h4.flatten(1, 2)))]
            return self.head(torch.cat(f, 1))[:, 0]

    return Net()


def _frames(job):
    root, name, every = job
    Y = np.load(Path(root) / "scans" / f"{name}.npz")["ranges"]
    X, K = [], []
    for k, f in Recording(root, name).frames(0, len(Y)):
        if k % every == 0 and (Y[k] > 0).mean() > 0.3:
            X.append(prepare(f)), K.append(k)
    return (np.stack(X), Y[K]) if X else (np.zeros((0, *INPUT_HW, 3), np.uint8), np.zeros((0, RAYS), np.float32))


def make_data(args):
    for split, every in (("train", 6), ("heldout", 25)):
        names = [r.name for r in recordings(args.root, depth=True) if (r.name[:10] in HELDOUT_DAYS) == (split == "heldout")]
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(_frames, [(str(args.root), n, every) for n in names]))
        out = args.root / "probe_data"
        out.mkdir(exist_ok=True)
        np.save(out / f"X_{split}.npy", np.concatenate([x for x, _ in res]))
        np.save(out / f"Y_{split}.npy", np.concatenate([y for _, y in res]).astype(np.float32))
        print(split, len(names), "recordings,", sum(len(x) for x, _ in res), "pictures", flush=True)


def metrics(P: np.ndarray, Y: np.ndarray) -> dict:
    seen, hit = Y > 0, (Y > 0) & (Y < 0.97 * FAR)
    e, near = np.abs(P - Y), (Y > 0) & (Y < 3)
    return dict(mae_m=float(e[seen].mean()), mae_under_3m=float(e[near].mean()), median_rel=float(np.median(e[hit] / Y[hit])),
                within_25cm_under_3m=float((e[near] < 0.25).mean()),
                missed_under_2m=float((P[(Y > 0) & (Y < 2)] > 3).mean()),
                false_hit_2m=float((P[Y > 4] < 2).mean()))


class RealProbe:
    def __init__(self, path: str | None = None, net=None, device: str | None = None):
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = net if net is not None else build_model().to(self.device)
        if path:
            self.net.load_state_dict(torch.load(path, map_location=self.device))

    def ranges_prepared(self, X, batch: int = 128) -> np.ndarray:
        import torch

        self.net.eval()
        out = []
        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            for i in range(0, len(X), batch):
                x = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).to(self.device).permute(0, 3, 1, 2).float() / 255
                out.append(((self.net(x).float().sigmoid() ** 2) * FAR).cpu().numpy())
        return np.concatenate(out)


def train(args):
    import torch

    d = args.root / "probe_data"
    X, Y, Xv, Yv = (np.load(d / f"{n}.npy") for n in ("X_train", "Y_train", "X_heldout", "Y_heldout"))
    dev = "cuda"
    net = build_model(pretrained=True).to(dev)
    steps = args.epochs * (len(X) // args.batch)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    mean_guess = metrics(np.repeat(np.array([[np.median(y[y > 0]) for y in Y.T]]), len(Yv), 0), Yv)
    print(f"{len(X)} train / {len(Xv)} held-out pictures. Always guessing the typical distance: {mean_guess}", flush=True)
    rng = np.random.default_rng(0)
    args.out.mkdir(parents=True, exist_ok=True)
    for ep in range(args.epochs):
        net.train()
        t0, losses = time.perf_counter(), []
        order = rng.permutation(len(X))[: len(X) // args.batch * args.batch].reshape(-1, args.batch)
        for idx in order:
            x = torch.from_numpy(X[np.sort(idx)]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
            y = torch.from_numpy(Y[np.sort(idx)]).to(dev)
            if rng.random() < 0.5:
                x, y = x.flip(3), y.flip(1)
            b, c = (torch.empty(len(x), 1, 1, 1, device=dev).uniform_(0.7, 1.3) for _ in range(2))
            tint = torch.empty(len(x), 3, 1, 1, device=dev).uniform_(0.9, 1.1)
            m = x.mean((1, 2, 3), keepdim=True)
            x = (((x - m) * c + m) * b * tint + torch.randn_like(x) * 0.01).clamp(0, 1)
            with torch.autocast(dev, dtype=torch.bfloat16):
                z = net(x)
            w = (y > 0).float()
            loss = ((z.float().sigmoid() - (y / FAR).clamp(0, 1).sqrt()).abs() * w).sum() / w.sum()
            opt.zero_grad(), loss.backward(), opt.step(), sched.step()
            losses.append(loss.item())
        m = metrics(RealProbe(net=net, device=dev).ranges_prepared(Xv), Yv)
        print(f"epoch {ep + 1:2d} loss {np.mean(losses):.4f} {time.perf_counter() - t0:.0f}s  " +
              "  ".join(f"{k} {v:.3f}" for k, v in m.items()), flush=True)
        torch.save(net.state_dict(), args.out / "real_probe.pt")
        (args.out / "final.json").write_text(json.dumps(dict(m, typical_guess=mean_guess), indent=1))


def make_scans(args):
    """Distances read from the pictures alone for every held-out frame, in the same files real_scans.py makes."""
    probe, out = RealProbe(args.model), args.root / args.scans_out
    out.mkdir(exist_ok=True)
    for rec in recordings(args.root, depth=True):
        if rec.name[:10] not in HELDOUT_DAYS and not args.all:
            continue
        d = dict(np.load(args.root / "scans" / f"{rec.name}.npz"))
        X, K = [], []
        P = np.zeros_like(d["ranges"])
        for k, f in rec.frames(0, len(P)):
            X.append(prepare(f)), K.append(k)
            if len(X) == 256:
                P[K] = probe.ranges_prepared(np.stack(X))
                X, K = [], []
        if X:
            P[K] = probe.ranges_prepared(np.stack(X))
        np.savez_compressed(out / f"{rec.name}.npz", **{**d, "ranges": P})
        print(rec.name, metrics(P, d["ranges"]), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["data", "train", "scans"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/real_probe/v1"))
    ap.add_argument("--model", default="outputs/real_probe/v1/real_probe.pt")
    ap.add_argument("--scans-out", default="scans_rgb")
    ap.add_argument("--all", action="store_true", help="scans: training recordings too")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    {"data": make_data, "train": train, "scans": make_scans}[args.cmd](args)


if __name__ == "__main__":
    main()
