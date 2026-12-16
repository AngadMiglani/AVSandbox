"""EgoWalk (real walking video, MIT licence): where are people near the camera? (EXPERIMENTS #22)

Runs torchvision's COCO person detector once a second over every recording; the result picks training / test windows in
which somebody is close enough to matter (scripts/egowalk_clips.py).
    python scripts/egowalk_people.py --root /usr/xtmp/$USER/egowalk --shard 0/12
"""

import argparse
import json
from pathlib import Path

import numpy as np


class People:
    def __init__(self, score: float = 0.6):
        import torch
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

        self.torch, self.score = torch, score
        self.net = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1).eval().cuda()

    def __call__(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """RGB uint8 frames -> per frame (n, 5) person boxes x0, y0, x1, y1, score."""
        t = self.torch
        with t.no_grad(), t.autocast("cuda"):
            out = self.net([t.from_numpy(np.ascontiguousarray(f)).cuda().permute(2, 0, 1).float() / 255 for f in frames])
        res = []
        for o in out:
            ok = (o["labels"] == 1) & (o["scores"] > self.score)
            res.append(t.cat([o["boxes"][ok], o["scores"][ok, None]], 1).float().cpu().numpy())
        return res


def main():
    import av

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--every", type=int, default=5)
    args = ap.parse_args()
    i, n = map(int, args.shard.split("/"))
    det = People()
    out = args.root / "people"
    out.mkdir(exist_ok=True)
    for f in sorted((args.root / "video/rgb").glob("*__rgb.mp4"))[i::n]:
        name = f.name.replace("__rgb.mp4", "")
        if (out / f"{name}.json").exists():
            continue
        rows, buf, ks = {}, [], []

        def flush():
            for k, b in zip(ks, det(buf)):
                rows[k] = np.round(b, 2).tolist()
            buf.clear(), ks.clear()

        with av.open(str(f)) as c:
            c.streams.video[0].thread_type = "AUTO"
            for k, fr in enumerate(c.decode(video=0)):
                if k % args.every == 0:
                    buf.append(fr.to_ndarray(format="rgb24")), ks.append(k)
                    if len(buf) == 16:
                        flush()
        if buf:
            flush()
        (out / f"{name}.json").write_text(json.dumps(rows))
        print(name, len(rows), "frames,", sum(len(v) > 0 for v in rows.values()), "with people", flush=True)


if __name__ == "__main__":
    main()
