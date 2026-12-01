"""Dream view: what each candidate plan imagined, side by side with the real camera frame.

One row per candidate (best score first): the real frame now, then the imagined frames at a few
times ahead, labeled with the candidate's score and the probe's smallest clearance. The chosen plan's
row is outlined in green. Returned as one RGB image so it can go to Rerun, a PNG, or a GIF.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

CHOSEN = (0, 170, 0)


def dream_mosaic(image: np.ndarray, rollout, score, chosen: int | None = None, times_s=(0.5, 1.0, 1.5, 2.0),
                 thumb=(208, 120), max_rows: int = 8) -> np.ndarray:
    frames = rollout.frames  # (N, K, H, W, 3) at rollout.extras["video_fps"]
    fps = rollout.extras.get("video_fps", 10)
    cols = [min(int(round(t * fps)) - 1, frames.shape[1] - 1) for t in times_s]
    cols = [c for c in cols if c >= 0]
    order = np.argsort(score.total)[:max_rows]
    if chosen is not None and chosen not in order:
        order = np.append(order[:-1], chosen)
    clear = rollout.extras.get("clearance")
    w, h = thumb
    label_h = 14
    canvas = Image.new("RGB", (w * (len(cols) + 1), (h + label_h) * (len(order) + 1)), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.text((4, 2), "real now", fill=(20, 20, 20))
    for j, c in enumerate(cols):
        d.text((w * (j + 1) + 4, 2), f"imagined +{(c + 1) / fps:.1f}s", fill=(20, 20, 20))
    canvas.paste(Image.fromarray(image).resize(thumb), (0, label_h))
    for r, n in enumerate(order, start=1):
        y = (h + label_h) * r
        text = f"#{n}  score {score.total[n]:.0f}"
        if score.collides[n]:
            text += "  COLLIDES"
        if clear is not None:
            text += f"  min clearance {100 * float(np.min(clear[n])):.0f} cm"
        d.text((4, y + 1), text, fill=CHOSEN if n == chosen else (20, 20, 20))
        for j, c in enumerate(cols):
            canvas.paste(Image.fromarray(frames[n, c]).resize(thumb), (w * (j + 1), y + label_h))
        if n == chosen:
            d.rectangle([0, y, canvas.width - 1, y + h + label_h - 1], outline=CHOSEN, width=3)
    return np.asarray(canvas)
