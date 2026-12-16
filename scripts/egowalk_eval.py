"""Does a video model know where real people will walk? (EXPERIMENTS #22)

Held-out EgoWalk recordings, 1.6 s of past video, then the next 4 s imagined along the camera's true path.

  cases    (GPU) windows with a person within 7 m: 29 frames at 5 fps, camera poses, every person's track (detector + depth)
  predict  (GPU) imagine frames 9-28 of every case with a Cosmos checkpoint, from 1, 5 or 9 past frames
  score    (GPU) find the same people in the imagined frames and compare with the real ones

Two measures, both at 0-1, 1-2 and 2-4 s:
  follows  how far along the person's true walk since "now" did the model move them (0 = stood still, 1 = the truth)? The
           share with 0.5-1.5, over people who really moved at least --min-move m. Lost people count as misses.
  error    metres between the imagined and the true position on the ground, where every method still sees the person.
  found    something is marked within 0.3 m of the person's true spot. ghost: something is still marked within 0.3 m of the
           spot they left. These two also work for occupancy forecasts (--occ name=path, up to 2 s); methods that give a
           position mark a person-sized disc there. "real later scan" is the ceiling (somebody else, or a wall, can be at
           the old spot for real). `area` is the floor an occupancy forecast marks beyond what is seen now (m2).
Positions in a picture come from the person's box: direction from its middle, distance from how much its height changed.
Baselines: still (the person stops now), constant velocity (from the depth camera's last second), and the real video through
the same scorer (what the measuring method itself loses).
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from sandbox.data.egowalk import CROP_TOP, HELDOUT_DAYS, K_COSMOS, SCALE, project, recordings, to_cosmos, unproject

NOW, FRAMES, DT = 8, 29, 0.2
TOUCH = 0.55  # m: a person drawn as a 0.25 m disc at the predicted place touches the 0.3 m around the true one
BINS = {"0-1 s": (9, 13), "1-2 s": (14, 18), "2-4 s": (19, 28)}


def box_depth(depth: np.ndarray, box) -> float:
    """Distance (m) of the person in a 832x480 box, from the 960x600 depth frame: the middle of the body."""
    x0, y0, x1, y1 = np.asarray(box[:4]) / SCALE + [0, CROP_TOP, 0, CROP_TOP]
    w, h = x1 - x0, y1 - y0
    p = depth[int(max(y0 + .2 * h, 0)):int(y0 + .6 * h) + 1, int(max(x0 + .3 * w, 0)):int(x0 + .7 * w) + 1]
    p = p[p > 0.2]
    return float(np.percentile(p, 35)) if len(p) > 20 else np.nan


def track(boxes, depths, poses, gate=0.8):
    """Join detections over frames by their position on the ground. -> [(box (T, 4), position (T, 3))], NaN = not seen."""
    T = len(boxes)
    tracks = []
    for k in range(T):
        pts = []
        for b in boxes[k]:
            z = box_depth(depths[k], b)
            if np.isfinite(z) and z < 10:
                pts.append((np.asarray(b[:4]), unproject(poses[k], np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), np.array(z),
                                                         K_COSMOS)))
        free = set(range(len(pts)))
        for t in sorted(tracks, key=lambda t: -t["last"]):
            gap = k - t["last"]
            if gap > 4 or not free:
                continue
            guess = t["pos"][t["last"]] + t["vel"] * gap
            d = {i: np.linalg.norm((pts[i][1] - guess)[:2]) for i in free}
            i = min(d, key=d.get)
            if d[i] < gate + 0.2 * (gap - 1):
                if gap <= 2:
                    t["vel"] = 0.5 * t["vel"] + 0.5 * (pts[i][1] - t["pos"][t["last"]]) / gap
                t["box"][k], t["pos"][k], t["last"] = *pts[i], k
                free.discard(i)
        for i in free:
            t = dict(box=np.full((T, 4), np.nan), pos=np.full((T, 3), np.nan), last=k, vel=np.zeros(3))
            t["box"][k], t["pos"][k] = pts[i]
            tracks.append(t)
    return [(t["box"], t["pos"]) for t in tracks]


def make_cases(args):
    from PIL import Image

    from scripts.egowalk_clips import windows
    from scripts.egowalk_people import People
    from sandbox.dynamics.cosmos_actions import poses_to_av_actions

    det, rng = People(0.5), np.random.default_rng(0)
    args.cases.mkdir(parents=True, exist_ok=True)
    n = 0
    for rec in recordings(args.root, depth=True):
        if rec.name[:10] not in HELDOUT_DAYS:
            continue
        people = json.loads((args.root / "people" / f"{rec.name}.json").read_text())
        starts = windows(rec, people, 95, 10, 0.0, rng)
        starts = [starts[i] for i in np.unique(np.linspace(0, len(starts) - 1, args.per_rec).astype(int))] if starts else []
        for s in starts:
            rgb = np.stack([to_cosmos(f) for _, f in rec.frames(s, s + FRAMES)])
            dep = [f for _, f in rec.frames(s, s + FRAMES, "depth")]
            poses = rec.poses[s:s + FRAMES]
            boxes = [b for i in range(0, FRAMES, 15) for b in det(list(rgb[i:i + 15]))]
            keep = []
            for box, pos in track(boxes, dep, poses):
                seen = np.isfinite(pos[:, 0])
                z = project(poses[NOW], pos[NOW], K_COSMOS)[1] if seen[NOW] else 99
                if seen[NOW] and seen[3:NOW + 1].sum() >= 4 and z < 7 and seen[NOW + 1:].sum() >= 4:
                    keep.append((box, pos))
            if not keep:
                continue
            jpg = []
            for f in rgb:
                b = io.BytesIO()
                Image.fromarray(f).save(b, "JPEG", quality=95)
                jpg.append(np.frombuffer(b.getvalue(), np.uint8))
            np.savez(args.cases / f"case_{rec.name}_{s:06d}.npz", jpg=np.concatenate(jpg), size=[len(j) for j in jpg],
                     poses=poses, action=poses_to_av_actions(poses).astype(np.float32),
                     box=np.stack([b for b, _ in keep]), pos=np.stack([p for _, p in keep]))
            n += 1
        print(rec.name, len(starts), "windows; cases so far", n, flush=True)


def load_case(path):
    from PIL import Image

    d = dict(np.load(path))
    e = np.cumsum(d["size"])
    d["video"] = np.stack([np.asarray(Image.open(io.BytesIO(d["jpg"][b - a:b].tobytes()))) for a, b in zip(d["size"], e)])
    return d


def predict(args):
    from sandbox.dynamics.cosmos import DiffusersBackend

    i, n = map(int, args.shard.split("/"))
    backend = DiffusersBackend(args.model, steps=args.steps)
    backend.fps = 5
    out = args.runs / args.name
    out.mkdir(parents=True, exist_ok=True)
    first = NOW - args.history
    for j, f in enumerate(sorted(args.cases.glob("case_*.npz"))[: args.limit][i::n]):
        to = out / f"{f.stem}.npz"
        if to.exists():
            continue
        d = load_case(f)
        acts = d["action"][first:]
        pad = np.repeat(acts[-1:], (-len(acts)) % 4, 0)                 # the video length must be 4 n + 1
        v = backend.generate(d["video"][first:NOW + 1] if args.history else d["video"][NOW],
                             np.concatenate([acts, pad]), seed=0)[: len(acts) + 1]
        np.savez_compressed(to, video=v[args.history + 1:])             # frames 9-28
        print(f.stem, v.shape, f"{backend.last_seconds:.0f} s", flush=True)


def follow_box(start, boxes, pan, lost_after=4):
    """Follow one person through detections, frame by frame, starting from the last real box. pan: how far (px) a person
    standing still would shift in each frame because the camera moves (its path is given, so every model knows it)."""
    cur, gap, out = np.asarray(start[:4], float), 0, []
    for bs, dx in zip(boxes, pan):
        gap += 1
        cur = cur + [dx, 0, dx, 0]
        best, cost = None, 1e9
        for b in bs:
            h0, h1 = cur[3] - cur[1], b[3] - b[1]
            c = np.hypot((b[0] + b[2] - cur[0] - cur[2]) / 2, (b[1] + b[3] - cur[1] - cur[3]) / 2) / h0 + abs(np.log(h1 / h0))
            if c < cost:
                best, cost = b, c
        if best is not None and gap <= lost_after and cost < 0.45 + 0.15 * (gap - 1):
            cur, gap = np.asarray(best[:4], float), 0
            out.append(cur)
        else:
            out.append(np.full(4, np.nan))
    return np.stack(out)


def ground(box, z_now, h_now, pose):
    """Where a person stands, from their box: distance from how much the box grew. NaN if the box is cut off."""
    out = np.full((len(box), 3), np.nan)
    for k, b in enumerate(box):
        if np.isfinite(b[0]) and b[3] < 472 and b[1] > 4 and b[0] > 4 and b[2] < 828:
            z = z_now * h_now / (b[3] - b[1])
            out[k] = unproject(pose[k], np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), np.array(z), K_COSMOS)
    return out


def occupancy_marks(d, name, forecasters, scans_dir):
    """{forecaster: (T, N, N) bool} for frames 9..18, the scan now (N, N) and its state, from the recording's scans."""
    from scipy import ndimage

    from sandbox.worldmodel.real_scans import SHRINK, sample

    rec, s = name.replace("case_", "").rsplit("_", 1)
    k = int(s) + NOW
    out, areas = {}, {}
    for n, f in forecasters.items():
        z = np.load(scans_dir.parent / ("scans_rgb" if n.endswith("_rgb") else scans_dir.name) / f"{rec}.npz")
        R, S = z["ranges"][k - 4:k + 11] * SHRINK, z["states"][k - 4:k + 11].copy()
        S[:, :2] *= SHRINK
        x, y, now = sample(R, S, 4, f.history)
        if not n.endswith("_rgb"):
            out["real later scan"], areas["real later scan"] = y == 1, np.zeros(len(y))
        occ = f(x) > f.threshold
        near_now = ndimage.binary_dilation(now[0] > 0, iterations=2)
        out[n], areas[n] = occ, (occ & ~near_now & (now[1] > 0)).sum((1, 2)) * (0.05 / SHRINK) ** 2
    return out, areas, S[4]


def marked(occ, state, xy_real, radius=0.3):
    """Is any cell within `radius` (real m) of this real ground position occupied?"""
    from sandbox.perception.surround import to_car
    from sandbox.worldmodel.occupancy import HALF, N, RES
    from sandbox.worldmodel.real_scans import SHRINK

    c = (to_car(np.asarray(xy_real) * SHRINK, state) + HALF) / RES
    r = radius * SHRINK / RES
    if not ((c > 0) & (c < N)).all():
        return np.nan
    i, j = np.mgrid[0:N, 0:N]
    return float(occ[(i + 0.5 - c[0]) ** 2 + (j + 0.5 - c[1]) ** 2 <= r * r].any())


def detect(det, video, cache: Path | None):
    if cache is not None and cache.exists():
        return [np.array(b).reshape(-1, 5) for b in json.loads(cache.read_text())]
    boxes = [b for i in range(0, len(video), 10) for b in det(list(video[i:i + 10]))]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([np.round(b, 2).tolist() for b in boxes]))
    return boxes


def score_case(d, videos, det, occ=None, cache=lambda name: None):
    """-> rows per person: for each source the progress (T,) and ground error (T,) over frames 9..28."""
    poses, fut = d["poses"], slice(NOW + 1, FRAMES)
    boxes = {name: detect(det, v, cache(name)) for name, v in videos.items()}
    rows = []
    for box, pos in zip(d["box"], d["pos"]):
        uv_now, z_now = project(poses[NOW], pos[NOW], K_COSMOS)
        seen = np.isfinite(pos[:NOW + 1, 0]) & (np.arange(NOW + 1) >= 3)
        t = (np.arange(NOW + 1) - NOW)[seen] * DT
        vel = np.polyfit(t, pos[:NOW + 1][seen], 1)[0] if len(t) >= 3 else np.zeros(3)
        vel[2] = 0
        dt = np.arange(1, FRAMES - NOW)[:, None] * DT
        guess = {"still": np.repeat(pos[NOW][None], FRAMES - NOW - 1, 0), "constant velocity": pos[NOW] + vel * dt}
        true = pos[fut][:, :2] - pos[NOW][:2]
        moved = np.linalg.norm(true, axis=1)
        cut = lambda b: (b[..., 0] < 5) | (b[..., 2] > 827) | (b[..., 1] < 5) | (b[..., 3] > 472)  # noqa: E731
        if cut(box[NOW]):
            continue  # half out of the picture: the height of the box says nothing
        moved = np.where(cut(box[fut]), np.nan, moved)
        still = [project(poses[NOW + k], pos[NOW], K_COSMOS) for k in range(FRAMES - NOW)]
        u_still = np.array([uv[0] if z > 0.7 else np.nan for uv, z in still])
        pan = np.nan_to_num(np.clip(np.diff(u_still), -200, 200))
        row = dict(moved=moved, speed=float(np.linalg.norm(vel[:2])), z=float(z_now), h={}, err={})
        guess |= {name: ground(follow_box(box[NOW], b, np.zeros_like(pan) if name == "repeat last frame" else pan),
                               z_now, box[NOW][3] - box[NOW][1], poses[fut]) for name, b in boxes.items()}
        for name, P in guess.items():
            row["h"][name] = ((P - pos[NOW])[:, :2] * true).sum(1) / np.maximum(moved, 1e-6) ** 2
            row["err"][name] = np.linalg.norm((P - pos[fut])[:, :2], axis=1)
        row["found"] = {n: np.where(np.isfinite(moved), np.nan_to_num(e, nan=9.0) < TOUCH, np.nan).astype(float)
                        for n, e in row["err"].items()}
        row["ghost"] = {n: (np.linalg.norm((P - pos[NOW])[:, :2], axis=1) < TOUCH).astype(float) for n, P in guess.items()}
        row["area"] = {}
        if occ is not None:
            for n, o in occ[0].items():
                f, g, a = (np.full(len(moved), np.nan) for _ in range(3))
                a[:len(o)] = occ[1][n]
                for k in range(len(o)):
                    if np.isfinite(moved[k]):
                        f[k], g[k] = marked(o[k], occ[2], pos[NOW + 1 + k][:2]), marked(o[k], occ[2], pos[NOW][:2])
                row["found"][n], row["ghost"][n], row["area"][n] = f, g, a
        rows.append(row)
    return rows


def summarize(cases: dict, min_move: float, rng=None):
    """cases: {case: rows}. Shares and medians over person-frames; intervals resample whole recordings' windows."""
    rng = rng or np.random.default_rng(0)
    cases = {c: r for c, r in cases.items() if r}
    names = sorted(next(iter(cases.values()))[0]["h"])
    keys, out = sorted(cases), {}
    for label, (a, b) in BINS.items():
        sl = slice(a - NOW - 1, b - NOW)
        out[label] = {}
        for n in names:
            fol, err = [], []
            for c in keys:
                f, e = [], []
                for r in cases[c]:
                    moved = r["moved"][sl] >= min_move                # NaN (not seen for real) -> False
                    h = r["h"][n][sl][moved]
                    f += list((h >= 0.5) & (h <= 1.5))
                    allseen = np.all([np.isfinite(r["err"][m][sl]) for m in names], 0)
                    e += list(r["err"][n][sl][allseen])
                fol.append(f), err.append(e)
            boot = []
            for _ in range(1000):
                i = rng.integers(len(keys), size=len(keys))
                x = np.concatenate([fol[j] for j in i])
                boot.append(x.mean() if len(x) else np.nan)
            x, e = np.concatenate(fol), np.concatenate(err)
            out[label][n] = dict(follows=float(x.mean()), ci=np.nanpercentile(boot, [2.5, 97.5]).round(3).tolist(),
                                 n=len(x), error_m=float(np.median(e)) if len(e) else None, n_err=len(e))
    return out


def summarize_marks(cases: dict, min_move: float, rng=None):
    """Shares of person-frames (people who moved >= min_move) found / left as ghosts, and the marked area."""
    rng = rng or np.random.default_rng(0)
    keys = [c for c in sorted(cases) if cases[c]]
    names = sorted(cases[keys[0]][0]["found"])
    out = {}
    for label, (a, b) in list(BINS.items())[:2]:
        sl = slice(a - NOW - 1, b - NOW)
        out[label] = {}
        for n in names:
            r = {}
            for what in ("found", "ghost"):
                per = [np.concatenate([row[what][n][sl][np.nan_to_num(row["moved"][sl]) >= min_move] for row in cases[c]])
                       for c in keys]
                boot = [np.nanmean(np.concatenate([per[j] for j in rng.integers(len(keys), size=len(keys))]))
                        for _ in range(1000)]
                r[what], r[what + "_ci"] = float(np.nanmean(np.concatenate(per))), np.percentile(boot, [2.5, 97.5]).tolist()
            ar = [cases[c][0]["area"][n][sl] for c in keys if n in cases[c][0]["area"]]
            r["area"] = float(np.mean(ar)) if ar else None
            out[label][n] = r
    return out


def score(args):
    from scripts.egowalk_people import People

    from sandbox.worldmodel.occupancy import OccupancyForecaster

    det = People(0.5)
    cases = {}
    forecasters = {n: OccupancyForecaster(p) for n, p in (o.split("=") for o in args.occ)}
    files = sorted(args.cases.glob("case_*.npz"))[: args.limit]
    files = [f for f in files if all((args.runs / r / f"{f.stem}.npz").exists() for r in args.names)]
    for f in files:
        d = load_case(f)
        vids = {"real video": d["video"][NOW + 1:], "repeat last frame": np.repeat(d["video"][NOW:NOW + 1], FRAMES - NOW - 1, 0)}
        vids |= {r: np.load(args.runs / r / f"{f.stem}.npz")["video"] for r in args.names}
        occ = occupancy_marks(d, f.stem, forecasters, args.root / "scans") if forecasters else None
        cases[f.stem] = score_case(d, vids, det, occ, lambda n, f=f: args.runs / "_boxes" / n.replace(" ", "_") / f"{f.stem}.json")
    res = summarize(cases, args.min_move)
    lines = [f"{len(cases)} windows, {sum(map(len, cases.values()))} people, who moved >= {args.min_move} m", "",
             "| | " + " | ".join(f"follows {b} | error {b}" for b in BINS) + " |", "|---" * (1 + 2 * len(BINS)) + "|"]
    for n in sorted(res["0-1 s"], key=lambda n: res["1-2 s"][n]["follows"]):
        cells = []
        for b in BINS:
            r = res[b][n]
            cells.append(f"{r['follows']:.2f} [{r['ci'][0]:.2f}-{r['ci'][1]:.2f}] (n={r['n']}) | " +
                         (f"{r['error_m']:.2f} m" if r["error_m"] is not None else "-"))
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    marks = summarize_marks(cases, args.min_move)
    lines += ["", "| | " + " | ".join(f"found {b} | ghost {b}" for b in marks) + " | extra floor marked |",
              "|---" * (2 + 2 * len(marks)) + "|"]
    for n in sorted(marks["1-2 s"], key=lambda n: marks["1-2 s"][n]["found"]):
        cells = [f"{m[n]['found']:.0%} ({m[n]['found_ci'][0]:.0%}-{m[n]['found_ci'][1]:.0%}) | {m[n]['ghost']:.0%}"
                 for m in marks.values()]
        area = marks["1-2 s"][n]["area"]
        lines.append(f"| {n} | " + " | ".join(cells) + f" | {f'{area:.1f} m2' if area is not None else '-'} |")
    res["marks"] = marks
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    args.out.write_text(json.dumps(res, indent=1))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["cases", "predict", "score"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--cases", type=Path, default=Path("outputs/egowalk/cases"))
    ap.add_argument("--runs", type=Path, default=Path("outputs/egowalk/pred"))
    ap.add_argument("--per-rec", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default="nvidia/Cosmos3-Edge")
    ap.add_argument("--name", default="base_h8")
    ap.add_argument("--history", type=int, default=8)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--occ", nargs="*", default=[], help="name=checkpoint of occupancy forecasters (needs --root). Names ending in _rgb get distances read "
                         "from the pictures alone (real_probe.py scans) instead of the depth camera's")
    ap.add_argument("--min-move", type=float, default=0.4)
    ap.add_argument("--out", type=Path, default=Path("outputs/egowalk/score.json"))
    args = ap.parse_args()
    {"cases": make_cases, "predict": predict, "score": score}[args.what](args)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so that `scripts.` imports work
    main()
