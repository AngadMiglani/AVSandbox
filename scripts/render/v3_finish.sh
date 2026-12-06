#!/bin/bash
# Dataset v3 (EXPERIMENTS #13), after rendering: pack every training room, make contact sheets, run the unchanged prep
# into one combined ft_data folder, verify it. Deleting frames/ and clips/ is a separate step (v3_cleanup below),
# done only after the sheets have been looked at.
#   bash scripts/render/v3_finish.sh outputs/blender_rooms/v3 /usr/xtmp/$USER/outputs_cosmos/ft_data_v3 [python]
#   ... [python] room:<k>     only training room k (run rooms in parallel: a CPU array, then `verify`)
#   ... [python] verify       combine the per-room reports, spot-check ft_data shapes
#   ... [python] cleanup      delete frames/ and clips/ (only if ft_data holds 100 clips per training room)
set -euo pipefail
ROOT="$1"
FT="$2"
PY="${3:-python}"
MODE="${4:-finish}"
"$PY" - "$ROOT" "$FT" "$MODE" <<'EOF'
import json, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
root, ft, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
rooms = [r for r in json.loads((root / "manifest.json").read_text())["rooms"] if r["split"] == "train"]
sheets = root / "sheets"
sheets.mkdir(exist_ok=True)
if mode == "cleanup":
    n = len(list(ft.glob("clip_*.npz")))
    assert n == 100 * len(rooms), f"{n} clips in {ft}, expected {100 * len(rooms)}: not deleting"
    for r in rooms:
        for sub in ("frames", "clips"):
            p = Path(r["dir"]) / "v3" / sub
            if p.exists():
                shutil.rmtree(p)
                print("deleted", p)
    sys.exit(0)
report = []
todo = rooms if mode == "finish" else [rooms[int(mode.split(":")[1])]] if mode.startswith("room:") else []
for r in todo:
    d = Path(r["dir"]) / "v3"
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "scripts/make_room_clips.py", "pack", "--out", str(d)], check=True,
                   stdout=subprocess.DEVNULL)
    summary = json.loads((d / "summary.json").read_text())
    assert summary["missing_clips"] == 0 and summary["clips"] == 100, (r["id"], summary["clips"], summary["missing_clips"])
    picked = {}
    for f in sorted((d / "states").glob("clip_*.npz")):
        s = np.load(f)
        src = str(s["source"])
        if src in ("crash", "near_miss", "recovery", "look_around") and src not in picked:
            picked[src] = int(s["seed"])
    for src, seed in picked.items():
        clip = d / "clips" / f"clip_{seed:05d}.npz"
        subprocess.run([sys.executable, "scripts/render/room_contact_sheet.py", str(clip), "--floorplan",
                        str(Path(r["dir"]) / "camera" / "floorplan.npz")], check=True, stdout=subprocess.DEVNULL)
        shutil.copy(clip.with_suffix(".sheet.png"), sheets / f"{r['id']}_{src}_{seed}.png")
    subprocess.run([sys.executable, "scripts/cosmos_ft_prepare.py", "--clips", str(d / "clips"), "--out", str(ft)],
                   check=True, stdout=subprocess.DEVNULL)
    report.append(dict(room=r["id"], type=r["type"], free_m2=r["free_m2"], clips=summary["clips"],
                       contact_frac=summary["collision_frac"], mean_speed=summary["mean_speed"],
                       per_source={k: v["collision_frac"] for k, v in summary["per_source"].items()},
                       minutes=round((time.perf_counter() - t0) / 60, 1)))
    (d / "report.json").write_text(json.dumps(report[-1]))
    print(json.dumps(report[-1]), flush=True)
if mode.startswith("room:"):
    sys.exit(0)
report = [json.loads((Path(r["dir"]) / "v3" / "report.json").read_text()) for r in rooms
          if (Path(r["dir"]) / "v3" / "report.json").exists()]
files = sorted(ft.glob("clip_*.npz"))
bad = []
for f in files[:: max(len(files) // 50, 1)]:  # spot-check shapes on every ~50th file
    z = np.load(f)
    if z["video"].shape != (61, 480, 832, 3) or z["video"].dtype != np.uint8 or z["action"].shape != (60, 9):
        bad.append(f.name)
seeds = sorted(int(f.stem.split("_")[1]) for f in files)
(root / "v3_report.json").write_text(json.dumps(dict(rooms=report, ft_data=str(ft), files=len(files),
                                                     seeds=[seeds[0], seeds[-1]] if seeds else None, bad=bad), indent=1))
print(f"{len(files)} files in {ft}, seeds {seeds[0]}..{seeds[-1]}, bad shapes: {bad}")
EOF
