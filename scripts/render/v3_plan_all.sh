#!/bin/bash
# Dataset v3 (EXPERIMENTS #13): plan 100 v2-mix clips in every training room of the manifest and write the render list.
#   bash scripts/render/v3_plan_all.sh outputs/blender_rooms/v3 [python]       (CPU node; ~20 s per room)
# Room k of the manifest's training rooms gets clip seeds 80000 + 1000 k + (0..99). Output per room: <room>/v3/{states,
# poses.npz}; <root>/render_list.txt = "<scene.blend> <poses.npz> <frames dir>" per room for room_render_multi.sbatch.
set -euo pipefail
ROOT="$1"
PY="${2:-python}"
"$PY" - "$ROOT" <<'EOF'
import json, subprocess, sys
from pathlib import Path
root = Path(sys.argv[1])
rooms = [r for r in json.loads((root / "manifest.json").read_text())["rooms"] if r["split"] == "train"]
rooms.sort(key=lambda r: r["clip_seeds"][0])
lines = []
for r in rooms:
    d = Path(r["dir"])
    subprocess.run([sys.executable, "scripts/make_room_clips.py", "plan", "--floorplan", str(d / "camera/floorplan.npz"),
                    "--n", "100", "--base-seed", str(r["clip_seeds"][0]), "--workers", "4", "--out", str(d / "v3")],
                   check=True)
    lines.append(f"{d / 'scene.blend'} {d / 'v3/poses.npz'} {d / 'v3/frames'}")
(root / "render_list.txt").write_text("\n".join(lines) + "\n")
print(f"{len(lines)} rooms -> {root / 'render_list.txt'}")
EOF
