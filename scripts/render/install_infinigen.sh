#!/bin/bash
# Infinigen (Princeton, BSD-3-Clause) for realistic procedural indoor rooms (EXPERIMENTS #13, docs/RENDER.md).
# Headless Python-module install (bpy from PyPI), pinned; everything under /usr/xtmp/$USER (no root, no Docker).
#   srun -p compsci -c 8 --mem 32G -t 1:00:00 bash scripts/render/install_infinigen.sh
set -euo pipefail
VERSION="${INFINIGEN_VERSION:-1.26.0}"   # the 2.0 line's current release ("1.XX.YY" until 2.0.0 is final)
ROOT="/usr/xtmp/$USER/infinigen"
UV="$HOME/.local/uv-0.11.29/uv"
export UV_PYTHON_INSTALL_DIR="$ROOT/python" UV_CACHE_DIR="/tmp/$USER-uv-infinigen" UV_LINK_MODE=copy
mkdir -p "$ROOT"
"$UV" venv --python 3.11 "$ROOT/venv"
"$UV" pip install --python "$ROOT/venv/bin/python" "infinigen==$VERSION"
"$ROOT/venv/bin/python" -c "import infinigen, bpy; print('INFINIGEN OK', '$VERSION', 'bpy', bpy.app.version_string)"
