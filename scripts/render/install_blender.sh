#!/bin/bash
# Install the pinned Blender LTS (portable tarball, checksum-verified) for headless rendering. No root needed.
#   bash scripts/render/install_blender.sh              -> /usr/xtmp/$USER/blender/blender-4.5.17-linux-x64/blender
#   BLENDER_ROOT=~/blender bash scripts/render/install_blender.sh
set -euo pipefail
VERSION="${BLENDER_VERSION:-4.5.17}"          # 4.5 = current LTS (developer.blender.org/docs/release_notes/4.5)
SERIES="${VERSION%.*}"
ROOT="${BLENDER_ROOT:-/usr/xtmp/$USER/blender}"
NAME="blender-$VERSION-linux-x64"
URL="https://download.blender.org/release/Blender$SERIES"
mkdir -p "$ROOT"
cd "$ROOT"
if [ ! -x "$NAME/blender" ]; then
  curl -fL --retry 3 -o "$NAME.tar.xz" "$URL/$NAME.tar.xz"
  curl -fsL -o "blender-$VERSION.sha256" "$URL/blender-$VERSION.sha256"
  grep " $NAME.tar.xz\$" "blender-$VERSION.sha256" | sha256sum -c -
  tar -xf "$NAME.tar.xz"
  rm "$NAME.tar.xz"
fi
"$ROOT/$NAME/blender" -b --version | head -3
echo "BLENDER=$ROOT/$NAME/blender"
