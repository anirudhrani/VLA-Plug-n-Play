#!/usr/bin/env bash
# Download an openpi checkpoint into the local cache (what the panel's Install button runs).
# Usage: scripts/install_openpi_model.sh <checkpoint>     e.g. gs://openpi-assets/checkpoints/pi05_droid
# Uses openpi's own downloader, so the files land exactly where the policy server looks for them
# (<OPENPI_DATA_HOME>/<bucket>/<path>). Already-installed checkpoints are not downloaded again.
set -euo pipefail

CKPT="${1:?usage: install_openpi_model.sh <checkpoint>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENPI="$ROOT/third_party/openpi"

# Same cache resolution as scripts/serve_openpi.sh
if [ -z "${OPENPI_DATA_HOME:-}" ] && [ -f "$ROOT/.env" ]; then
    OPENPI_DATA_HOME="$(sed -n 's/^OPENPI_DATA_HOME=//p' "$ROOT/.env" | tail -1)"
fi
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$HOME/.cache/openpi}"
export GIT_LFS_SKIP_SMUDGE=1
unset PYTHONPATH AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH ROS_PACKAGE_PATH

cd "$OPENPI"
exec uv run --no-sync python - "$CKPT" <<'EOF'
import logging
import signal
import sys

from openpi.shared import download

signal.signal(signal.SIGINT, signal.default_int_handler)   # background-started processes inherit SIGINT ignored
logging.basicConfig(level=logging.INFO, format="%(message)s")
path = download.maybe_download(sys.argv[1])
print(f"installed: {path}", flush=True)
EOF
