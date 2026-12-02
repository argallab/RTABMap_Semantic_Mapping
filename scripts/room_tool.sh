#!/usr/bin/env bash
# Room-splitting tool for an agent (see pipelines/room_tool.py), run in the offline_pipeline container.
# Usage: scripts/room_tool.sh MAP COMMAND [args]      e.g.  scripts/room_tool.sh KP_02 show
set -euo pipefail
[ $# -ge 2 ] || { docker exec offline_pipeline bash -c "cd /app && python3 -c 'import pipelines.room_tool as t; print(t.__doc__)'"; exit 1; }
here=$(cd "$(dirname "$0")/.." && pwd)
args=$(printf ' %q' "$@")
exec docker exec -e HOST_ROOT="$here" -e PYTHONWARNINGS=ignore ${ROOMS_POCKETS:+-e ROOMS_POCKETS="$ROOMS_POCKETS"} offline_pipeline bash -c "cd /app && python3 -m pipelines.room_tool${args} 2>&1"
