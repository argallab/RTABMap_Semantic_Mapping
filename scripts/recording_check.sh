#!/usr/bin/env bash
# Pipeline 1, recording check (see pipelines/README.md), run in the offline_pipeline container.
# Usage: scripts/recording_check.sh <db under databases/> [--run <map build>]
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: $0 <db, e.g. KP/mapping/02/KP_02.db> [--run <map build>]" >&2; exit 1; }
args=$(printf ' %q' "$@")
exec docker exec offline_pipeline bash -c "source /opt/ros/humble/setup.bash && cd /app && python3 -m pipelines.recording_check${args}"
