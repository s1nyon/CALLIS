#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${1:-callis-high-alt-sitl}"
ROUTE="${2:-/workspace/catkin_ws/src/callis_uav_survey/config/callis_m400_100m_quick_route.json}"
shift 2 2>/dev/null || true

exec docker exec -it "$CONTAINER_NAME" bash -lc '
  set -euo pipefail
  source /opt/ros/noetic/setup.bash
  source /workspace/catkin_ws/devel/setup.bash
  exec python3 /workspace/catkin_ws/src/callis_uav_survey/scripts/fly_high_alt_corridor.py --route "$@"
' callis-fly "$ROUTE" "$@"
