#!/usr/bin/env bash
set -euo pipefail

# Enter a running Callis SITL container.
# Usage:
#   bash shfiles/enter.sh              # auto-select if exactly 1 Callis container is running
#   bash shfiles/enter.sh high_alt     # enter callis-high-alt-sitl
#   bash shfiles/enter.sh low_alt      # enter callis-low-alt-sitl
#   bash shfiles/enter.sh <name>       # enter a specific container name

requested="${1:-}"
target_container=""

if [[ -n "$requested" ]]; then
  case "${requested//-/_}" in
    high_alt) target_container="callis-high-alt-sitl" ;;
    low_alt)  target_container="callis-low-alt-sitl" ;;
    *)        target_container="$requested" ;;
  esac
  if ! docker ps --format '{{.Names}}' | grep -qx "$target_container"; then
    echo "Container '$target_container' is not running." >&2
    exit 1
  fi
else
  mapfile -t RUNNING < <(
    docker ps --format '{{.Names}}' | grep -E '^callis-(high-alt|low-alt|h0|h2)-sitl$' || true
  )
  if ((${#RUNNING[@]} == 0)); then
    mapfile -t RUNNING < <(
      docker ps \
        --filter "label=com.docker.compose.project=callis" \
        --filter "label=com.docker.compose.service=dev" \
        --filter "status=running" \
        --format "{{.Names}}"
    )
  fi
  if ((${#RUNNING[@]} == 0)); then
    echo "No running Callis container found; start one with ./start.sh profile:=high_alt|low_alt" >&2
    exit 1
  fi
  if ((${#RUNNING[@]} > 1)); then
    echo "Multiple Callis containers are running; specify one (e.g. ./shfiles/enter.sh high_alt or low_alt):" >&2
    printf '  - %s\n' "${RUNNING[@]}" >&2
    exit 1
  fi
  target_container="${RUNNING[0]}"
fi

exec docker exec -it "$target_container" bash -lc '
  set -e
  source /opt/ros/noetic/setup.bash
  export DISABLE_ROS1_EOL_WARNINGS=1
  source /workspace/catkin_ws/devel/setup.bash
  source /workspace/px4/Tools/simulation/gazebo-classic/setup_gazebo.bash \
    /workspace/px4 /workspace/px4/build/px4_sitl_default
  export ROS_PACKAGE_PATH="/workspace/px4:/workspace/px4/Tools/simulation/gazebo-classic/sitl_gazebo-classic:${ROS_PACKAGE_PATH}"
  cd /workspace/catkin_ws
  exec bash
'
