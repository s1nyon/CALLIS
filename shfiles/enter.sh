#!/usr/bin/env bash
set -euo pipefail

mapfile -t CONTAINER_IDS < <(
  docker ps \
    --filter "label=com.docker.compose.project=callis" \
    --filter "label=com.docker.compose.service=dev" \
    --filter "status=running" \
    --format "{{.ID}}"
)

if ((${#CONTAINER_IDS[@]} == 0)); then
  echo "Callis does not running; launch from another terminal temporarily ./shfiles/start.sh" >&2
  exit 1
fi

if ((${#CONTAINER_IDS[@]} > 1)); then
  echo "find another Callis dev container,please close the extra instances first:" >&2
  printf '%s\n' "${CONTAINER_IDS[@]}" >&2
  exit 1
fi

exec docker exec -it "${CONTAINER_IDS[0]}" bash -lc '
  set -e
  source /opt/ros/noetic/setup.bash
  source /workspace/catkin_ws/devel/setup.bash
  source /workspace/px4/Tools/simulation/gazebo-classic/setup_gazebo.bash \
    /workspace/px4 /workspace/px4/build/px4_sitl_default
  export ROS_PACKAGE_PATH="/workspace/px4:/workspace/px4/Tools/simulation/gazebo-classic/sitl_gazebo-classic:${ROS_PACKAGE_PATH}"
  cd /workspace/catkin_ws
  exec bash
'