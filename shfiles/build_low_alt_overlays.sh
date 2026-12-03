#!/usr/bin/env bash
set -euo pipefail

# Build CALLIS low-alt catkin workspace + isolated FAST-LIO and SUPER overlays inside Docker.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

BUILD_FAST_LIO=true
BUILD_SUPER=false
BUILD_MAIN=true

for arg in "$@"; do
  case "$arg" in
    --all) BUILD_FAST_LIO=true; BUILD_SUPER=true; BUILD_MAIN=true ;;
    --fast-lio) BUILD_FAST_LIO=true; BUILD_SUPER=false; BUILD_MAIN=false ;;
    --super) BUILD_FAST_LIO=false; BUILD_SUPER=true; BUILD_MAIN=false ;;
    --main) BUILD_FAST_LIO=false; BUILD_SUPER=false; BUILD_MAIN=true ;;
    *) echo "Usage: $0 [--all | --fast-lio | --super | --main]" >&2; exit 2 ;;
  esac
done

docker compose -f "$REPO_ROOT/docker/compose.yaml" run --rm -T dev bash -lc '
  set -euo pipefail
  build_fast_lio="$1"
  build_super="$2"
  build_main="$3"

  source /opt/ros/noetic/setup.bash

  if [[ "$build_main" == "true" ]]; then
    echo "[build] Building main /workspace/catkin_ws..."
    cd /workspace/catkin_ws
    catkin_make -j4
  fi

  if [[ "$build_fast_lio" == "true" ]]; then
    echo "[build] Building isolated /workspace/catkin_ws/.fast_lio (livox_ros_driver msgs + FAST_LIO)..."
    mkdir -p /workspace/catkin_ws/.fast_lio/src
    ln -sfn /workspace/third_party/livox_ros_driver /workspace/catkin_ws/.fast_lio/src/livox_ros_driver
    ln -sfn /workspace/third_party/FAST_LIO /workspace/catkin_ws/.fast_lio/src/FAST_LIO
    cd /workspace/catkin_ws/.fast_lio
    # Generate livox_ros_driver CustomMsg/CustomPoint headers & Python bindings without requiring hardware Livox-SDK
    catkin_make -DCATKIN_WHITELIST_PACKAGES="livox_ros_driver" --make-args livox_ros_driver_generate_messages -j4
    source devel/setup.bash
    catkin_make -DCATKIN_WHITELIST_PACKAGES="fast_lio" -j4
  fi

  if [[ "$build_super" == "true" ]]; then
    echo "[build] Building isolated /workspace/catkin_ws/.super (quadrotor_msgs + rog_map + super_planner)..."
    mkdir -p /workspace/catkin_ws/.super/src
    ln -sfn /workspace/third_party/SUPER/mars_uav_sim/mars_quadrotor_msgs /workspace/catkin_ws/.super/src/mars_quadrotor_msgs
    ln -sfn /workspace/third_party/SUPER/rog_map /workspace/catkin_ws/.super/src/rog_map
    ln -sfn /workspace/third_party/SUPER/super_planner /workspace/catkin_ws/.super/src/super_planner
    cd /workspace/catkin_ws/.super
    catkin_make -j4
  fi
  echo "[build] Done."
' build-overlays "$BUILD_FAST_LIO" "$BUILD_SUPER" "$BUILD_MAIN"
