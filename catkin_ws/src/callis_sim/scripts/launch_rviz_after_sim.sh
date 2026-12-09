#!/usr/bin/env bash
set -euo pipefail

# Prevent ROS 1 EOL popup dialog and avoid racing gzclient's OGRE/GLX context
# initialization at t=0 when /use_sim_time is active (which leaves RViz's OGRE
# render windows stuck on a permanent black framebuffer).
export DISABLE_ROS1_EOL_WARNINGS=1

if [[ "$(rosparam get /use_sim_time 2>/dev/null || echo false)" == "true" ]]; then
  # Wait up to 25 s for Gazebo's /clock to actually publish a tick.
  for _ in $(seq 1 25); do
    if timeout 1 rostopic echo -n 1 /clock >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
  # Let gzclient finish creating its OGRE/NVIDIA GLX context and window first.
  sleep 5
fi

exec "$@"
