#!/usr/bin/env bash
set -euo pipefail

# One-click stop for Callis SITL containers (both high_alt and low_alt) and host OpenVocab GPU server
# Usage:
#   bash shfiles/stop.sh              # stop all Callis containers + host GPU server
#   bash shfiles/stop.sh high_alt     # stop only callis-high-alt-sitl
#   bash shfiles/stop.sh low_alt      # stop only callis-low-alt-sitl
#   bash shfiles/stop.sh <container>  # stop a specific container

target="${1:-all}"
case "${target//-/_}" in
  all)
    containers=(callis-high-alt-sitl callis-low-alt-sitl callis-h0-sitl callis-h2-sitl)
    stop_gpu_server=true
    stop_low_alt_host=true
    ;;
  high_alt)
    containers=(callis-high-alt-sitl callis-h0-sitl callis-h2-sitl)
    stop_gpu_server=true
    stop_low_alt_host=false
    ;;
  low_alt)
    containers=(callis-low-alt-sitl)
    stop_gpu_server=false
    stop_low_alt_host=true
    ;;
  *)
    containers=("$target")
    stop_gpu_server=false
    stop_low_alt_host=false
    ;;
esac

stopped=0
for name in "${containers[@]}"; do
  if docker ps -a --format '{{.Names}}' | grep -qx "$name"; then
    docker rm -f "$name" >/dev/null 2>&1 && echo "Stopped container $name"
    stopped=1
  fi
done

if [[ "$stop_gpu_server" == true && -f /tmp/callis-open-vocab-gpu.pid ]]; then
  pid="$(cat /tmp/callis-open-vocab-gpu.pid 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    echo "Stopped host OpenVocab GPU server (pid=$pid)"
    stopped=1
  fi
  rm -f /tmp/callis-open-vocab-gpu.pid
fi

if [[ "$stop_low_alt_host" == true ]]; then
  host_pattern="[u]gv_nav_node.py|[u]av_scout_executor.py|[l]ive_semantic_fusion.py|[l]ive_semantic_segmentation.py|[l]ive_ugv_segformer.py|[l]ive_nadir_road.py|[s]am_road_demo_web.py|[a]ctive_recon_node.py"
  if pgrep -f "$host_pattern" >/dev/null 2>&1; then
    pkill -TERM -f "$host_pattern" 2>/dev/null || true
    for _ in $(seq 1 10); do
      pgrep -f "$host_pattern" >/dev/null 2>&1 || break
      sleep 0.2
    done
    pkill -KILL -f "$host_pattern" 2>/dev/null || true
    echo "Stopped host low-alt ROS nodes"
    stopped=1
  fi
fi

if (( stopped == 0 )); then
  echo "No running Callis SITL container or GPU server found."
fi
