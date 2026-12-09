#!/usr/bin/env bash
set -euo pipefail

printf 'Stopping Callis v2.0 SITL containers...\n'
if command -v docker >/dev/null 2>&1; then
  while IFS= read -r cname; do
    [[ -n "$cname" ]] || continue
    printf '  - Stopping container: %s\n' "$cname"
    docker stop --time 8 "$cname" >/dev/null 2>&1 || true
  done < <(docker ps --format '{{.Names}}' 2>/dev/null | grep -E '^callis-' || true)
fi

host_pattern="[u]gv_nav_node.py|[u]av_scout_executor.py|[l]ive_semantic_fusion.py|[l]ive_semantic_segmentation.py|[l]ive_ugv_segformer.py|[l]ive_nadir_road.py|[s]am_road_demo_web.py|[a]ctive_recon_node.py"
if pgrep -f "$host_pattern" >/dev/null 2>&1; then
  printf '  - Stopping host low-alt ROS nodes...\n'
  pkill -TERM -f "$host_pattern" 2>/dev/null || true
  for _ in $(seq 1 15); do
    pgrep -f "$host_pattern" >/dev/null 2>&1 || break
    sleep 0.2
  done
  pkill -KILL -f "$host_pattern" 2>/dev/null || true
fi
printf 'Stopped.\n'
