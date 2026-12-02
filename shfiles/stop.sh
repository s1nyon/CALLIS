#!/usr/bin/env bash
set -euo pipefail

# One-click stop for Callis SITL containers and host OpenVocab GPU server
containers=(callis-h0-sitl callis-h2-sitl)
stopped=0
for name in "${containers[@]}"; do
  if docker ps -a --format '{{.Names}}' | grep -qx "$name"; then
    docker rm -f "$name" >/dev/null 2>&1 && echo "Stopped container $name"
    stopped=1
  fi
done
if [[ -f /tmp/callis-open-vocab-gpu.pid ]]; then
  pid="$(cat /tmp/callis-open-vocab-gpu.pid 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    echo "Stopped host OpenVocab GPU server (pid=$pid)"
    stopped=1
  fi
  rm -f /tmp/callis-open-vocab-gpu.pid
fi
if (( stopped == 0 )); then
  echo "No running Callis SITL container or GPU server found."
fi
