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
printf 'Stopped.\n'
