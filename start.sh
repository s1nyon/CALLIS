#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
printf '============================================================\n'
printf '  CALLIS v2.0 Stage H0: M400 High-Altitude Survey Simulation\n'
printf '  - World: callis_high_alt_corridor.world (4.2 km multi-terrain)\n'
printf '  - Sensors: 260m 70deg multi-return LiDAR + 1024x1024@10Hz RGB\n'
printf '             + 200Hz IMU + 10Hz RTK GNSS/Heading\n'
printf '============================================================\n'

exec bash "$REPO_ROOT/shfiles/start.sh" "$@"
