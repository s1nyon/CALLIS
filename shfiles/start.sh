#!/usr/bin/env bash
set -euo pipefail

# Callis Dual-Profile SITL Router
# Usage:
#   bash shfiles/start.sh profile:=high_alt [high-alt args...]
#   bash shfiles/start.sh profile:=low_alt  [low-alt args...]
# If profile:= is omitted, low-alt specific flags auto-route to low_alt; otherwise defaults to high_alt.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

profile=""
dry_run_route=false
forwarded_args=()

for arg in "$@"; do
  case "$arg" in
    profile:=*)
      profile="${arg#profile:=}"
      ;;
    --dry-run-route)
      dry_run_route=true
      ;;
    *)
      forwarded_args+=("$arg")
      ;;
  esac
done

if [[ -z "$profile" ]]; then
  for arg in "${forwarded_args[@]}"; do
    case "$arg" in
      fast_lio:=*|gnss_fusion:=*|planner:=*|live_semantic_mapping:=*|live_road:=*|active_recon:=*|cruise_altitude:=*|standby_after_recon:=*|web_port:=*|recon_budget_s:=*|ugv_nav:=*|ugv_goal:=*|ugv_static_map:=*|ugv_x:=*|ugv_y:=*|ugv_yaw:=*|ugv_laser:=*)
        profile="low_alt"
        break
        ;;
    esac
  done
fi

profile="${profile:-high_alt}"
profile="${profile//-/_}"

case "$profile" in
  high_alt)
    target="$SCRIPT_DIR/start_high_alt.sh"
    ;;
  low_alt)
    target="$SCRIPT_DIR/start_low_alt.sh"
    ;;
  *)
    printf 'error: unsupported profile %q (expected high_alt or low_alt)\n' "$profile" >&2
    exit 2
    ;;
esac

if [[ "$dry_run_route" == true ]]; then
  printf 'profile=%s target=%s args=%s\n' "$profile" "$target" "${forwarded_args[*]:-}"
  exit 0
fi

exec bash "$target" "${forwarded_args[@]}"
