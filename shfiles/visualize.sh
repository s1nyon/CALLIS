#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
default_run="$repo_root/artifacts/sitl/callis_low_altitude_7m_loop_20261126_115038"
view="geometry"
map_mode="live"
bag="$default_run/flight.bag"
geometry_ply=""
semantic_ply=""
semantic_scheme="auto"
replay_rate="2.0"
output_dir="${CALLIS_VIZ_OUTPUT_DIR:-$repo_root/artifacts/visualization/$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_visualization_v0_1}"
ros_port="${CALLIS_VIZ_ROS_PORT:-11312}"

usage() {
  cat <<'EOF'
Usage: bash shfiles/visualize.sh [options]

Options:
  --view geometry|semantic|top   RViz view to open (default: geometry)
  --map-mode live|final          grow map from scans or load final PLY (default: live)
  --bag PATH                    rosbag to replay
  --geometry-ply PATH           aligned FAST-LIO geometry PLY
  --semantic-ply PATH           offline semantic fusion PLY
  --semantic-scheme NAME        auto|legacy_binary|callis_semantic_classes_v1 (default: auto)
  --rate N                      rosbag replay rate (default: 2.0)
  --output-dir PATH             run record directory under artifacts/visualization
  --help                        show this help

The default bag is the existing 7 m loop experiment. Live mode accumulates
/cloud_registered scans; final mode loads the saved geometry PLY. Playback uses
an isolated ROS master on port 11312 (override with CALLIS_VIZ_ROS_PORT).
EOF
}

while (($#)); do
  case "$1" in
    --view) view="$2"; shift 2 ;;
    --map-mode) map_mode="$2"; shift 2 ;;
    --bag) bag="$2"; shift 2 ;;
    --geometry-ply) geometry_ply="$2"; shift 2 ;;
    --semantic-ply) semantic_ply="$2"; shift 2 ;;
    --semantic-scheme) semantic_scheme="$2"; shift 2 ;;
    --rate) replay_rate="$2"; shift 2 ;;
    --output-dir) output_dir="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$view" in
  geometry) rviz_config="$repo_root/visualization/rviz/geometry.rviz" ;;
  semantic) rviz_config="$repo_root/visualization/rviz/semantic.rviz" ;;
  top) rviz_config="$repo_root/visualization/rviz/geometry_top_view.rviz" ;;
  *) printf 'Unsupported view: %s\n' "$view" >&2; usage >&2; exit 2 ;;
esac

case "$map_mode" in
  live|final) ;;
  *) printf 'Unsupported map mode: %s\n' "$map_mode" >&2; usage >&2; exit 2 ;;
esac

if [[ -z "$geometry_ply" ]]; then
  geometry_ply="$(dirname -- "$bag")/geometry_export/fast_lio_registered.ply"
fi
if [[ -z "$semantic_ply" ]]; then
  legacy_semantic="$(dirname -- "$bag")/semantic_fusion/default_comparison/fast_lio_estimated_camera.ply"
  multiclass_semantic="$(dirname -- "$bag")/semantic_fusion/unet_v1_3d/semantic_unet_v1.ply"
  if [[ -f "$legacy_semantic" || ! -f "$multiclass_semantic" ]]; then
    semantic_ply="$legacy_semantic"
  else
    semantic_ply="$multiclass_semantic"
  fi
fi
case "$semantic_scheme" in
  auto|legacy_binary|callis_semantic_classes_v1) ;;
  *) printf 'Unsupported semantic scheme: %s\n' "$semantic_scheme" >&2; usage >&2; exit 2 ;;
esac
for path in "$bag" "$rviz_config"; do
  if [[ ! -f "$path" ]]; then
    printf 'Required file does not exist: %s\n' "$path" >&2
    exit 2
  fi
done
if [[ "$map_mode" == final && ! -f "$geometry_ply" ]]; then
  printf 'Final map mode requires a geometry PLY: %s\n' "$geometry_ply" >&2
  exit 2
fi
if [[ "$view" == semantic && ! -f "$semantic_ply" ]]; then
  printf 'Semantic view requires a semantic PLY: %s\n' "$semantic_ply" >&2
  exit 2
fi
if [[ -z "${DISPLAY:-}" ]]; then
  printf 'RViz requires a graphical desktop; DISPLAY is empty.\n' >&2
  exit 2
fi

if [[ -f /opt/ros/noetic/setup.bash ]]; then
  # shellcheck disable=SC1091
  export ROS_DISTRO=noetic
  export ROS_MASTER_URI="http://127.0.0.1:${ros_port}"
  export ROS_IP=127.0.0.1
  source /opt/ros/noetic/setup.bash
else
  printf 'ROS Noetic is not installed at /opt/ros/noetic.\n' >&2
  exit 2
fi
export QT_X11_NO_MITSHM=1
export DISABLE_ROS1_EOL_WARNINGS=1
export ROS_MASTER_URI="http://127.0.0.1:${ros_port}"
export ROS_IP=127.0.0.1

mkdir -p "$output_dir/configuration" "$output_dir/logs" "$output_dir/screenshots"
cp "$repo_root/visualization/config/visualization.yaml" "$output_dir/configuration/"
cp "$repo_root/visualization/rviz/geometry.rviz" \
   "$repo_root/visualization/rviz/semantic.rviz" \
   "$repo_root/visualization/rviz/geometry_top_view.rviz" \
   "$output_dir/configuration/"
cp "$rviz_config" "$output_dir/configuration/active_view.rviz"

core_pid=""
server_pid=""
rviz_pid=""
bag_pid=""
core_log="$output_dir/logs/roscore_${view}.log"
server_log="$output_dir/logs/map_server_${view}.log"
rviz_log="$output_dir/logs/rviz_${view}.log"
bag_log="$output_dir/logs/rosbag_play_${view}.log"
metadata_file="$output_dir/logs/replay_metadata_${view}.txt"

cleanup() {
  set +e
  [[ -z "$bag_pid" ]] || kill -INT "$bag_pid" 2>/dev/null
  [[ -z "$rviz_pid" ]] || kill -TERM "$rviz_pid" 2>/dev/null
  [[ -z "$server_pid" ]] || kill -INT "$server_pid" 2>/dev/null
  [[ -z "$core_pid" ]] || kill -INT "$core_pid" 2>/dev/null
  [[ -z "$bag_pid" ]] || wait "$bag_pid" 2>/dev/null
  [[ -z "$rviz_pid" ]] || wait "$rviz_pid" 2>/dev/null
  [[ -z "$server_pid" ]] || wait "$server_pid" 2>/dev/null
  [[ -z "$core_pid" ]] || wait "$core_pid" 2>/dev/null
}
trap cleanup EXIT INT TERM

if ! rosparam list >/dev/null 2>&1; then
  roscore -p "$ros_port" >"$core_log" 2>&1 &
  core_pid=$!
  for _ in $(seq 1 50); do
    if rosparam list >/dev/null 2>&1; then break; fi
    sleep 0.2
  done
  if ! rosparam list >/dev/null 2>&1; then
    printf 'Could not start isolated ROS master on port %s.\n' "$ros_port" >&2
    exit 1
  fi
fi

rosparam set /use_sim_time true
rosparam load "$repo_root/visualization/config/visualization.yaml" /callis_visualization
python3 "$repo_root/visualization/scripts/rviz_map_server.py" \
  "_bag:=$bag" "_view:=$view" "_map_mode:=$map_mode" "_geometry_ply:=$geometry_ply" \
  "_semantic_ply:=$semantic_ply" "_semantic_scheme:=$semantic_scheme" >"$server_log" 2>&1 &
server_pid=$!

for _ in $(seq 1 300); do
  if rosparam get /callis_visualization/route_replay_duration_s >/dev/null 2>&1; then break; fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    cat "$server_log" >&2
    exit 1
  fi
  sleep 0.2
done
if ! rosparam get /callis_visualization/route_replay_duration_s >/dev/null 2>&1; then
  printf 'Map server did not finish preparing the replay in time.\n' >&2
  exit 1
fi

route_start="$(rosparam get /callis_visualization/route_replay_start_offset_s)"
route_duration="$(rosparam get /callis_visualization/route_replay_duration_s)"
play_start="$(awk -v start="$route_start" 'BEGIN { printf "%.9f", (start > 0.5 ? start - 0.5 : 0) }')"
play_duration="$(awk -v duration="$route_duration" 'BEGIN { printf "%.9f", duration + 1.0 }')"
printf 'bag=%s\nview=%s\nmap_mode=%s\nsemantic_ply=%s\nsemantic_scheme=%s\nroute_start_offset_s=%s\nroute_duration_s=%s\nplay_start_offset_s=%s\nplay_duration_s=%s\nrate=%s\n' \
  "$bag" "$view" "$map_mode" "$semantic_ply" "$semantic_scheme" "$route_start" "$route_duration" \
  "$play_start" "$play_duration" "$replay_rate" \
  >"$metadata_file"

rviz -d "$rviz_config" >"$rviz_log" 2>&1 &
rviz_pid=$!
sleep 4
if ! kill -0 "$rviz_pid" 2>/dev/null; then
  cat "$rviz_log" >&2
  exit 1
fi

rosbag play --clock --start="$play_start" --duration="$play_duration" \
  --rate="$replay_rate" "$bag" >"$bag_log" 2>&1 &
bag_pid=$!
printf 'Visualization is running. Close RViz or press Ctrl-C to stop.\n'
wait "$rviz_pid"
