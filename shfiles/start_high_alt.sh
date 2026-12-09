#!/usr/bin/env bash
set -euo pipefail

# Callis v2.0 Stage H0 SITL Launcher (M400-class UAV + 3.3.3.2 high-altitude sensor suite)
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

gui=true
rviz=""
gps=true
lidar=true
rgb=true
spawn_ugv=false
host_network=false
world="callis_high_alt_corridor.world"
lidar_install=""
rgb_install=""
gnss_profile="rtk_fix"
imu_profile="l2_realtime"
uav_x="0.0"
uav_y="0.0"
uav_z="0.35"
lidar_samples=""
lidar_range_max=""
container_name="callis-high-alt-sitl"
mission=""
survey_route=""
survey_speed=""
georef=false
georef_scheme="scheme_a"
open_vocab=false
live_open_vocab=false
open_vocab_map="/workspace/artifacts/sitl/stage_h2_m400_small_city_20261201/open_vocab_3d_sharp/open_vocab_map.npz"

set_option() {
  local key="$1" value="$2"
  case "$value" in
    true|false) ;;
    *) printf 'error: %s must be true or false, got %q\n' "$key" "$value" >&2; exit 2 ;;
  esac
  printf -v "$key" '%s' "$value"
}

for argument in "$@"; do
  case "$argument" in
    mission:=*) mission="${argument#mission:=}" ;;
    gui:=*) set_option gui "${argument#gui:=}" ;;
    rviz:=*) set_option rviz "${argument#rviz:=}" ;;
    gps:=*) set_option gps "${argument#gps:=}" ;;
    lidar:=*) set_option lidar "${argument#lidar:=}" ;;
    rgb:=*) set_option rgb "${argument#rgb:=}" ;;
    spawn_ugv:=*) set_option spawn_ugv "${argument#spawn_ugv:=}" ;;
    host_network:=*) set_option host_network "${argument#host_network:=}" ;;
    world:=*) world="${argument#world:=}" ;;
    lidar_install:=*) lidar_install="${argument#lidar_install:=}" ;;
    rgb_install:=*) rgb_install="${argument#rgb_install:=}" ;;
    gnss_profile:=*) gnss_profile="${argument#gnss_profile:=}" ;;
    imu_profile:=*) imu_profile="${argument#imu_profile:=}" ;;
    uav_x:=*) uav_x="${argument#uav_x:=}" ;;
    uav_y:=*) uav_y="${argument#uav_y:=}" ;;
    uav_z:=*) uav_z="${argument#uav_z:=}" ;;
    lidar_samples:=*) lidar_samples="${argument#lidar_samples:=}" ;;
    lidar_range_max:=*) lidar_range_max="${argument#lidar_range_max:=}" ;;
    container_name:=*) container_name="${argument#container_name:=}" ;;
    survey_route:=*) survey_route="${argument#survey_route:=}" ;;
    survey_speed:=*) survey_speed="${argument#survey_speed:=}" ;;
    georef:=*) set_option georef "${argument#georef:=}" ;;
    georef_scheme:=*) georef_scheme="${argument#georef_scheme:=}" ;;
    open_vocab:=*) set_option open_vocab "${argument#open_vocab:=}" ;;
    live_open_vocab:=*) set_option live_open_vocab "${argument#live_open_vocab:=}" ;;
    open_vocab_map:=*) open_vocab_map="${argument#open_vocab_map:=}" ;;
    *) printf 'error: unsupported argument %q\n' "$argument" >&2; exit 2 ;;
  esac
done

# One-click mission presets
if [[ "$mission" == "small_city" || "$mission" == "small_city_live" ]]; then
  world="callis_small_city.world"
  uav_x="60.0"
  uav_y="0.0"
  uav_z="0.33"
  [[ -z "$lidar_install" ]] && lidar_install="nadir_nonrepetitive"
  [[ -z "$survey_route" ]] && survey_route="catkin_ws/src/callis_uav_survey/config/callis_m400_105m_small_city_route.json"
  [[ -z "$survey_speed" ]] && survey_speed="5.0"
  georef=true
  if [[ "$mission" == "small_city_live" ]]; then
    georef_scheme="scheme_b"
    live_open_vocab=true
  fi
elif [[ "$mission" == "corridor" || "$mission" == "corridor_live" ]]; then
  world="callis_high_alt_corridor.world"
  uav_x="0.0"
  uav_y="0.0"
  uav_z="0.35"
  [[ -z "$survey_route" ]] && survey_route="catkin_ws/src/callis_uav_survey/config/callis_m400_100m_quick_route.json"
  [[ -z "$survey_speed" ]] && survey_speed="12.0"
  georef=true
  if [[ "$mission" == "corridor_live" ]]; then
    georef_scheme="scheme_b"
    live_open_vocab=true
  fi
elif [[ "$mission" == "western_valley" || "$mission" == "western_valley_live" ]]; then
  world="callis_western_valley.world"
  uav_x="0.0"
  uav_y="0.0"
  uav_z="0.35"
  [[ -z "$lidar_install" ]] && lidar_install="nadir_nonrepetitive"
  [[ -z "$survey_route" ]] && survey_route="catkin_ws/src/callis_uav_survey/config/callis_m400_105m_western_valley_route.json"
  [[ -z "$survey_speed" ]] && survey_speed="10.0"
  georef=true
  georef_scheme="scheme_b"
  if [[ "$mission" == "western_valley_live" ]]; then
    live_open_vocab=true
  fi
elif [[ -n "$mission" ]]; then
  printf 'error: unknown mission %q (supported: small_city, small_city_live, corridor, corridor_live, western_valley, western_valley_live)\n' "$mission" >&2
  exit 2
fi

if [[ "$live_open_vocab" == true ]]; then
  georef=true
fi

survey_route_container=""
if [[ -n "$survey_route" ]]; then
  case "$survey_route" in
    /workspace/*) survey_route_container="$survey_route" ;;
    /*) survey_route_container="$survey_route" ;;
    *) survey_route_container="/workspace/$survey_route" ;;
  esac
fi

if [[ -z "$rviz" ]]; then
  rviz="$gui"
fi

case "$world" in
  /*) world_container="$world" ;;
  *) world_container="/workspace/catkin_ws/src/callis_sim/worlds/$world" ;;
esac

sensor_frames="$(python3 - "$REPO_ROOT/catkin_ws/src/callis_sim/config/sensor_frames_high_alt.json" "$lidar_install" "$rgb_install" <<'PY'
import json
import sys

frames = json.load(open(sys.argv[1], encoding="utf-8"))
lidar = frames["lidar"]
l_name = sys.argv[2] or lidar["default_installation"]
if l_name not in lidar["installations"]:
    raise SystemExit(f"unknown lidar_install {l_name!r}; choose from {', '.join(sorted(lidar['installations']))}")
sel_lidar = {**lidar, **lidar["installations"][l_name]}

rgb = frames["rgb"]
r_name = sys.argv[3] or rgb["default_installation"]
if r_name not in rgb["installations"]:
    raise SystemExit(f"unknown rgb_install {r_name!r}; choose from {', '.join(sorted(rgb['installations']))}")
sel_rgb = {**rgb, **rgb["installations"][r_name]}

gnss_xyz = frames["gnss"]["primary_antenna_base_xyz"]
values = (
    sel_lidar["xyz"]
    + sel_lidar["rpy"]
    + sel_rgb["xyz"]
    + sel_rgb["rpy"]
    + sel_rgb["optical_quaternion_xyzw"]
    + gnss_xyz
)
print(l_name, r_name, *values)
PY
)"
read -r lidar_install rgb_install \
  lidar_x lidar_y lidar_z lidar_roll lidar_pitch lidar_yaw \
  rgb_x rgb_y rgb_z rgb_roll rgb_pitch rgb_yaw \
  rgb_qx rgb_qy rgb_qz rgb_qw \
  gnss_x gnss_y gnss_z <<< "$sensor_frames"

# Ensure XAUTHORITY is exported so Gazebo's OGRE camera plugin has valid GLX auth even when gui:=false
if [[ -z "${XAUTHORITY:-}" ]]; then
  if [[ -r "/run/user/$(id -u)/gdm/Xauthority" ]]; then
    export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
  elif [[ -r "$HOME/.Xauthority" ]]; then
    export XAUTHORITY="$HOME/.Xauthority"
  fi
fi

compose_files=(-f "$REPO_ROOT/docker/compose.yaml")
run_options=(--name "$container_name")
if [[ "$host_network" == true ]]; then
  compose_files+=(-f "$REPO_ROOT/docker/compose.host-ros.yaml")
fi
if [[ "$gui" == false ]]; then
  run_options+=(-T --interactive=false)
fi

docker rm -f "$container_name" >/dev/null 2>&1 || true

# Auto-start host RTX 4060 OpenVocabConvNeXtFPN GPU server when live_open_vocab=true
if [[ "$live_open_vocab" == true ]]; then
  host_network=true
  need_server=true
  if health_json="$(curl -sf http://127.0.0.1:18090/health 2>/dev/null)"; then
    if echo "$health_json" | grep -q '"backend": *"convnext_fpn"'; then
      need_server=false
      echo "[callis-start] Reusing running host OpenVocabConvNeXtFPN GPU server."
    else
      echo "[callis-start] Replacing legacy GPU server with OpenVocabConvNeXtFPN..."
      if [[ -f /tmp/callis-open-vocab-gpu.pid ]]; then
        kill "$(cat /tmp/callis-open-vocab-gpu.pid 2>/dev/null || true)" 2>/dev/null || true
        sleep 1
      fi
    fi
  fi
  if [[ "$need_server" == true ]]; then
    echo "[callis-start] Starting host RTX 4060 OpenVocabConvNeXtFPN GPU server..."
    PYTHONPATH="$HOME/.local/share/callis/open-vocab-deps:$HOME/.local/share/callis/road-python-cu121:$HOME/.local/share/callis/sam-road-deps" \
      nohup python3 "$REPO_ROOT/catkin_ws/src/callis_road_segmentation/scripts/open_vocab_gpu_server.py" \
      --backend convnext_fpn \
      --checkpoint "$REPO_ROOT/artifacts/models/road_segmentation/callis_open_vocab_convnext_fpn_105m.pt" \
      --host 127.0.0.1 --port 18090 \
      >/tmp/callis-open-vocab-gpu.log 2>&1 &
    echo $! >/tmp/callis-open-vocab-gpu.pid
    ready=false
    for _ in $(seq 1 45); do
      if curl -sf http://127.0.0.1:18090/health >/dev/null 2>&1; then
        echo "[callis-start] Host OpenVocabConvNeXtFPN GPU server ready!"
        ready=true
        break
      fi
      sleep 1
    done
    if [[ "$ready" != true ]]; then
      echo "[callis-start] ERROR: GPU server failed to start; see /tmp/callis-open-vocab-gpu.log" >&2
      exit 1
    fi
  fi
fi

compose_files=(-f "$REPO_ROOT/docker/compose.yaml")
run_options=(--name "$container_name")
if [[ "$host_network" == true ]]; then
  compose_files+=(-f "$REPO_ROOT/docker/compose.host-ros.yaml")
fi
if [[ "$gui" == false ]]; then
  run_options+=(-T --interactive=false)
fi

exec docker compose "${compose_files[@]}" \
  run --rm "${run_options[@]}" dev \
  bash -lc '
    set -euo pipefail
    gui="$1" rviz="$2" gps="$3" lidar="$4" rgb="$5" spawn_ugv="$6"
    world_name="$7" lidar_install="$8" rgb_install="$9" gnss_profile="${10}"
    uav_x="${11}" uav_y="${12}" uav_z="${13}"
    lidar_x="${14}" lidar_y="${15}" lidar_z="${16}"
    lidar_roll="${17}" lidar_pitch="${18}" lidar_yaw="${19}"
    rgb_x="${20}" rgb_y="${21}" rgb_z="${22}"
    rgb_roll="${23}" rgb_pitch="${24}" rgb_yaw="${25}"
    rgb_qx="${26}" rgb_qy="${27}" rgb_qz="${28}" rgb_qw="${29}"
    gnss_x="${30}" gnss_y="${31}" gnss_z="${32}"
    lidar_samples="${33}" lidar_range_max="${34}" imu_profile="${35}"
    georef="${36}" georef_scheme="${37}" survey_route="${38}" survey_speed="${39}"
    open_vocab="${40}" open_vocab_map="${41}" live_open_vocab="${42}"

    mkdir -p "$ROS_LOG_DIR"
    cd /workspace/catkin_ws
    if [[ ! -f devel/setup.bash || ! -f devel/lib/liblivox_laser_simulation.so || ! -f devel/lib/callis_semantic_fusion_3d/aerial_semantic_fusion_node || ! -f devel/lib/libcallis_rviz_plugins.so ]]; then
      catkin_make -j2 -l2
    fi
    source devel/setup.bash
    export DISABLE_ROS1_EOL_WARNINGS=1

    export GAZEBO_PLUGIN_PATH="${GAZEBO_PLUGIN_PATH:-}"
    export GAZEBO_MODEL_PATH="${GAZEBO_MODEL_PATH:-}"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
    source /workspace/px4/Tools/simulation/gazebo-classic/setup_gazebo.bash \
      /workspace/px4 /workspace/px4/build/px4_sitl_default
    export GAZEBO_PLUGIN_PATH="/workspace/catkin_ws/devel/lib:${GAZEBO_PLUGIN_PATH:-}"
    PX4_GAZEBO_MODEL_PATH="${GAZEBO_MODEL_PATH#:}"
    export GAZEBO_MODEL_PATH="/workspace/catkin_ws/src/callis_sim/models:/workspace/maps/gazebo_models_worlds_collection/models:/workspace/maps/osrf_gazebo_models:${PX4_GAZEBO_MODEL_PATH}"
    export ROS_PACKAGE_PATH="/workspace/px4:/workspace/px4/Tools/simulation/gazebo-classic/sitl_gazebo-classic:${ROS_PACKAGE_PATH}"

    run_dir="$(mktemp -d /tmp/callis-run.XXXXXX)"
    trap '\''rm -rf "$run_dir"'\'' EXIT
    render_args=(
      --output "$run_dir/callis.sdf"
      --gps "$gps" --lidar "$lidar" --rgb "$rgb"
      --lidar-installation "$lidar_install"
      --rgb-installation "$rgb_install"
    )
    [[ -n "$lidar_samples" ]] && render_args+=(--lidar-samples "$lidar_samples")
    [[ -n "$lidar_range_max" ]] && render_args+=(--lidar-range-max "$lidar_range_max")
    python3 /workspace/catkin_ws/src/callis_sim/scripts/render_callis_sdf.py --profile high_alt "${render_args[@]}"

    if [[ "$georef" == "true" || "$open_vocab" == "true" || "$live_open_vocab" == "true" || -n "$survey_route" ]]; then
      (
        for _ in $(seq 1 90); do
          if rostopic list 2>/dev/null | grep -q "/uav/lidar/points"; then
            break
          fi
          sleep 1
        done
        if [[ "$georef" == "true" ]]; then
          echo "[callis-start] Starting callis_aerial_georef (scheme=${georef_scheme})..."
          roslaunch callis_aerial_georef aerial_georef.launch scheme:="$georef_scheme" publish_cloud:=true &
        fi
        if [[ "$live_open_vocab" == "true" ]]; then
          echo "[callis-start] Starting live_open_vocab_seg_node (ConvNeXt-CLIP FPN bridge)..."
          python3 /workspace/catkin_ws/src/callis_road_segmentation/scripts/live_open_vocab_seg_node.py &
          echo "[callis-start] Starting C++17 aerial_semantic_fusion_node (>=10 Hz sliding-window 3D fusion)..."
          roslaunch callis_semantic_fusion_3d aerial_semantic_fusion.launch &
        fi
        if [[ "$open_vocab" == "true" && -f "$open_vocab_map" ]]; then
          echo "[callis-start] Starting open_vocab_query_node on ${open_vocab_map}..."
          python3 /workspace/catkin_ws/src/callis_semantic_fusion_3d/scripts/open_vocab_query_node.py \
            _map_npz:="$open_vocab_map" &
        fi
        if [[ -n "$survey_route" ]]; then
          echo "[callis-start] Waiting for PX4 EKF2 settle before launching survey route..."
          sleep 22
          speed_args=()
          [[ -n "$survey_speed" ]] && speed_args+=(--speed-mps "$survey_speed")
          echo "[callis-start] Launching survey route: $survey_route"
          python3 /workspace/catkin_ws/src/callis_uav_survey/scripts/fly_high_alt_corridor.py \
            --route "$survey_route" --no-land "${speed_args[@]}"
        fi
      ) &
    fi

    exec roslaunch callis_sim start_high_alt.launch \
      gui:="$gui" rviz:="$rviz" gps:="$gps" lidar:="$lidar" rgb:="$rgb" \
      spawn_ugv:="$spawn_ugv" world_name:="$world_name" \
      lidar_install:="$lidar_install" rgb_install:="$rgb_install" \
      gnss_profile:="$gnss_profile" imu_profile:="$imu_profile" sdf:="$run_dir/callis.sdf" \
      uav_x:="$uav_x" uav_y:="$uav_y" uav_z:="$uav_z" \
      lidar_x:="$lidar_x" lidar_y:="$lidar_y" lidar_z:="$lidar_z" \
      lidar_roll:="$lidar_roll" lidar_pitch:="$lidar_pitch" lidar_yaw:="$lidar_yaw" \
      rgb_x:="$rgb_x" rgb_y:="$rgb_y" rgb_z:="$rgb_z" \
      rgb_roll:="$rgb_roll" rgb_pitch:="$rgb_pitch" rgb_yaw:="$rgb_yaw" \
      rgb_qx:="$rgb_qx" rgb_qy:="$rgb_qy" rgb_qz:="$rgb_qz" rgb_qw:="$rgb_qw" \
      gnss_x:="$gnss_x" gnss_y:="$gnss_y" gnss_z:="$gnss_z"
  ' callis-start \
    "$gui" "$rviz" "$gps" "$lidar" "$rgb" "$spawn_ugv" \
    "$world_container" "$lidar_install" "$rgb_install" "$gnss_profile" \
    "$uav_x" "$uav_y" "$uav_z" \
    "$lidar_x" "$lidar_y" "$lidar_z" "$lidar_roll" "$lidar_pitch" "$lidar_yaw" \
    "$rgb_x" "$rgb_y" "$rgb_z" "$rgb_roll" "$rgb_pitch" "$rgb_yaw" \
    "$rgb_qx" "$rgb_qy" "$rgb_qz" "$rgb_qw" \
    "$gnss_x" "$gnss_y" "$gnss_z" \
    "$lidar_samples" "$lidar_range_max" "$imu_profile" \
    "$georef" "$georef_scheme" "$survey_route_container" "$survey_speed" \
    "$open_vocab" "$open_vocab_map" "$live_open_vocab"
