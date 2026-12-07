#!/usr/bin/env bash
set -euo pipefail

# Callis Low-Altitude (4-20 m AGL) SITL Launcher
# Supports: FAST-LIO2 + async GNSS fusion + SUPER 3D avoidance + 0.08 m live semantic mapping + VLM active recon
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

gui=true
rviz=""
gps=true
lidar=true
rgb=true
spawn_ugv=false
ugv_nav=false
ugv_x="6.0"
ugv_y="0.0"
ugv_z="0.05"
ugv_yaw="0.0"
ugv_laser=true
ugv_lidar="3d"
ugv_backend="move_base"
ugv_scout="auto"
ugv_goal=""
ugv_static_map=""
host_network=false
world="callis_small_city.world"
lidar_install=""
rgb_install=""
lidar_samples=""
lidar_range_max=""
uav_x="3.0"
uav_y="0.0"
uav_z="0.15"
cruise_altitude="7.0"
container_name="callis-low-alt-sitl"

fast_lio=""
gnss_fusion=false
planner="direct"
live_semantic_mapping=false
live_road=false
survey_route=""
active_recon=""
recon_budget_s="300"
standby_after_recon=false
web_port="8088"
output_dir=""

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
    gui:=*) set_option gui "${argument#gui:=}" ;;
    rviz:=*) set_option rviz "${argument#rviz:=}" ;;
    gps:=*) set_option gps "${argument#gps:=}" ;;
    lidar:=*) set_option lidar "${argument#lidar:=}" ;;
    rgb:=*) set_option rgb "${argument#rgb:=}" ;;
    spawn_ugv:=*) set_option spawn_ugv "${argument#spawn_ugv:=}" ;;
    ugv_nav:=*) set_option ugv_nav "${argument#ugv_nav:=}" ;;
    ugv_x:=*) ugv_x="${argument#ugv_x:=}" ;;
    ugv_y:=*) ugv_y="${argument#ugv_y:=}" ;;
    ugv_z:=*) ugv_z="${argument#ugv_z:=}" ;;
    ugv_yaw:=*) ugv_yaw="${argument#ugv_yaw:=}" ;;
    ugv_laser:=*) set_option ugv_laser "${argument#ugv_laser:=}" ;;
    ugv_lidar:=*) ugv_lidar="${argument#ugv_lidar:=}" ;;
    ugv_backend:=*) ugv_backend="${argument#ugv_backend:=}" ;;
    ugv_scout:=*) ugv_scout="${argument#ugv_scout:=}" ;;
    ugv_goal:=*) ugv_goal="${argument#ugv_goal:=}" ;;
    ugv_static_map:=*) ugv_static_map="${argument#ugv_static_map:=}" ;;
    host_network:=*) set_option host_network "${argument#host_network:=}" ;;
    world:=*) world="${argument#world:=}" ;;
    lidar_install:=*) lidar_install="${argument#lidar_install:=}" ;;
    rgb_install:=*) rgb_install="${argument#rgb_install:=}" ;;
    lidar_samples:=*) lidar_samples="${argument#lidar_samples:=}" ;;
    lidar_range_max:=*) lidar_range_max="${argument#lidar_range_max:=}" ;;
    uav_x:=*) uav_x="${argument#uav_x:=}" ;;
    uav_y:=*) uav_y="${argument#uav_y:=}" ;;
    uav_z:=*) uav_z="${argument#uav_z:=}" ;;
    cruise_altitude:=*) cruise_altitude="${argument#cruise_altitude:=}" ;;
    container_name:=*) container_name="${argument#container_name:=}" ;;
    fast_lio:=*) set_option fast_lio "${argument#fast_lio:=}" ;;
    gnss_fusion:=*) set_option gnss_fusion "${argument#gnss_fusion:=}" ;;
    planner:=*) planner="${argument#planner:=}" ;;
    live_semantic_mapping:=*) set_option live_semantic_mapping "${argument#live_semantic_mapping:=}" ;;
    live_road:=*) set_option live_road "${argument#live_road:=}" ;;
    survey_route:=*) survey_route="${argument#survey_route:=}" ;;
    active_recon:=*) active_recon="${argument#active_recon:=}" ;;
    recon_budget_s:=*) recon_budget_s="${argument#recon_budget_s:=}" ;;
    standby_after_recon:=*) set_option standby_after_recon "${argument#standby_after_recon:=}" ;;
    web_port:=*) web_port="${argument#web_port:=}" ;;
    output_dir:=*) output_dir="${argument#output_dir:=}" ;;
    *) printf 'error: unsupported argument %q\n' "$argument" >&2; exit 2 ;;
  esac
done

case "$planner" in
  direct|super) ;;
  *) printf 'error: planner must be direct or super, got %q\n' "$planner" >&2; exit 2 ;;
esac

case "$ugv_lidar" in
  2d|3d) ;;
  *) printf 'error: ugv_lidar must be 2d or 3d, got %q\n' "$ugv_lidar" >&2; exit 2 ;;
esac

case "$ugv_backend" in
  move_base|legacy) ;;
  *) printf 'error: ugv_backend must be move_base or legacy, got %q\n' "$ugv_backend" >&2; exit 2 ;;
esac

case "$ugv_scout" in
  auto|true|false) ;;
  *) printf 'error: ugv_scout must be auto, true, or false, got %q\n' "$ugv_scout" >&2; exit 2 ;;
esac

if [[ "$ugv_scout" == "auto" ]]; then
  if [[ "$live_semantic_mapping" == true && "$ugv_nav" == true && -z "$survey_route" && -z "$active_recon" ]]; then
    ugv_scout=true
  else
    ugv_scout=false
  fi
fi

if [[ "$ugv_scout" == true ]]; then
  live_semantic_mapping=true
  gnss_fusion=true
  planner="super"
  ugv_nav=true
  spawn_ugv=true
fi

if [[ -n "$active_recon" ]]; then
  case "$active_recon" in
    vlm|llm|greedy) ;;
    *) printf 'error: active_recon must be vlm, llm, or greedy, got %q\n' "$active_recon" >&2; exit 2 ;;
  esac
  live_semantic_mapping=true
  planner="super"
fi

if [[ -z "$fast_lio" ]]; then
  if [[ "$live_semantic_mapping" == true || "$gnss_fusion" == true || "$planner" == "super" ]]; then
    fast_lio=true
  else
    fast_lio=false
  fi
fi

if [[ "$ugv_nav" == true ]]; then
  spawn_ugv=true
fi

if [[ "$live_semantic_mapping" == true || "$live_road" == true || -n "$active_recon" || "$ugv_nav" == true ]]; then
  host_network=true
fi

if [[ -z "$rviz" ]]; then
  rviz="$gui"
fi

case "$world" in
  /*) world_container="$world" ;;
  *) world_container="/workspace/catkin_ws/src/callis_sim/worlds/$world" ;;
esac

survey_route_container=""
if [[ -n "$survey_route" ]]; then
  case "$survey_route" in
    /workspace/*) survey_route_container="$survey_route" ;;
    /*) survey_route_container="$survey_route" ;;
    *) survey_route_container="/workspace/$survey_route" ;;
  esac
fi

sensor_frames="$(python3 - "$REPO_ROOT/catkin_ws/src/callis_sim/config/sensor_frames_low_alt.json" "$lidar_install" "$rgb_install" <<'PY'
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

values = (
    sel_lidar["xyz"]
    + sel_lidar["rpy"]
    + sel_rgb["xyz"]
    + sel_rgb["rpy"]
    + sel_rgb["optical_quaternion_xyzw"]
)
print(l_name, r_name, *values)
PY
)"
read -r lidar_install rgb_install \
  lidar_x lidar_y lidar_z lidar_roll lidar_pitch lidar_yaw \
  rgb_x rgb_y rgb_z rgb_roll rgb_pitch rgb_yaw \
  rgb_qx rgb_qy rgb_qz rgb_qw <<< "$sensor_frames"

if [[ -z "${XAUTHORITY:-}" ]]; then
  if [[ -r "/run/user/$(id -u)/gdm/Xauthority" ]]; then
    export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
  elif [[ -r "$HOME/.Xauthority" ]]; then
    export XAUTHORITY="$HOME/.Xauthority"
  fi
fi

mkdir -p "$REPO_ROOT/maps/.gazebo_cache"
docker rm -f "$container_name" >/dev/null 2>&1 || true

HOST_RUN_DIR="$(mktemp -d /tmp/callis-low-alt-host.XXXXXX)"
HOST_PIDS=()
cleanup_host() {
  for pid in "${HOST_PIDS[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for _ in $(seq 1 25); do
    alive=0
    for pid in "${HOST_PIDS[@]:-}"; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        alive=1
      fi
    done
    [[ "$alive" -eq 0 ]] && break
    sleep 1
  done
  for pid in "${HOST_PIDS[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      pkill -KILL -P "$pid" 2>/dev/null || true
      kill -KILL "$pid" 2>/dev/null || true
    fi
  done
  rm -rf "$HOST_RUN_DIR"
}
trap cleanup_host EXIT INT TERM

# Launch host-side GPU semantic segmentation / live 3D fusion / VLM active recon / UGV semantic nav when requested
if [[ "$live_semantic_mapping" == true || "$live_road" == true || -n "$active_recon" || "$ugv_nav" == true ]]; then
  HOST_PY_EXTRA="$HOME/.local/share/callis/road-python-cu121:$HOME/.local/share/callis/open-vocab-deps:$HOME/.local/share/callis/sam-road-deps:$HOME/.local/share/callis/road-python"
  (
    set +u
    source /opt/ros/noetic/setup.bash
    set -u
    export ROS_MASTER_URI="http://127.0.0.1:11311"
    export ROS_IP="127.0.0.1"
    export PYTHONPATH="${HOST_PY_EXTRA}:${PYTHONPATH:-}"

    # Wait for ROS master and target stream
    for _ in $(seq 1 120); do
      if [[ "$live_semantic_mapping" == true || "$live_road" == true || -n "$active_recon" ]]; then
        if rostopic list 2>/dev/null | grep -q "/uav/rgb/image_raw"; then
          break
        fi
      else
        if rostopic list 2>/dev/null | grep -q "/callis/ugv/pose"; then
          break
        fi
      fi
      sleep 1
    done

    if [[ "$live_road" == true ]]; then
      echo "[callis-start] Starting host live_nadir_road.py..."
      python3 "$REPO_ROOT/catkin_ws/src/callis_road_segmentation/scripts/live_nadir_road.py" \
        --no-window >"$HOST_RUN_DIR/live_road.log" 2>&1 &
    fi

    if [[ "$live_semantic_mapping" == true ]]; then
      seg_cfg="${CALLIS_LOW_ALT_SEG_CONFIG:-$REPO_ROOT/catkin_ws/src/callis_road_segmentation/config/semantic_low_alt_convnext_v3.json}"
      echo "[callis-start] Starting host ConvNeXt-CLIP FPN v3 segmentation (CUDA, cfg=$(basename "$seg_cfg"))..."
      python3 "$REPO_ROOT/catkin_ws/src/callis_road_segmentation/scripts/live_semantic_segmentation.py" \
        --model-config "$seg_cfg" \
        --device auto --threads 4 --publish-road-mask \
        >"$HOST_RUN_DIR/segmentation.log" 2>&1 &

      fusion_args=(
        --sensor-frames "$REPO_ROOT/catkin_ws/src/callis_sim/config/sensor_frames_low_alt.json"
        --lidar-install "$lidar_install"
        --rgb-install "$rgb_install"
        --voxel-m 0.05
        --scan-min-range-m 0.8
        --scan-max-range-m 23.0
        --camera-max-depth-m 22.0
        --zbuf-dilate-px 1
        --boundary-erode-px 1
        --weight-ref-range-m 12.0
        --fusion-rate-hz 6.0
        --publish-rate-hz 1.0
        --denoise-isolated
        --height-prior
        --filter-isolated-geometry
        --isolated-min-neighbors 2
        --isolated-coarse-scale 3
        --smooth-semantic-passes 1
        --max-write-angular-vel-rad-s 0.75
        --max-write-tilt-deg 18.0
        --ready-file "$HOST_RUN_DIR/fusion-ready"
      )
      if [[ "$gnss_fusion" == true ]]; then
        fusion_args+=(--gnss-fusion)
      fi
      if [[ -n "$output_dir" ]]; then
        mkdir -p "$output_dir"
        fusion_args+=(--save-final-npz "$output_dir/final_semantic_map.npz")
      fi
      echo "[callis-start] Starting host live_semantic_fusion.py (0.05 m, 6 Hz, gnss_fusion=${gnss_fusion})..."
      python3 "$REPO_ROOT/catkin_ws/src/callis_semantic_fusion_3d/scripts/live_semantic_fusion.py" \
        "${fusion_args[@]}" >"$HOST_RUN_DIR/fusion.log" 2>&1 &
    fi

    if [[ -n "$active_recon" ]]; then
      # If a survey route is also running, wait for its marker file before handing off to active recon
      if [[ -n "$survey_route" ]]; then
        echo "[callis-start] Waiting for survey route handoff before starting active_recon (${active_recon})..."
        while [[ ! -f "$HOST_RUN_DIR/survey-done" ]]; do
          sleep 1
        done
      fi
      recon_args=(
        --mode "$active_recon"
        --budget-s "$recon_budget_s"
        --web-port "$web_port"
      )
      if [[ "$standby_after_recon" == true ]]; then
        recon_args+=(--standby-after-recon --keep-web-alive)
      fi
      if [[ -n "$output_dir" ]]; then
        mkdir -p "$output_dir"
        recon_args+=(--output-dir "$output_dir")
      fi
      echo "[callis-start] Starting host active_recon_node.py (mode=${active_recon}, budget=${recon_budget_s}s, web=http://127.0.0.1:${web_port})..."
      python3 "$REPO_ROOT/catkin_ws/src/callis_active_recon/scripts/active_recon_node.py" \
        "${recon_args[@]}" >"$HOST_RUN_DIR/active_recon.log" 2>&1 &
    fi

    if [[ "$ugv_nav" == true ]]; then
      ugv_args=(
        --config "$REPO_ROOT/catkin_ws/src/callis_ugv_nav/config/ugv_nav.yaml"
        --backend "$ugv_backend"
      )
      if [[ -n "$ugv_static_map" ]]; then
        if [[ "$ugv_static_map" = /* ]]; then
          ugv_args+=(--static-map-npz "$ugv_static_map")
        else
          ugv_args+=(--static-map-npz "$REPO_ROOT/$ugv_static_map")
        fi
      fi
      if [[ -n "$ugv_goal" ]]; then
        ugv_args+=("--goal=$ugv_goal")
      fi
      if [[ -n "$active_recon" || "$ugv_scout" == true ]]; then
        ugv_args+=(--enable-uav-scout)
      fi
      ugv_log="$HOST_RUN_DIR/ugv_nav.log"
      if [[ -n "$output_dir" ]]; then
        mkdir -p "$output_dir"
        ugv_args+=(--output-dir "$output_dir")
        ugv_log="$output_dir/ugv_nav.log"
      fi
      echo "[callis-start] Starting host ugv_nav_node.py (backend=${ugv_backend}, ugv_scout=${ugv_scout}, goal=${ugv_goal:-none}, static_map=${ugv_static_map:-live})..."
      python3 -u "$REPO_ROOT/catkin_ws/src/callis_ugv_nav/scripts/ugv_nav_node.py" \
        "${ugv_args[@]}" >"$ugv_log" 2>&1 &
    fi

    if [[ "$ugv_scout" == true && -z "$active_recon" ]]; then
      scout_log="$HOST_RUN_DIR/uav_scout_executor.log"
      if [[ -n "$output_dir" ]]; then
        mkdir -p "$output_dir"
        scout_log="$output_dir/uav_scout_executor.log"
      fi
      echo "[callis-start] Starting host uav_scout_executor.py (demand-driven leapfrog scout, alt=${cruise_altitude}m)..."
      python3 -u "$REPO_ROOT/catkin_ws/src/callis_ugv_nav/scripts/uav_scout_executor.py" \
        --altitude "$cruise_altitude" >"$scout_log" 2>&1 &
    fi
    wait
  ) &
  HOST_PIDS+=($!)
fi

compose_files=(-f "$REPO_ROOT/docker/compose.yaml")
run_options=(--name "$container_name")
if [[ "$host_network" == true ]]; then
  compose_files+=(-f "$REPO_ROOT/docker/compose.host-ros.yaml")
fi
if [[ "$gui" == false ]]; then
  run_options+=(-T --interactive=false)
fi

docker compose "${compose_files[@]}" \
  run --rm "${run_options[@]}" \
  -v "$HOST_RUN_DIR:/tmp/callis-host-sync" \
  dev \
  bash -lc '
    set -euo pipefail
    gui="$1" rviz="$2" gps="$3" lidar="$4" rgb="$5" spawn_ugv="$6"
    world_name="$7" lidar_install="$8" rgb_install="$9"
    uav_x="${10}" uav_y="${11}" uav_z="${12}"
    lidar_x="${13}" lidar_y="${14}" lidar_z="${15}"
    lidar_roll="${16}" lidar_pitch="${17}" lidar_yaw="${18}"
    rgb_x="${19}" rgb_y="${20}" rgb_z="${21}"
    rgb_roll="${22}" rgb_pitch="${23}" rgb_yaw="${24}"
    rgb_qx="${25}" rgb_qy="${26}" rgb_qz="${27}" rgb_qw="${28}"
    lidar_samples="${29}" lidar_range_max="${30}"
    fast_lio="${31}" gnss_fusion="${32}" planner="${33}"
    cruise_altitude="${34}" survey_route="${35}" active_recon="${36}"
    ugv_x="${37}" ugv_y="${38}" ugv_z="${39}" ugv_yaw="${40}" ugv_laser="${41}"
    ugv_lidar="${42}" ugv_move_base="${43}"

    mkdir -p "$ROS_LOG_DIR"
    cd /workspace/catkin_ws
    if [[ ! -f devel/setup.bash || ! -f devel/lib/liblivox_laser_simulation.so ]]; then
      catkin_make -j4
    fi
    source /opt/ros/noetic/setup.bash
    source /workspace/catkin_ws/devel/setup.bash
    if [[ -f /workspace/catkin_ws/.fast_lio/devel/setup.bash ]]; then
      source /workspace/catkin_ws/.fast_lio/devel/setup.bash --extend
    fi
    if [[ -f /workspace/catkin_ws/.super/devel/setup.bash ]]; then
      source /workspace/catkin_ws/.super/devel/setup.bash --extend
    fi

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
    python3 /workspace/catkin_ws/src/callis_sim/scripts/render_callis_sdf.py --profile low_alt "${render_args[@]}"

    if [[ -n "$survey_route" ]]; then
      (
        for _ in $(seq 1 90); do
          if rostopic list 2>/dev/null | grep -q "/mavros/state"; then
            break
          fi
          sleep 1
        done
        if [[ "$planner" == "super" ]]; then
          echo "[callis-start] Starting SUPER waypoint feeder for $survey_route..."
          feeder_args=(--route "$survey_route" --altitude "$cruise_altitude")
          [[ -n "$active_recon" ]] && feeder_args+=(--no-land)
          python3 /workspace/catkin_ws/src/callis_uav_local_planning/scripts/super_waypoint_feeder.py "${feeder_args[@]}"
        else
          echo "[callis-start] Starting direct survey flight for $survey_route..."
          direct_args=(--route-config "$survey_route" --altitude "$cruise_altitude" --no-record)
          [[ "$fast_lio" == "true" ]] && direct_args+=(--wait-lio-stable --lio-warmup-seconds 4)
          python3 /workspace/catkin_ws/src/callis_uav_survey/scripts/collect_mapping_run.py "${direct_args[@]}"
        fi
        touch /tmp/callis-host-sync/survey-done
      ) &
    fi

    if [[ "$spawn_ugv" == "true" && "$ugv_laser" == "true" ]]; then
      if [[ "$ugv_lidar" == "2d" ]]; then
        export HUSKY_LMS1XX_ENABLED=1
        export HUSKY_LMS1XX_TOPIC=front/scan
      else
        export HUSKY_LMS1XX_ENABLED=0
        export HUSKY_URDF_EXTRAS="/workspace/catkin_ws/src/callis_sim/urdf/husky_vlp16_gpu.urdf.xacro"
      fi
    fi

    rviz_config="/workspace/catkin_ws/src/callis_sim/config/callis.rviz"
    if [[ "$spawn_ugv" == "true" || "$fast_lio" == "true" ]]; then
      rviz_config="/workspace/visualization/rviz/live_semantic_mapping.rviz"
    fi

    exec roslaunch callis_sim start_low_alt.launch \
      gui:="$gui" rviz:="$rviz" rviz_config:="$rviz_config" gps:="$gps" lidar:="$lidar" rgb:="$rgb" \
      spawn_ugv:="$spawn_ugv" ugv_x:="$ugv_x" ugv_y:="$ugv_y" ugv_z:="$ugv_z" \
      ugv_yaw:="$ugv_yaw" ugv_laser:="$ugv_laser" ugv_lidar:="$ugv_lidar" \
      ugv_move_base:="$ugv_move_base" world_name:="$world_name" \
      lidar_install:="$lidar_install" rgb_install:="$rgb_install" \
      fast_lio:="$fast_lio" gnss_fusion:="$gnss_fusion" planner:="$planner" \
      cruise_altitude:="$cruise_altitude" sdf:="$run_dir/callis.sdf" \
      uav_x:="$uav_x" uav_y:="$uav_y" uav_z:="$uav_z" \
      lidar_x:="$lidar_x" lidar_y:="$lidar_y" lidar_z:="$lidar_z" \
      lidar_roll:="$lidar_roll" lidar_pitch:="$lidar_pitch" lidar_yaw:="$lidar_yaw" \
      rgb_x:="$rgb_x" rgb_y:="$rgb_y" rgb_z:="$rgb_z" \
      rgb_roll:="$rgb_roll" rgb_pitch:="$rgb_pitch" rgb_yaw:="$rgb_yaw" \
      rgb_qx:="$rgb_qx" rgb_qy:="$rgb_qy" rgb_qz:="$rgb_qz" rgb_qw:="$rgb_qw"
  ' callis-start \
    "$gui" "$rviz" "$gps" "$lidar" "$rgb" "$spawn_ugv" \
    "$world_container" "$lidar_install" "$rgb_install" \
    "$uav_x" "$uav_y" "$uav_z" \
    "$lidar_x" "$lidar_y" "$lidar_z" "$lidar_roll" "$lidar_pitch" "$lidar_yaw" \
    "$rgb_x" "$rgb_y" "$rgb_z" "$rgb_roll" "$rgb_pitch" "$rgb_yaw" \
    "$rgb_qx" "$rgb_qy" "$rgb_qz" "$rgb_qw" \
    "$lidar_samples" "$lidar_range_max" \
    "$fast_lio" "$gnss_fusion" "$planner" \
    "$cruise_altitude" "$survey_route_container" "$active_recon" \
    "$ugv_x" "$ugv_y" "$ugv_z" "$ugv_yaw" "$ugv_laser" \
    "$ugv_lidar" "$( [[ "$ugv_nav" == true && "$ugv_backend" == "move_base" ]] && echo true || echo false )"
