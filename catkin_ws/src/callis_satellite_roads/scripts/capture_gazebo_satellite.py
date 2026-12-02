#!/usr/bin/env python3
"""Capture a real top-down quasi-orthographic satellite image from a Gazebo world."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from callis_satellite_roads.imagery import (  # noqa: E402
    build_topdown_camera_geotransform,
    save_satellite_image,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_WORLD = REPO_ROOT / "catkin_ws/src/callis_sim/worlds/callis_small_city.world"
CAMERA_TOPIC = "/callis/satellite_camera/image_raw"


def build_camera_model_xml(
    center_x_m: float,
    center_y_m: float,
    altitude_m: float,
    hfov_rad: float,
    width_px: int,
    height_px: int,
) -> str:
    """Create a static Gazebo nadir camera model oriented +X right (col u), +Y up (-row v)."""
    clip_near = max(10.0, altitude_m * 0.25)
    clip_far = altitude_m + 150.0
    # RPY = (0, +pi/2, +pi/2) maps camera +X -> -Z_world, -Y_cam(right) -> +X_world, -Z_cam(down) -> -Y_world.
    return f"""
    <model name="callis_satellite_camera">
      <static>true</static>
      <pose>{center_x_m:.4f} {center_y_m:.4f} {altitude_m:.4f} 0 1.5707963267948966 1.5707963267948966</pose>
      <link name="camera_link">
        <sensor name="satellite_cam" type="camera">
          <always_on>true</always_on>
          <update_rate>2.0</update_rate>
          <visualize>false</visualize>
          <camera name="satellite_cam">
            <horizontal_fov>{hfov_rad:.8f}</horizontal_fov>
            <image>
              <width>{width_px}</width>
              <height>{height_px}</height>
              <format>R8G8B8</format>
            </image>
            <clip>
              <near>{clip_near:.1f}</near>
              <far>{clip_far:.1f}</far>
            </clip>
          </camera>
          <plugin name="gazebo_ros_satellite_camera" filename="libgazebo_ros_camera.so">
            <alwaysOn>true</alwaysOn>
            <updateRate>2.0</updateRate>
            <robotNamespace>/</robotNamespace>
            <cameraName>callis/satellite_camera</cameraName>
            <imageTopicName>image_raw</imageTopicName>
            <cameraInfoTopicName>camera_info</cameraInfoTopicName>
            <frameName>callis_map</frameName>
          </plugin>
        </sensor>
      </link>
    </model>
    """


def inject_camera_into_world(world_path: Path, out_world_path: Path, camera_xml: str) -> None:
    tree = ET.parse(world_path)
    root = tree.getroot()
    world = root.find("world")
    if world is None:
        raise RuntimeError(f"No <world> element found in {world_path}")
    # Remove sky/clouds and fog so high-altitude camera has crisp top-down visibility
    scene = world.find("scene")
    if scene is not None:
        for tag in ("sky", "fog"):
            elem = scene.find(tag)
            if elem is not None:
                scene.remove(elem)
    cam_elem = ET.fromstring(camera_xml)
    world.append(cam_elem)
    tree.write(out_world_path, encoding="utf-8", xml_declaration=True)


def wait_for_image(master_uri: str, timeout_s: float) -> np.ndarray:
    """Run a child python3 process under ROS Noetic to capture one RGB frame cleanly."""
    helper = (
        "import sys, numpy as np, rospy\n"
        "from sensor_msgs.msg import Image\n"
        "rospy.init_node('callis_sat_capture', anonymous=True)\n"
        f"msg = rospy.wait_for_message('{CAMERA_TOPIC}', Image, timeout={timeout_s:.1f})\n"
        "arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3]\n"
        "np.save(sys.argv[1], arr)\n"
        "print(f'CAPTURED {arr.shape} {msg.encoding}')\n"
    )
    with tempfile.TemporaryDirectory(prefix="callis_sat_frame_") as td:
        npy_path = Path(td) / "frame.npy"
        env = os.environ.copy()
        env["ROS_MASTER_URI"] = master_uri
        res = subprocess.run(
            ["python3", "-c", helper, str(npy_path)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not npy_path.exists():
            raise RuntimeError(
                f"Failed to capture satellite image from {CAMERA_TOPIC}:\n"
                f"stdout: {res.stdout}\nstderr: {res.stderr}"
            )
        return np.load(npy_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path, default=DEFAULT_WORLD)
    p.add_argument("--output", type=Path, required=True, help="Output PNG path")
    p.add_argument("--center-x", type=float, default=36.0)
    p.add_argument("--center-y", type=float, default=0.0)
    p.add_argument("--altitude", type=float, default=2000.0)
    p.add_argument("--ground-width", type=float, default=256.0)
    p.add_argument("--width-px", type=int, default=1024)
    p.add_argument("--height-px", type=int, default=1024)
    p.add_argument("--ros-port", type=int, default=11345)
    p.add_argument("--gazebo-port", type=int, default=11346)
    p.add_argument("--timeout", type=float, default=45.0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    hfov_rad = 2.0 * math.atan(0.5 * args.ground_width / args.altitude)
    geotransform = build_topdown_camera_geotransform(
        center_x_m=args.center_x,
        center_y_m=args.center_y,
        altitude_m=args.altitude,
        horizontal_fov_rad=hfov_rad,
        width_px=args.width_px,
        height_px=args.height_px,
    )

    master_uri = f"http://127.0.0.1:{args.ros_port}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="callis_sat_world_"))
    env = os.environ.copy()
    env["ROS_MASTER_URI"] = master_uri
    env["ROS_IP"] = "127.0.0.1"
    env["ROS_LOG_DIR"] = str(tmp_dir / "ros_log")
    env["GAZEBO_MASTER_URI"] = f"http://127.0.0.1:{args.gazebo_port}"
    extra_model_paths = [
        str(REPO_ROOT / "catkin_ws/src/callis_sim/models"),
        str(REPO_ROOT / "maps/gazebo_models_worlds_collection/models"),
        str(REPO_ROOT / "maps/osrf_gazebo_models"),
    ]
    existing = env.get("GAZEBO_MODEL_PATH", "")
    env["GAZEBO_MODEL_PATH"] = ":".join(extra_model_paths + ([existing] if existing else []))

    procs = []
    try:
        world_tmp = tmp_dir / "satellite_capture.world"
        cam_xml = build_camera_model_xml(
            center_x_m=args.center_x,
            center_y_m=args.center_y,
            altitude_m=args.altitude,
            hfov_rad=hfov_rad,
            width_px=args.width_px,
            height_px=args.height_px,
        )
        inject_camera_into_world(args.world, world_tmp, cam_xml)

        roscore_log = tmp_dir / "roscore.log"
        roscore = subprocess.Popen(
            ["roscore", "-p", str(args.ros_port)],
            env=env,
            stdout=open(roscore_log, "w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs.append(roscore)
        time.sleep(2.5)
        if roscore.poll() is not None:
            raise RuntimeError(f"roscore exited early:\n{roscore_log.read_text(errors='ignore')}")

        gz_cmd = ["gzserver", "--verbose", "-s", "libgazebo_ros_init.so", "-s", "libgazebo_ros_api_plugin.so", str(world_tmp)]
        if not env.get("DISPLAY") and shutil.which("xvfb-run"):
            gz_cmd = ["xvfb-run", "-a", "-s", "-screen 0 1280x1024x24"] + gz_cmd
        gz_log = tmp_dir / "gzserver.log"
        gz = subprocess.Popen(
            gz_cmd,
            env=env,
            stdout=open(gz_log, "w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs.append(gz)

        try:
            rgb = wait_for_image(master_uri, timeout_s=args.timeout)
        except Exception as exc:
            topics = subprocess.run(["rostopic", "list"], env=env, capture_output=True, text=True).stdout
            tail = "\n".join(gz_log.read_text(errors="ignore").splitlines()[-40:])
            raise RuntimeError(f"{exc}\n--- rostopic list ---\n{topics}\n--- gzserver.log ---\n{tail}") from exc
        img_path, geo_path = save_satellite_image(
            rgb,
            geotransform,
            args.output,
            metadata={
                "source": "gazebo_topdown_camera",
                "world": str(args.world),
                "camera_center_xy_m": [args.center_x, args.center_y],
                "camera_altitude_m": args.altitude,
                "horizontal_fov_rad": hfov_rad,
            },
        )
        print(f"Saved satellite image: {img_path} ({rgb.shape[1]}x{rgb.shape[0]})")
        print(f"Saved georef: {geo_path}")
        print(f"World bounds (x_min, x_max, y_min, y_max): {geotransform.bounds_m}")
        return 0
    finally:
        for proc in reversed(procs):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(1.0)
        for proc in reversed(procs):
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
