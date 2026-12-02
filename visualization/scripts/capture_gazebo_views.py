#!/usr/bin/env python3
"""Capture aligned multi-view ground-truth RGB snapshots from a Gazebo world.

Injects static Gazebo camera sensors (oblique hero, urban block close-up, and
quasi-orthographic top-down) into a temporary copy of ``callis_small_city.world``
and saves crisp 1920x1200 PNG snapshots using isolated ROS/Gazebo ports.

Run inside the Callis ROS container (which provides ``gzserver`` and
``libgazebo_ros_camera.so``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORLD = REPO_ROOT / "catkin_ws/src/callis_sim/worlds/callis_small_city.world"


def _lookat_rpy(pos, focus):
    """Return Gazebo SDF (roll, pitch, yaw) so camera +X points from pos -> focus."""
    dx = float(focus[0]) - float(pos[0])
    dy = float(focus[1]) - float(pos[1])
    dz = float(focus[2]) - float(pos[2])
    horiz = math.hypot(dx, dy)
    yaw = math.atan2(dy, dx)
    pitch = -math.atan2(dz, max(horiz, 1e-6))
    return 0.0, pitch, yaw


def _camera_model_xml(
    name: str,
    topic_ns: str,
    pos,
    rpy,
    hfov_rad: float,
    width_px: int,
    height_px: int,
    clip_near: float = 0.5,
    clip_far: float = 1200.0,
) -> str:
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f} {rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f}</pose>
      <link name="camera_link">
        <sensor name="{name}_sensor" type="camera">
          <always_on>true</always_on>
          <update_rate>2.0</update_rate>
          <visualize>false</visualize>
          <camera name="{name}_cam">
            <horizontal_fov>{hfov_rad:.8f}</horizontal_fov>
            <image>
              <width>{int(width_px)}</width>
              <height>{int(height_px)}</height>
              <format>R8G8B8</format>
            </image>
            <clip>
              <near>{clip_near:.2f}</near>
              <far>{clip_far:.2f}</far>
            </clip>
          </camera>
          <plugin name="{name}_plugin" filename="libgazebo_ros_camera.so">
            <alwaysOn>true</alwaysOn>
            <updateRate>2.0</updateRate>
            <robotNamespace>/</robotNamespace>
            <cameraName>{topic_ns}</cameraName>
            <imageTopicName>image_raw</imageTopicName>
            <cameraInfoTopicName>camera_info</cameraInfoTopicName>
            <frameName>callis_map</frameName>
          </plugin>
        </sensor>
      </link>
    </model>
    """


def _capture_topics(master_uri: str, topic_to_out: dict[str, str], timeout_s: float) -> None:
    helper = r"""
import json, sys, numpy as np, rospy
from PIL import Image as PILImage
from sensor_msgs.msg import Image

mapping = json.loads(sys.argv[1])
timeout_s = float(sys.argv[2])
rospy.init_node("callis_gazebo_view_capture", anonymous=True)
for topic, out_path in mapping.items():
    msg = rospy.wait_for_message(topic, Image, timeout=timeout_s)
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3]
    PILImage.fromarray(arr, mode="RGB").save(out_path)
    print(f"CAPTURED {topic} -> {out_path} ({msg.width}x{msg.height})", flush=True)
"""
    env = os.environ.copy()
    env["ROS_MASTER_URI"] = master_uri
    res = subprocess.run(
        ["python3", "-c", helper, json.dumps(topic_to_out), f"{timeout_s:.1f}"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed capturing Gazebo camera topics:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    print(res.stdout.strip())


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path, default=DEFAULT_WORLD)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--width-px", type=int, default=1920)
    p.add_argument("--height-px", type=int, default=1200)
    p.add_argument("--manifest", type=Path, default=None, help="Optional render_manifest_*.json to match exact camera poses")
    p.add_argument("--ros-port", type=int, default=11355)
    p.add_argument("--gazebo-port", type=int, default=11356)
    p.add_argument("--timeout", type=float, default=60.0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Default views aligned with Callis small_city hero, closeup, and topdown
    hero_focus = [52.0, -7.0, 5.5]
    hero_pos = [165.0, -96.0, 62.0]
    closeup_focus = [96.9, 4.8, 5.5]
    closeup_pos = [152.0, -49.0, 42.0]
    top_center = [46.0, -4.0]
    top_alt = 1200.0
    top_ground_w = 245.0

    if args.manifest is not None and args.manifest.is_file():
        man = json.loads(args.manifest.read_text(encoding="utf-8"))
        cams = man.get("cameras", {})
        if "hero" in cams and "camera_position" in cams["hero"]:
            hero_focus = cams["hero"]["focal_point"]
            hero_pos = cams["hero"]["camera_position"]
        if "closeup" in cams and "camera_position" in cams["closeup"]:
            closeup_focus = cams["closeup"]["focal_point"]
            closeup_pos = cams["closeup"]["camera_position"]
        if "topdown" in cams and "focal_point" in cams["topdown"]:
            top_center = cams["topdown"]["focal_point"][:2]

    # Convert vertical FOV 30 deg at 16:10 aspect to horizontal FOV
    aspect = float(args.width_px) / max(float(args.height_px), 1.0)
    hfov_persp = 2.0 * math.atan(math.tan(math.radians(31.0 * 0.5)) * aspect)
    hfov_top = 2.0 * math.atan(0.5 * top_ground_w / top_alt)

    cams_spec = [
        (
            "callis_gz_hero",
            "callis/gz_views/hero",
            hero_pos,
            _lookat_rpy(hero_pos, hero_focus),
            hfov_persp,
            1.0,
            600.0,
            out_dir / "gazebo_hero.png",
        ),
        (
            "callis_gz_closeup",
            "callis/gz_views/closeup",
            closeup_pos,
            _lookat_rpy(closeup_pos, closeup_focus),
            hfov_persp,
            0.5,
            400.0,
            out_dir / "gazebo_closeup.png",
        ),
        (
            "callis_gz_topdown",
            "callis/gz_views/topdown",
            [top_center[0], top_center[1], top_alt],
            (0.0, math.pi * 0.5, math.pi * 0.5),
            hfov_top,
            200.0,
            top_alt + 200.0,
            out_dir / "gazebo_topdown.png",
        ),
    ]

    tmp_dir = Path(tempfile.mkdtemp(prefix="callis_gz_views_"))
    master_uri = f"http://127.0.0.1:{args.ros_port}"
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
    existing_plugins = env.get("GAZEBO_PLUGIN_PATH", "")
    plugin_paths = ["/opt/ros/noetic/lib"]
    if existing_plugins:
        plugin_paths.append(existing_plugins)
    env["GAZEBO_PLUGIN_PATH"] = ":".join(plugin_paths)

    procs = []
    try:
        tree = ET.parse(args.world)
        root = tree.getroot()
        world = root.find("world")
        if world is None:
            raise RuntimeError(f"No <world> element in {args.world}")
        scene = world.find("scene")
        if scene is not None:
            # Remove fog so oblique and top-down views stay razor sharp
            fog = scene.find("fog")
            if fog is not None:
                scene.remove(fog)
        topic_to_out = {}
        for name, ns, pos, rpy, hfov, c_near, c_far, out_path in cams_spec:
            xml_str = _camera_model_xml(
                name, ns, pos, rpy, hfov, args.width_px, args.height_px, c_near, c_far
            )
            world.append(ET.fromstring(xml_str))
            topic_to_out[f"/{ns}/image_raw"] = str(out_path)
        world_tmp = tmp_dir / "views_capture.world"
        tree.write(world_tmp, encoding="utf-8", xml_declaration=True)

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
            raise RuntimeError(f"roscore failed:\n{roscore_log.read_text(errors='ignore')}")

        gz_cmd = [
            "gzserver",
            "--verbose",
            "-s",
            "libgazebo_ros_init.so",
            "-s",
            "libgazebo_ros_api_plugin.so",
            str(world_tmp),
        ]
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
            _capture_topics(master_uri, topic_to_out, timeout_s=args.timeout)
        except Exception as exc:
            topics = subprocess.run(["rostopic", "list"], env=env, capture_output=True, text=True).stdout
            tail = "\n".join(gz_log.read_text(errors="ignore").splitlines()[-40:])
            raise RuntimeError(f"{exc}\n--- rostopic list ---\n{topics}\n--- gzserver.log ---\n{tail}") from exc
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
