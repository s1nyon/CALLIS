#!/usr/bin/env python3
"""High-altitude (>=100 m AGL, >=10 m/s) MAVROS offboard survey runner for Callis v2.0.

Executes a waypoint corridor route directly via PX4 MAVROS `/mavros/setpoint_position/local`
(no low-altitude SUPER planner, no FAST-LIO dependency) and optionally records a Stage H0
sensor rosbag for offline evaluation and Stage H1 algorithm benchmarking.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

import rospy
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool, SetMode

BAG_TOPICS = [
    "/uav/lidar/points",
    "/uav/payload/imu",
    "/uav/rgb/image_raw",
    "/uav/rgb/camera_info",
    "/uav/gnss/rtk_fix",
    "/uav/gnss/enu_pose",
    "/uav/gnss/heading",
    "/uav/gnss/velocity",
    "/uav/truth/pose",
    "/uav/flight/state",
    "/mavros/local_position/pose",
    "/tf",
    "/tf_static",
]


def _yaw_to_quat(yaw: float):
    return 0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5)


class HighAltSurveyRunner:
    def __init__(self) -> None:
        self.state = State()
        self.pose = PoseStamped()
        self.have_pose = False
        rospy.Subscriber("/mavros/state", State, self._on_state, queue_size=10)
        rospy.Subscriber("/mavros/local_position/pose", PoseStamped, self._on_pose, queue_size=10)
        self.sp_pub = rospy.Publisher("/mavros/setpoint_position/local", PoseStamped, queue_size=20)
        rospy.wait_for_service("/mavros/cmd/arming", timeout=30.0)
        rospy.wait_for_service("/mavros/set_mode", timeout=30.0)
        self.arm_srv = rospy.ServiceProxy("/mavros/cmd/arming", CommandBool)
        self.mode_srv = rospy.ServiceProxy("/mavros/set_mode", SetMode)

    def _on_state(self, msg: State) -> None:
        self.state = msg

    def _on_pose(self, msg: PoseStamped) -> None:
        self.pose = msg
        self.have_pose = True

    def _publish_sp(self, x: float, y: float, z: float, yaw: float) -> None:
        msg = PoseStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "uav/odom"
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = z
        qx, qy, qz, qw = _yaw_to_quat(yaw)
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        self.sp_pub.publish(msg)

    def _cur_xyz(self):
        p = self.pose.pose.position
        return float(p.x), float(p.y), float(p.z)

    def wait_ready(self, timeout_s: float = 60.0) -> None:
        t0 = time.monotonic()
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            if self.state.connected and self.have_pose:
                return
            if time.monotonic() - t0 > timeout_s:
                raise RuntimeError("Timed out waiting for MAVROS connection and local pose")
            rate.sleep()

    def arm_and_offboard(self, x0: float, y0: float, z0: float, yaw0: float) -> None:
        rate = rospy.Rate(20)
        for _ in range(40):
            self._publish_sp(x0, y0, z0, yaw0)
            rate.sleep()

        t0 = time.monotonic()
        last_req = 0.0
        while not rospy.is_shutdown():
            self._publish_sp(x0, y0, z0, yaw0)
            now = time.monotonic()
            if self.state.mode != "OFFBOARD" and (now - last_req) > 2.0:
                try:
                    self.mode_srv(custom_mode="OFFBOARD")
                except Exception as exc:
                    rospy.logwarn("set_mode OFFBOARD failed: %s", exc)
                last_req = now
            elif not self.state.armed and (now - last_req) > 2.0:
                try:
                    self.arm_srv(True)
                except Exception as exc:
                    rospy.logwarn("arming failed: %s", exc)
                last_req = now
            if self.state.mode == "OFFBOARD" and self.state.armed:
                rospy.loginfo("M400 armed in OFFBOARD mode")
                return
            if now - t0 > 45.0:
                raise RuntimeError("Timed out entering OFFBOARD/armed")
            rate.sleep()

    def fly_segment(
        self,
        x0: float,
        y0: float,
        z0: float,
        x1: float,
        y1: float,
        z1: float,
        speed_mps: float,
        yaw: float,
        tol_m: float = 2.5,
    ) -> None:
        dist = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
        duration = max(1.0, dist / max(0.5, speed_mps))
        rate = rospy.Rate(20)
        t_start = rospy.Time.now().to_sec()
        while not rospy.is_shutdown():
            elapsed = rospy.Time.now().to_sec() - t_start
            alpha = min(1.0, max(0.0, elapsed / duration))
            tx = x0 + alpha * (x1 - x0)
            ty = y0 + alpha * (y1 - y0)
            tz = z0 + alpha * (z1 - z0)
            self._publish_sp(tx, ty, tz, yaw)
            cx, cy, cz = self._cur_xyz()
            err = math.sqrt((cx - x1) ** 2 + (cy - y1) ** 2 + (cz - z1) ** 2)
            if alpha >= 1.0 and err <= tol_m:
                return
            if elapsed > duration + 40.0:
                rospy.logwarn("Segment timeout at err=%.2f m, advancing", err)
                return
            rate.sleep()

    def land(self) -> None:
        rospy.loginfo("Switching to AUTO.LAND")
        try:
            self.mode_srv(custom_mode="AUTO.LAND")
        except Exception as exc:
            rospy.logwarn("AUTO.LAND request failed: %s", exc)
        rate = rospy.Rate(5)
        t0 = time.monotonic()
        while not rospy.is_shutdown() and (time.monotonic() - t0) < 90.0:
            if not self.state.armed:
                rospy.loginfo("Landed and disarmed")
                return
            rate.sleep()


def _load_waypoints(route_path: Path):
    data = json.loads(route_path.read_text(encoding="utf-8"))
    raw_wps = data.get("waypoints", [])
    speed = float(data.get("cruise_speed_mps", data.get("speed_mps", 12.0)))
    alt_default = float(data.get("altitude_m", data.get("cruise_alt_agl_m", 105.0)))
    waypoints = []
    for wp in raw_wps:
        if isinstance(wp, dict):
            x = float(wp.get("x_m", wp.get("x", 0.0)))
            y = float(wp.get("y_m", wp.get("y", 0.0)))
            z = float(wp.get("z_m", wp.get("z", alt_default)))
            yaw = wp.get("yaw_rad", None)
        else:
            x, y, z = float(wp[0]), float(wp[1]), float(wp[2])
            yaw = None
        waypoints.append((x, y, z, yaw))
    return waypoints, speed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", required=True, type=Path)
    parser.add_argument("--speed-mps", type=float, default=None)
    parser.add_argument("--climb-speed-mps", type=float, default=4.5)
    parser.add_argument("--bag-out", type=Path, default=None)
    parser.add_argument("--lz4", action="store_true", help="Enable rosbag LZ4 chunk compression")
    parser.add_argument("--no-land", action="store_true")
    parser.add_argument("--max-waypoints", type=int, default=0, help="Optional cap for quick tests")
    args = parser.parse_args()

    rospy.init_node("high_alt_survey_runner", anonymous=False)
    waypoints, route_speed = _load_waypoints(args.route)
    if args.max_waypoints > 0:
        waypoints = waypoints[: args.max_waypoints]
    cruise_speed = float(args.speed_mps or route_speed)

    runner = HighAltSurveyRunner()
    runner.wait_ready()
    x0, y0, z0 = runner._cur_xyz()
    rospy.loginfo("Starting high-alt survey from (%.1f, %.1f, %.1f), %d waypoints @ %.1f m/s",
                  x0, y0, z0, len(waypoints), cruise_speed)

    bag_proc = None
    try:
        if args.bag_out is not None:
            args.bag_out.parent.mkdir(parents=True, exist_ok=True)
            cmd = ["rosbag", "record"] + (["--lz4"] if args.lz4 else []) + ["-O", str(args.bag_out)] + BAG_TOPICS
            bag_proc = subprocess.Popen(cmd)
            rospy.sleep(1.5)

        first_x, first_y, first_z, first_yaw = waypoints[0]
        yaw0 = float(first_yaw) if first_yaw is not None else 0.0
        runner.arm_and_offboard(x0, y0, z0 + 2.0, yaw0)

        # Climb vertically to survey altitude
        rospy.loginfo("Climbing to %.1f m AGL...", first_z)
        runner.fly_segment(x0, y0, z0 + 2.0, first_x, first_y, first_z, args.climb_speed_mps, yaw0, tol_m=2.0)

        prev_x, prev_y, prev_z = first_x, first_y, first_z
        for idx, (wx, wy, wz, wyaw) in enumerate(waypoints[1:], start=1):
            dx, dy = wx - prev_x, wy - prev_y
            yaw = float(wyaw) if wyaw is not None else (math.atan2(dy, dx) if math.hypot(dx, dy) > 1.0 else yaw0)
            rospy.loginfo("Leg %d/%d -> (%.1f, %.1f, %.1f) @ %.1f m/s", idx, len(waypoints) - 1, wx, wy, wz, cruise_speed)
            runner.fly_segment(prev_x, prev_y, prev_z, wx, wy, wz, cruise_speed, yaw, tol_m=3.0)
            prev_x, prev_y, prev_z, yaw0 = wx, wy, wz, yaw

        # Brief hover settle at end of route
        for _ in range(30):
            runner._publish_sp(prev_x, prev_y, prev_z, yaw0)
            rospy.sleep(0.05)

        if not args.no_land:
            runner.land()
    finally:
        if bag_proc is not None and bag_proc.poll() is None:
            bag_proc.send_signal(signal.SIGINT)
            try:
                bag_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                bag_proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
