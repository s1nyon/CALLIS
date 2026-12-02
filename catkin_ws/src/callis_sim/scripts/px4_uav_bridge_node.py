#!/usr/bin/env python3
"""PX4 SITL implementation of Callis v2.0 hardware-agnostic UAV flight bridge.

Exposes the standardized Callis UAV flight/telemetry contract:
  - Publishes  /uav/flight/state          (std_msgs/String JSON UavTelemetry @ 10 Hz)
  - Subscribes /uav/flight/command        (std_msgs/String JSON FlightCommand)
  - Subscribes /uav/flight/waypoint_goal  (geometry_msgs/PoseStamped)

On real DJI Matrice 400 hardware, ONLY this node is swapped for a DJI PSDK bridge
node exposing the exact same topics; all upper-layer planning, georeferencing,
semantic segmentation, and mapping nodes remain untouched.
"""

import math
from pathlib import Path
import sys
import threading

import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import State as MavrosState
from mavros_msgs.srv import CommandBool, SetMode
from sensor_msgs.msg import BatteryState, NavSatFix
from std_msgs.msg import String

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from callis_sim.uav_interface import (  # noqa: E402
    STANDARD_TOPICS,
    FailsafeSupervisor,
    FaultCode,
    FlightCommand,
    FlightMode,
    SafetyPolicy,
    UavTelemetry,
)


def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


class Px4UavBridgeNode:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.mav_state = MavrosState()
        self.pos_enu = (0.0, 0.0, 0.0)
        self.vel_enu = (0.0, 0.0, 0.0)
        self.yaw_rad = 0.0
        self.battery_pct = 100.0
        self.gnss_status = 2
        self.mode = FlightMode.IDLE
        self.last_cmd_stamp_s = 0.0
        self.active_target = None
        self.enable_failsafe = bool(rospy.get_param("~enable_failsafe", False))

        self.supervisor = FailsafeSupervisor(SafetyPolicy())

        self.pub_state = rospy.Publisher(STANDARD_TOPICS["flight_state"], String, queue_size=20)
        self.pub_sp = rospy.Publisher("/mavros/setpoint_position/local", PoseStamped, queue_size=20)

        rospy.Subscriber("/mavros/state", MavrosState, self._on_mav_state, queue_size=10)
        rospy.Subscriber("/mavros/local_position/pose", PoseStamped, self._on_pose, queue_size=10)
        rospy.Subscriber("/mavros/local_position/velocity_local", TwistStamped, self._on_vel, queue_size=10)
        rospy.Subscriber("/mavros/battery", BatteryState, self._on_battery, queue_size=10)
        rospy.Subscriber(STANDARD_TOPICS["gnss_fix"], NavSatFix, self._on_gnss, queue_size=10)
        rospy.Subscriber(STANDARD_TOPICS["flight_command"], String, self._on_command, queue_size=10)
        rospy.Subscriber(STANDARD_TOPICS["flight_waypoint"], PoseStamped, self._on_waypoint, queue_size=10)

        self.arm_srv = rospy.ServiceProxy("/mavros/cmd/arming", CommandBool)
        self.mode_srv = rospy.ServiceProxy("/mavros/set_mode", SetMode)

        self.timer = rospy.Timer(rospy.Duration(0.1), self._on_timer)
        rospy.loginfo("px4_uav_bridge_node ready (backend=px4_sitl, failsafe=%s)", self.enable_failsafe)

    def _on_mav_state(self, msg: MavrosState) -> None:
        with self._lock:
            self.mav_state = msg
            if not msg.armed:
                self.mode = FlightMode.IDLE
            elif msg.mode == "AUTO.LAND":
                self.mode = FlightMode.LANDING
            elif msg.mode == "AUTO.RTL":
                self.mode = FlightMode.RTL
            elif msg.mode == "OFFBOARD":
                if self.mode == FlightMode.IDLE:
                    self.mode = FlightMode.ARMED

    def _on_pose(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        q = msg.pose.orientation
        with self._lock:
            self.pos_enu = (float(p.x), float(p.y), float(p.z))
            self.yaw_rad = _quat_to_yaw(q.x, q.y, q.z, q.w)

    def _on_vel(self, msg: TwistStamped) -> None:
        v = msg.twist.linear
        with self._lock:
            self.vel_enu = (float(v.x), float(v.y), float(v.z))

    def _on_battery(self, msg: BatteryState) -> None:
        if msg.percentage >= 0.0:
            with self._lock:
                pct = float(msg.percentage) * (100.0 if msg.percentage <= 1.0 else 1.0)
                self.battery_pct = max(0.0, min(100.0, pct))

    def _on_gnss(self, msg: NavSatFix) -> None:
        with self._lock:
            self.gnss_status = int(msg.status.status)

    def _on_waypoint(self, msg: PoseStamped) -> None:
        with self._lock:
            self.active_target = msg
            self.last_cmd_stamp_s = rospy.Time.now().to_sec()
            self.mode = FlightMode.CRUISE
        self.pub_sp.publish(msg)

    def _on_command(self, msg: String) -> None:
        try:
            cmd = FlightCommand.from_json(msg.data)
            cmd.validate()
        except Exception as exc:
            rospy.logwarn("px4_uav_bridge_node: invalid command ignored: %s", exc)
            return

        now_s = rospy.Time.now().to_sec()
        with self._lock:
            self.last_cmd_stamp_s = now_s
        self._dispatch_command(cmd)

    def _dispatch_command(self, cmd: FlightCommand) -> None:
        if cmd.command == "LAND":
            try:
                self.mode_srv(custom_mode="AUTO.LAND")
            except Exception as exc:
                rospy.logwarn("AUTO.LAND failed: %s", exc)
            with self._lock:
                self.mode = FlightMode.LANDING
        elif cmd.command == "RTL":
            try:
                self.mode_srv(custom_mode="AUTO.RTL")
            except Exception as exc:
                rospy.logwarn("AUTO.RTL failed: %s", exc)
            with self._lock:
                self.mode = FlightMode.RTL
        elif cmd.command in ("HOVER", "ABORT"):
            with self._lock:
                x, y, z = self.pos_enu
                yaw = self.yaw_rad
                self.mode = FlightMode.HOVER
            sp = PoseStamped()
            sp.header.stamp = rospy.Time.now()
            sp.header.frame_id = "uav/odom"
            sp.pose.position.x, sp.pose.position.y, sp.pose.position.z = x, y, z
            sp.pose.orientation.z = math.sin(yaw * 0.5)
            sp.pose.orientation.w = math.cos(yaw * 0.5)
            self.pub_sp.publish(sp)
        elif cmd.command in ("TAKEOFF", "WAYPOINT") and cmd.target_xyz_m is not None:
            tx, ty, tz = cmd.target_xyz_m
            yaw = float(cmd.yaw_rad) if cmd.yaw_rad is not None else self.yaw_rad
            sp = PoseStamped()
            sp.header.stamp = rospy.Time.now()
            sp.header.frame_id = "uav/odom"
            sp.pose.position.x, sp.pose.position.y, sp.pose.position.z = tx, ty, tz
            sp.pose.orientation.z = math.sin(yaw * 0.5)
            sp.pose.orientation.w = math.cos(yaw * 0.5)
            with self._lock:
                self.active_target = sp
                self.mode = FlightMode.TAKEOFF if cmd.command == "TAKEOFF" else FlightMode.CRUISE
            self.pub_sp.publish(sp)

    def _on_timer(self, _event) -> None:
        now_s = rospy.Time.now().to_sec()
        with self._lock:
            telem = UavTelemetry(
                stamp_s=now_s,
                backend_name="px4_sitl",
                connected=bool(self.mav_state.connected),
                armed=bool(self.mav_state.armed),
                mode=self.mode,
                position_enu=self.pos_enu,
                velocity_enu=self.vel_enu,
                yaw_rad=self.yaw_rad,
                altitude_agl_m=max(0.0, float(self.pos_enu[2])),
                battery_pct=self.battery_pct,
                gnss_fix_status=self.gnss_status,
                active_faults=(FaultCode.NONE,),
            )
            last_cmd = self.last_cmd_stamp_s

        if self.enable_failsafe and telem.armed and last_cmd > 0.0:
            faults, override_cmd = self.supervisor.evaluate(telem, last_cmd, now_s)
            if faults:
                telem = UavTelemetry(
                    stamp_s=telem.stamp_s,
                    backend_name=telem.backend_name,
                    connected=telem.connected,
                    armed=telem.armed,
                    mode=telem.mode,
                    position_enu=telem.position_enu,
                    velocity_enu=telem.velocity_enu,
                    yaw_rad=telem.yaw_rad,
                    altitude_agl_m=telem.altitude_agl_m,
                    battery_pct=telem.battery_pct,
                    gnss_fix_status=telem.gnss_fix_status,
                    active_faults=tuple(faults),
                )
            if override_cmd is not None:
                self._dispatch_command(override_cmd)

        self.pub_state.publish(String(data=telem.to_json()))


def main() -> int:
    rospy.init_node("px4_uav_bridge_node", anonymous=False)
    Px4UavBridgeNode()
    rospy.spin()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
