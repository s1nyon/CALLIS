#!/usr/bin/env python3
"""Bridge SUPER PositionCommand trajectories to PX4 MAVROS offboard setpoints."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import threading
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass
class SuperSetpoint:
    position: Tuple[float, float, float]
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    acceleration: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    yaw_rate: float = 0.0
    use_vel_acc: bool = False


class SuperPx4BridgeCore:
    """Pure-Python state machine bridging SUPER map coordinates to PX4 local frame."""

    def __init__(
        self,
        takeoff_altitude_m: float = 7.0,
        takeoff_tol_m: float = 0.45,
        cmd_watchdog_s: float = 0.6,
        min_z_m: float = 1.5,
        max_z_m: float = 22.0,
    ) -> None:
        self.takeoff_altitude_m = float(takeoff_altitude_m)
        self.takeoff_tol_m = float(takeoff_tol_m)
        self.cmd_watchdog_s = float(cmd_watchdog_s)
        self.min_z_m = float(min_z_m)
        self.max_z_m = float(max_z_m)

        self.state: str = "WAIT_READY"
        self.offset: np.ndarray = np.zeros(3, dtype=np.float64)
        self.offset_locked: bool = False
        self.cmd_count: int = 0
        self.watchdog_triggered: bool = False

        self.px4_connected: bool = False
        self.px4_armed: bool = False
        self.px4_mode: str = ""
        self.landed_state: int = 0  # 1=ON_GROUND, 2=IN_AIR

        self.px4_pos: Optional[np.ndarray] = None
        self.px4_yaw: float = 0.0
        self.super_pos: Optional[np.ndarray] = None
        self.takeoff_px4_xy: Optional[Tuple[float, float]] = None
        self.takeoff_yaw: float = 0.0

        self.last_super_cmd: Optional[SuperSetpoint] = None
        self.last_super_cmd_time: float = 0.0
        self.hover_px4_target: Optional[SuperSetpoint] = None
        self.land_requested: bool = False

    def update_px4_state(self, connected: bool, armed: bool, mode: str) -> None:
        self.px4_connected = bool(connected)
        self.px4_armed = bool(armed)
        self.px4_mode = str(mode)

    def update_landed_state(self, landed_state: int) -> None:
        self.landed_state = int(landed_state)

    def update_px4_pose(self, pos: Sequence[float], yaw_rad: float) -> None:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p)):
            return
        self.px4_pos = p
        self.px4_yaw = float(yaw_rad)
        if self.takeoff_px4_xy is None:
            self.takeoff_px4_xy = (float(p[0]), float(p[1]))
            self.takeoff_yaw = float(yaw_rad)

    def update_super_odom(self, pos: Sequence[float]) -> None:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p)):
            return
        self.super_pos = p
        if self.px4_pos is not None and not self.offset_locked:
            self.offset = self.super_pos - self.px4_pos

    def on_super_cmd(
        self,
        now_s: float,
        pos: Sequence[float],
        vel: Sequence[float],
        acc: Sequence[float],
        yaw: float,
        yaw_dot: float,
    ) -> None:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        v = np.asarray(vel, dtype=np.float64).reshape(3)
        a = np.asarray(acc, dtype=np.float64).reshape(3)
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(v)) and np.all(np.isfinite(a))):
            return
        p[2] = float(np.clip(p[2], self.min_z_m, self.max_z_m))
        self.last_super_cmd = SuperSetpoint(
            position=(float(p[0]), float(p[1]), float(p[2])),
            velocity=(float(v[0]), float(v[1]), float(v[2])),
            acceleration=(float(a[0]), float(a[1]), float(a[2])),
            yaw=float(yaw),
            yaw_rate=float(yaw_dot),
            use_vel_acc=True,
        )
        self.last_super_cmd_time = float(now_s)
        self.cmd_count += 1
        self.watchdog_triggered = False

    def trigger_land(self) -> None:
        self.land_requested = True

    def ready_for_goals(self) -> bool:
        return self.state in ("HOVER_READY", "TRACKING_SUPER")

    def state_payload(self) -> Dict[str, Any]:
        return {
            "cmd_count": int(self.cmd_count),
            "offset": [float(v) for v in self.offset],
            "ready_for_goals": bool(self.ready_for_goals()),
            "state": self.state,
            "watchdog_triggered": bool(self.watchdog_triggered),
        }

    def step(self, now_s: float) -> Tuple[Optional[SuperSetpoint], Optional[str], bool]:
        """Advance bridge state machine.

        Returns ``(px4_setpoint, requested_mode, request_arm)``.
        """
        if self.state == "DONE":
            return None, None, False

        if self.land_requested:
            self.state = "LANDING"
            if not self.px4_armed or self.landed_state == 1:
                self.state = "DONE"
                return None, None, False
            return None, "AUTO.LAND" if self.px4_mode != "AUTO.LAND" else None, False

        if self.px4_pos is None or not self.px4_connected or self.super_pos is None:
            self.state = "WAIT_READY"
            return None, None, False

        if self.state == "WAIT_READY":
            self.offset = self.super_pos - self.px4_pos
            self.offset_locked = True
            self.state = "TAKEOFF"

        if self.state == "TAKEOFF":
            tx, ty = self.takeoff_px4_xy or (float(self.px4_pos[0]), float(self.px4_pos[1]))
            tz = self.takeoff_altitude_m
            sp = SuperSetpoint(
                position=(tx, ty, tz),
                yaw=self.takeoff_yaw,
                use_vel_acc=False,
            )
            req_mode = "OFFBOARD" if self.px4_mode != "OFFBOARD" else None
            req_arm = not self.px4_armed
            if abs(float(self.px4_pos[2]) - tz) <= self.takeoff_tol_m and self.px4_armed and self.px4_mode == "OFFBOARD":
                self.offset = self.super_pos - self.px4_pos
                self.offset_locked = True
                self.hover_px4_target = SuperSetpoint(
                    position=(float(self.px4_pos[0]), float(self.px4_pos[1]), float(self.px4_pos[2])),
                    yaw=self.px4_yaw,
                    use_vel_acc=False,
                )
                self.state = "HOVER_READY"
            return sp, req_mode, req_arm

        # HOVER_READY or TRACKING_SUPER
        fresh_cmd = (
            self.last_super_cmd is not None
            and (now_s - self.last_super_cmd_time) <= self.cmd_watchdog_s
        )
        if fresh_cmd and self.last_super_cmd is not None:
            self.state = "TRACKING_SUPER"
            self.watchdog_triggered = False
            cmd = self.last_super_cmd
            px4_p = np.asarray(cmd.position, dtype=np.float64) - self.offset
            px4_sp = SuperSetpoint(
                position=(float(px4_p[0]), float(px4_p[1]), float(px4_p[2])),
                velocity=cmd.velocity,
                acceleration=cmd.acceleration,
                yaw=cmd.yaw,
                yaw_rate=cmd.yaw_rate,
                use_vel_acc=True,
            )
            self.hover_px4_target = SuperSetpoint(
                position=px4_sp.position,
                yaw=px4_sp.yaw,
                use_vel_acc=False,
            )
            return px4_sp, None, False

        if self.state == "TRACKING_SUPER":
            self.watchdog_triggered = True
            self.state = "HOVER_READY"

        if self.hover_px4_target is None:
            self.hover_px4_target = SuperSetpoint(
                position=(float(self.px4_pos[0]), float(self.px4_pos[1]), float(self.px4_pos[2])),
                yaw=self.px4_yaw,
                use_vel_acc=False,
            )
        return self.hover_px4_target, None, False


def _yaw_from_quat(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def _run_ros_node() -> None:
    import rospy
    from geometry_msgs.msg import PoseStamped
    from mavros_msgs.msg import ExtendedState, PositionTarget, State
    from mavros_msgs.srv import CommandBool, SetMode
    from nav_msgs.msg import Odometry
    from quadrotor_msgs.msg import PositionCommand
    from std_msgs.msg import Bool, String

    rospy.init_node("callis_super_px4_bridge", anonymous=False)
    takeoff_alt = float(rospy.get_param("~takeoff_altitude_m", 7.0))
    odom_topic = str(rospy.get_param("~odom_topic", "/callis/super/odom"))
    pos_cmd_topic = str(rospy.get_param("~pos_cmd_topic", "/callis/super/pos_cmd"))
    land_topic = str(rospy.get_param("~land_topic", "/callis/super/land_trigger"))
    bridge_state_topic = str(rospy.get_param("~bridge_state_topic", "/callis/super/bridge_state"))

    core = SuperPx4BridgeCore(takeoff_altitude_m=takeoff_alt)
    lock = threading.Lock()
    last_service_call = [0.0]

    sp_pub = rospy.Publisher("/mavros/setpoint_raw/local", PositionTarget, queue_size=10)
    state_pub = rospy.Publisher(bridge_state_topic, String, queue_size=10, latch=True)

    set_mode_srv = rospy.ServiceProxy("/mavros/set_mode", SetMode)
    arm_srv = rospy.ServiceProxy("/mavros/cmd/arming", CommandBool)

    def on_mavros_state(msg: State) -> None:
        with lock:
            core.update_px4_state(msg.connected, msg.armed, msg.mode)

    def on_ext_state(msg: ExtendedState) -> None:
        with lock:
            core.update_landed_state(msg.landed_state)

    def on_local_pose(msg: PoseStamped) -> None:
        p = msg.pose.position
        with lock:
            core.update_px4_pose([p.x, p.y, p.z], _yaw_from_quat(msg.pose.orientation))

    def on_super_odom(msg: Odometry) -> None:
        p = msg.pose.pose.position
        with lock:
            core.update_super_odom([p.x, p.y, p.z])

    def on_pos_cmd(msg: PositionCommand) -> None:
        now_s = time.monotonic()
        with lock:
            core.on_super_cmd(
                now_s,
                [msg.position.x, msg.position.y, msg.position.z],
                [msg.velocity.x, msg.velocity.y, msg.velocity.z],
                [msg.acceleration.x, msg.acceleration.y, msg.acceleration.z],
                float(msg.yaw),
                float(msg.yaw_dot),
            )

    def on_land(msg: Bool) -> None:
        if msg.data:
            with lock:
                core.trigger_land()

    rospy.Subscriber("/mavros/state", State, on_mavros_state, queue_size=10)
    rospy.Subscriber("/mavros/extended_state", ExtendedState, on_ext_state, queue_size=10)
    rospy.Subscriber("/mavros/local_position/pose", PoseStamped, on_local_pose, queue_size=10)
    rospy.Subscriber(odom_topic, Odometry, on_super_odom, queue_size=10, tcp_nodelay=True)
    rospy.Subscriber(pos_cmd_topic, PositionCommand, on_pos_cmd, queue_size=10, tcp_nodelay=True)
    rospy.Subscriber(land_topic, Bool, on_land, queue_size=4)

    def control_tick(_event) -> None:
        now_s = time.monotonic()
        with lock:
            sp, req_mode, req_arm = core.step(now_s)
        if sp is not None:
            msg = PositionTarget()
            msg.header.stamp = rospy.Time.now()
            msg.coordinate_frame = PositionTarget.FRAME_LOCAL_NED
            msg.position.x, msg.position.y, msg.position.z = sp.position
            msg.yaw = sp.yaw
            if sp.use_vel_acc:
                msg.velocity.x, msg.velocity.y, msg.velocity.z = sp.velocity
                msg.acceleration_or_force.x, msg.acceleration_or_force.y, msg.acceleration_or_force.z = sp.acceleration
                msg.yaw_rate = sp.yaw_rate
                msg.type_mask = 0
            else:
                msg.type_mask = (
                    PositionTarget.IGNORE_VX
                    | PositionTarget.IGNORE_VY
                    | PositionTarget.IGNORE_VZ
                    | PositionTarget.IGNORE_AFX
                    | PositionTarget.IGNORE_AFY
                    | PositionTarget.IGNORE_AFZ
                    | PositionTarget.IGNORE_YAW_RATE
                )
            sp_pub.publish(msg)

        if (req_mode or req_arm) and (now_s - last_service_call[0] >= 1.5):
            last_service_call[0] = now_s
            try:
                if req_mode:
                    set_mode_srv(custom_mode=req_mode)
                if req_arm:
                    arm_srv(True)
            except rospy.ServiceException as exc:
                rospy.logwarn_throttle(5.0, "MAVROS mode/arm call failed: %s", exc)

    def state_tick(_event) -> None:
        with lock:
            payload = core.state_payload()
        state_pub.publish(String(data=json.dumps(payload, separators=(",", ":"))))

    rospy.Timer(rospy.Duration(0.02), control_tick)
    rospy.Timer(rospy.Duration(0.1), state_tick)
    rospy.loginfo("SUPER PX4 bridge ready: takeoff_alt=%.2f m", takeoff_alt)
    rospy.spin()


if __name__ == "__main__":
    _run_ros_node()
