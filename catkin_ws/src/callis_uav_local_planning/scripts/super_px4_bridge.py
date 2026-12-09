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
        max_odom_px4_diff_m: float = 3.0,
        min_odom_z_m: float = -1.5,
        max_odom_z_m: float = 30.0,
        max_cmd_pos_jump_m: float = 4.0,
        max_cmd_vel_mps: float = 4.5,
        max_cmd_acc_mps2: float = 6.0,
        recovery_hold_s: float = 3.0,
        enable_yaw_alignment: bool = True,
    ) -> None:
        self.takeoff_altitude_m = float(takeoff_altitude_m)
        self.takeoff_tol_m = float(takeoff_tol_m)
        self.cmd_watchdog_s = float(cmd_watchdog_s)
        self.min_z_m = float(min_z_m)
        self.max_z_m = float(max_z_m)

        # Odometry / command safety envelope.  The bridge is deliberately
        # conservative: a diverged FAST-LIO pose must never be forwarded to
        # PX4 OFFBOARD as a position or feed-forward target.
        self.max_odom_px4_diff_m = float(max_odom_px4_diff_m)
        self.min_odom_z_m = float(min_odom_z_m)
        self.max_odom_z_m = float(max_odom_z_m)
        self.max_cmd_pos_jump_m = float(max_cmd_pos_jump_m)
        self.max_cmd_vel_mps = float(max_cmd_vel_mps)
        self.max_cmd_acc_mps2 = float(max_cmd_acc_mps2)
        self.recovery_hold_s = float(recovery_hold_s)
        self.enable_yaw_alignment = bool(enable_yaw_alignment)

        self.state: str = "WAIT_READY"
        self.offset: np.ndarray = np.zeros(3, dtype=np.float64)
        self.offset_locked: bool = False
        # Rigid SE(2) alignment between the SUPER map frame (callis_map ENU)
        # and the PX4 local frame (local_position ENU).
        self.super_yaw: Optional[float] = None
        self.yaw_offset: float = 0.0
        self._t_px4_super: np.ndarray = np.zeros(3, dtype=np.float64)
        self.cmd_count: int = 0
        self.watchdog_triggered: bool = False

        self.lio_degraded: bool = False
        self.lio_degraded_reason: Optional[str] = None
        # Event latch for diagnostics; ``state == "FAILSAFE_HOVER"`` indicates
        # that the bridge is currently holding the latched safe pose.
        self.failsafe_triggered: bool = False
        self.failsafe_reason: Optional[str] = None
        self._failsafe_clear_since: Optional[float] = None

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

    def update_lio_status(self, degraded: bool, reason: Optional[str] = None) -> None:
        """Update FAST-LIO health status.

        When LIO is degraded the bridge refuses to follow SUPER commands and
        holds the last known-good PX4 pose until the health flag and the
        odometry residuals have been clean for ``recovery_hold_s`` seconds.
        """
        self.lio_degraded = bool(degraded)
        if self.lio_degraded:
            if reason is not None and str(reason):
                self.lio_degraded_reason = str(reason)
            elif self.lio_degraded_reason is None:
                self.lio_degraded_reason = "lio_degraded"
        else:
            self.lio_degraded_reason = None

    def update_px4_pose(self, pos: Sequence[float], yaw_rad: float) -> None:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p)):
            return
        self.px4_pos = p
        self.px4_yaw = float(yaw_rad)
        if self.takeoff_px4_xy is None:
            self.takeoff_px4_xy = (float(p[0]), float(p[1]))
            self.takeoff_yaw = float(yaw_rad)

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        """Wrap an angle in radians to the closed interval ``[-pi, pi]``."""
        return math.atan2(math.sin(float(angle)), math.cos(float(angle)))

    @staticmethod
    def _rot_z(theta: float) -> np.ndarray:
        """Return the 3x3 rotation matrix about the z axis (ENU yaw)."""
        c = math.cos(float(theta))
        s = math.sin(float(theta))
        return np.array(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def _refresh_alignment(self, lock: bool) -> None:
        """Recompute the rigid SE(2) alignment between SUPER and PX4 frames.

        ``self.offset`` keeps its legacy pure-translation meaning, while
        ``self._t_px4_super`` encodes the yaw-aware transform::

            p_px4 = _rot_z(-yaw_offset) @ p_super + _t_px4_super

        With ``yaw_offset == 0`` this reduces exactly to ``p_super - offset``.
        """
        if self.super_pos is None or self.px4_pos is None:
            return
        if self.enable_yaw_alignment and self.super_yaw is not None:
            self.yaw_offset = self._wrap_angle(self.super_yaw - self.px4_yaw)
        else:
            self.yaw_offset = 0.0
        self.offset = self.super_pos - self.px4_pos
        self._t_px4_super = self.px4_pos - self._rot_z(-self.yaw_offset) @ self.super_pos
        if lock:
            self.offset_locked = True

    def update_super_odom(self, pos: Sequence[float], yaw_rad: Optional[float] = None) -> None:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p)):
            return
        self.super_pos = p
        if yaw_rad is not None:
            yaw = float(yaw_rad)
            if math.isfinite(yaw):
                self.super_yaw = self._wrap_angle(yaw)
        if self.px4_pos is not None and not self.offset_locked:
            self._refresh_alignment(lock=False)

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
        v = self._limit_norm(v, self.max_cmd_vel_mps)
        a = self._limit_norm(a, self.max_cmd_acc_mps2)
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

    @staticmethod
    def _limit_norm(vec: np.ndarray, max_norm: float) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm <= 0.0:
            return vec
        limit = max(0.0, float(max_norm))
        if norm > limit:
            return vec * (limit / norm)
        return vec

    def _map_super_pos_to_px4(self, pos: Sequence[float]) -> np.ndarray:
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        if not self.offset_locked or self.yaw_offset == 0.0:
            return p - self.offset
        return self._rot_z(-self.yaw_offset) @ p + self._t_px4_super

    def _map_super_vec_to_px4(self, vec: Sequence[float]) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float64).reshape(3)
        if self.yaw_offset == 0.0:
            return v
        return self._rot_z(-self.yaw_offset) @ v

    def _map_cmd_position(self, cmd: SuperSetpoint) -> np.ndarray:
        px4_p = self._map_super_pos_to_px4(cmd.position)
        px4_p[2] = float(np.clip(px4_p[2], self.min_z_m, self.max_z_m))
        return px4_p

    def _odom_failsafe_reason(self) -> Optional[str]:
        if self.lio_degraded:
            return "lio_degraded: %s" % (self.lio_degraded_reason or "unknown")
        if self.super_pos is None or self.px4_pos is None:
            return None
        z = float(self.super_pos[2])
        if z < self.min_odom_z_m or z > self.max_odom_z_m:
            return "super_odom_z_out_of_range: %.2f m not in [%.2f, %.2f]" % (
                z,
                self.min_odom_z_m,
                self.max_odom_z_m,
            )
        residual = float(np.linalg.norm(self._map_super_pos_to_px4(self.super_pos) - self.px4_pos))
        if residual > self.max_odom_px4_diff_m:
            return "super_px4_odom_mismatch: %.2f m > %.2f m" % (
                residual,
                self.max_odom_px4_diff_m,
            )
        return None

    def _cmd_jump_reason(self) -> Optional[str]:
        if self.last_super_cmd is None or self.px4_pos is None:
            return None
        px4_p = self._map_cmd_position(self.last_super_cmd)
        jump = float(np.linalg.norm(px4_p - self.px4_pos))
        if jump > self.max_cmd_pos_jump_m:
            return "super_cmd_position_jump: %.2f m > %.2f m" % (
                jump,
                self.max_cmd_pos_jump_m,
            )
        return None

    def _latch_failsafe_hover(self) -> None:
        if self.px4_pos is None:
            self.hover_px4_target = None
            return
        self.hover_px4_target = SuperSetpoint(
            position=(
                float(self.px4_pos[0]),
                float(self.px4_pos[1]),
                float(np.clip(self.px4_pos[2], self.min_z_m, self.max_z_m)),
            ),
            yaw=float(self.px4_yaw),
            use_vel_acc=False,
        )

    def _enter_failsafe(self, reason: str) -> None:
        if self.state != "FAILSAFE_HOVER":
            self._latch_failsafe_hover()
        self.state = "FAILSAFE_HOVER"
        self.failsafe_triggered = True
        self.failsafe_reason = str(reason)
        self._failsafe_clear_since = None

    def _failsafe_recovery_ready(self) -> bool:
        if self.lio_degraded or self.super_pos is None or self.px4_pos is None:
            return False
        z = float(self.super_pos[2])
        if z < self.min_odom_z_m or z > self.max_odom_z_m:
            return False
        residual = float(np.linalg.norm(self._map_super_pos_to_px4(self.super_pos) - self.px4_pos))
        return residual <= self.max_odom_px4_diff_m * 0.5

    def should_publish_vision_pose(self) -> bool:
        """Whether the current SUPER odometry is safe to forward as PX4 EV."""
        if self.super_pos is None or self.lio_degraded:
            return False
        z = float(self.super_pos[2])
        return self.min_odom_z_m <= z <= self.max_odom_z_m

    def ready_for_goals(self) -> bool:
        if self.state == "FAILSAFE_HOVER":
            return False
        return self.state in ("HOVER_READY", "TRACKING_SUPER")

    def state_payload(self) -> Dict[str, Any]:
        return {
            "cmd_count": int(self.cmd_count),
            "failsafe_reason": self.failsafe_reason,
            "failsafe_triggered": bool(self.failsafe_triggered),
            "lio_degraded": bool(self.lio_degraded),
            "offset": [float(v) for v in self.offset],
            "ready_for_goals": bool(self.ready_for_goals()),
            "state": self.state,
            "watchdog_triggered": bool(self.watchdog_triggered),
            "yaw_offset_deg": float(math.degrees(self.yaw_offset)),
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

        if self.px4_pos is None or not self.px4_connected:
            if self.state == "FAILSAFE_HOVER":
                return self.hover_px4_target, None, False
            self.state = "WAIT_READY"
            return None, None, False

        if self.super_pos is None:
            if self.state == "FAILSAFE_HOVER":
                # Odometry is unavailable: keep the latched PX4 hover target
                # and do not start the recovery timer.
                self._failsafe_clear_since = None
                return self.hover_px4_target, None, False
            self.state = "WAIT_READY"
            return None, None, False

        if self.state == "WAIT_READY":
            self._refresh_alignment(lock=True)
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
                self._refresh_alignment(lock=True)
                self.hover_px4_target = SuperSetpoint(
                    position=(float(self.px4_pos[0]), float(self.px4_pos[1]), float(self.px4_pos[2])),
                    yaw=self.px4_yaw,
                    use_vel_acc=False,
                )
                self.state = "HOVER_READY"
            return sp, req_mode, req_arm

        # FAILSAFE_HOVER keeps the PX4 pose latched at the moment the fault was
        # detected.  SUPER commands are ignored until both the LIO health flag
        # and the odometry residual have been clean for recovery_hold_s.
        if self.state == "FAILSAFE_HOVER":
            if not self._failsafe_recovery_ready():
                self._failsafe_clear_since = None
                reason = self._odom_failsafe_reason()
                if reason is not None:
                    self.failsafe_reason = reason
                if self.hover_px4_target is None:
                    self._latch_failsafe_hover()
                return self.hover_px4_target, None, False

            if self._failsafe_clear_since is None:
                self._failsafe_clear_since = float(now_s)
            if float(now_s) - self._failsafe_clear_since < self.recovery_hold_s:
                return self.hover_px4_target, None, False

            # Recovery window satisfied: return to a safe hover state.  The
            # next step re-evaluates command freshness and jumps through the
            # normal HOVER_READY gate.
            self.state = "HOVER_READY"
            self._failsafe_clear_since = None
            self.hover_px4_target = None
            self.watchdog_triggered = False

        # HOVER_READY or TRACKING_SUPER
        fresh_cmd = (
            self.last_super_cmd is not None
            and (now_s - self.last_super_cmd_time) <= self.cmd_watchdog_s
        )

        failsafe_reason = self._odom_failsafe_reason()
        if failsafe_reason is None and fresh_cmd:
            failsafe_reason = self._cmd_jump_reason()
        if failsafe_reason is not None:
            self._enter_failsafe(failsafe_reason)
            return self.hover_px4_target, None, False

        if fresh_cmd and self.last_super_cmd is not None:
            self.state = "TRACKING_SUPER"
            self.watchdog_triggered = False
            cmd = self.last_super_cmd
            px4_p = self._map_cmd_position(cmd)
            px4_v = self._map_super_vec_to_px4(cmd.velocity)
            px4_a = self._map_super_vec_to_px4(cmd.acceleration)
            px4_sp = SuperSetpoint(
                position=(float(px4_p[0]), float(px4_p[1]), float(px4_p[2])),
                velocity=(float(px4_v[0]), float(px4_v[1]), float(px4_v[2])),
                acceleration=(float(px4_a[0]), float(px4_a[1]), float(px4_a[2])),
                yaw=self._wrap_angle(cmd.yaw - self.yaw_offset),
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
    lio_stats_topic = str(rospy.get_param("~lio_stats_topic", "/callis/lio_gnss/stats"))
    publish_px4_odometry_raw = rospy.get_param("~publish_px4_odometry", False)
    if isinstance(publish_px4_odometry_raw, str):
        publish_px4_odometry = publish_px4_odometry_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        publish_px4_odometry = bool(publish_px4_odometry_raw)
    enable_yaw_alignment_raw = rospy.get_param("~enable_yaw_alignment", False)
    if isinstance(enable_yaw_alignment_raw, str):
        enable_yaw_alignment = enable_yaw_alignment_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        enable_yaw_alignment = bool(enable_yaw_alignment_raw)
    px4_odometry_topic = str(rospy.get_param("~px4_odometry_topic", "/mavros/odometry/out"))
    px4_vision_pose_topic = str(rospy.get_param("~px4_vision_pose_topic", "/mavros/vision_pose/pose"))

    core = SuperPx4BridgeCore(
        takeoff_altitude_m=takeoff_alt,
        enable_yaw_alignment=enable_yaw_alignment,
    )
    lock = threading.Lock()
    last_service_call = [0.0]

    sp_pub = rospy.Publisher("/mavros/setpoint_raw/local", PositionTarget, queue_size=10)
    state_pub = rospy.Publisher(bridge_state_topic, String, queue_size=10, latch=True)
    px4_odom_pub = rospy.Publisher(px4_odometry_topic, Odometry, queue_size=10)
    px4_vision_pub = rospy.Publisher(px4_vision_pose_topic, PoseStamped, queue_size=10)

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
        yaw = _yaw_from_quat(msg.pose.pose.orientation)
        with lock:
            core.update_super_odom([p.x, p.y, p.z], yaw)
            republish_vision = bool(publish_px4_odometry) and core.should_publish_vision_pose()
        if not republish_vision:
            return
        px4_odom_pub.publish(msg)
        vision_pose = PoseStamped()
        vision_pose.header = msg.header
        vision_pose.pose = msg.pose.pose
        px4_vision_pub.publish(vision_pose)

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

    def on_lio_stats(msg: String) -> None:
        try:
            stats = json.loads(msg.data)
        except (TypeError, ValueError) as exc:
            rospy.logwarn_throttle(5.0, "Invalid LIO stats on %s: %s", lio_stats_topic, exc)
            return
        if not isinstance(stats, dict):
            rospy.logwarn_throttle(5.0, "LIO stats on %s is not a JSON object", lio_stats_topic)
            return
        raw_degraded = stats.get("lio_degraded", False)
        if isinstance(raw_degraded, str):
            degraded = raw_degraded.strip().lower() in ("1", "true", "yes", "on", "degraded")
        else:
            degraded = bool(raw_degraded)
        raw_reason = stats.get("lio_degraded_reason")
        reason = None if raw_reason is None else str(raw_reason)
        with lock:
            core.update_lio_status(degraded, reason)

    rospy.Subscriber("/mavros/state", State, on_mavros_state, queue_size=10)
    rospy.Subscriber("/mavros/extended_state", ExtendedState, on_ext_state, queue_size=10)
    rospy.Subscriber("/mavros/local_position/pose", PoseStamped, on_local_pose, queue_size=10)
    rospy.Subscriber(odom_topic, Odometry, on_super_odom, queue_size=10, tcp_nodelay=True)
    rospy.Subscriber(pos_cmd_topic, PositionCommand, on_pos_cmd, queue_size=10, tcp_nodelay=True)
    rospy.Subscriber(land_topic, Bool, on_land, queue_size=4)
    rospy.Subscriber(lio_stats_topic, String, on_lio_stats, queue_size=10)

    def control_tick(_event) -> None:
        now_s = time.monotonic()
        with lock:
            prev_state = core.state
            sp, req_mode, req_arm = core.step(now_s)
            entered_failsafe = core.state == "FAILSAFE_HOVER" and prev_state != "FAILSAFE_HOVER"
            failsafe_reason = core.failsafe_reason
        if entered_failsafe:
            rospy.logerr_throttle(
                5.0,
                "SUPER bridge entered FAILSAFE_HOVER: %s",
                failsafe_reason,
            )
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
