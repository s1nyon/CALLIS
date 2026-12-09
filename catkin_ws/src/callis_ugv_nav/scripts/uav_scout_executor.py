#!/usr/bin/env python3
"""Demand-driven UAV scout waypoint executor for the CALLIS low-alt stack.

The node listens for UGV-initiated scout requests on
``/callis/active_recon/mission``, forwards one waypoint at a time to the
SUPER bridge on ``/callis/super/goal`` and reports progress on
``/callis/active_recon/status``.

The module deliberately imports *no* ROS packages at import time.  All ROS
imports live inside :func:`main`, which keeps :class:`UavScoutExecutorCore`
and :func:`parse_mission_payload` trivially testable on a host without ROS.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

# States reported through ExecutorOutput / get_status().
STATE_WAIT_BRIDGE = 'WAIT_BRIDGE'
STATE_HOVER_STANDBY = 'HOVER_STANDBY'
STATE_SCOUTING = 'SCOUTING'
STATE_COMPLETED = 'COMPLETED'

BRIDGE_READY_STATES = frozenset({'HOVER_READY', 'TRACKING_SUPER', 'READY'})
PLAIN_READY_STRINGS = frozenset(
    {'TRUE', '1', 'YES', 'ON', 'READY_FOR_GOALS', 'READYFORGOALS'}
)
VALID_MODES = frozenset({
    'corridor', 'flank_sweep', 'standby', 'overwatch', 'sam_road_global',
})


@dataclass
class ScoutExecutorConfig:
    """Tunable parameters for the scout executor."""

    default_altitude_m: float = 7.0
    # Final waypoint tolerances: the UAV must actually settle here.
    reach_radius_xy_m: float = 2.6
    reach_radius_z_m: float = 2.0
    # Smooth fly-through lookahead radius for intermediate waypoints so SUPER
    # blends velocity cleanly without cutting 90-deg street corners.
    intermediate_reach_radius_xy_m: float = 3.4
    waypoint_timeout_s: float = 40.0
    # Faster goal refresh for high-speed flight.
    resend_interval_s: float = 1.5
    map_frame: str = 'callis_map'


@dataclass
class ExecutorOutput:
    """Result of a single :meth:`UavScoutExecutorCore.step` call."""

    publish_goal_xyzyaw: tuple[float, float, float, float] | None = None
    state: str = STATE_WAIT_BRIDGE
    status_dict: dict = field(default_factory=dict)


def _as_float(value) -> float | None:
    """Return *value* as a finite float, or ``None`` when not representable."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _as_xy(value) -> tuple[float, float] | None:
    """Normalise a 2-element sequence into a finite ``(x, y)`` tuple."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    x = _as_float(value[0])
    y = _as_float(value[1])
    if x is None or y is None:
        return None
    return (x, y)


def _normalize_waypoint(item, default_altitude_m: float):
    """Normalise one waypoint into ``(x, y, z, yaw_rad)`` or return ``None``.

    Accepted forms are ``[x, y]``, ``[x, y, z]`` and ``[x, y, z, yaw]``.
    """
    if not isinstance(item, (list, tuple)) or len(item) not in (2, 3, 4):
        return None
    values = [_as_float(entry) for entry in item]
    if any(entry is None for entry in values):
        return None
    if len(values) == 2:
        x, y = values
        return (x, y, float(default_altitude_m), 0.0)
    if len(values) == 3:
        x, y, z = values
        return (x, y, z, 0.0)
    x, y, z, yaw = values
    return (x, y, z, yaw)


def _sanitize_altitude(default_altitude_m) -> float:
    altitude = _as_float(default_altitude_m)
    return 7.0 if altitude is None else altitude


def parse_mission_payload(raw_text: str,
                          default_altitude_m: float = 7.0) -> dict | None:
    """Parse and normalise a JSON mission request.

    The payload may carry a ``waypoints`` list (entries of ``[x, y]``,
    ``[x, y, z]`` or ``[x, y, z, yaw]``) and/or a ``target_xy`` pair.  When
    only ``target_xy`` is supplied a single waypoint is synthesised at
    *default_altitude_m*.  Optional metadata (``mission_id``, ``mode``,
    ``reason``, ``budget_s``, ``ugv_xy``) is carried through.

    Returns a normalised mission dict, or ``None`` when the payload is not
    valid JSON, contains no usable waypoint or contains non-finite numbers.
    """
    if isinstance(raw_text, bytes):
        try:
            raw_text = raw_text.decode('utf-8')
        except UnicodeDecodeError:
            return None
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None

    try:
        payload = json.loads(raw_text)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None

    altitude = _sanitize_altitude(default_altitude_m)

    raw_target = payload.get('target_xy')
    target_xy = None
    if raw_target is not None:
        target_xy = _as_xy(raw_target)
        if target_xy is None:
            return None

    raw_waypoints = payload.get('waypoints')
    waypoints = []
    if raw_waypoints is not None:
        if not isinstance(raw_waypoints, list):
            return None
        for item in raw_waypoints:
            waypoint = _normalize_waypoint(item, altitude)
            if waypoint is None:
                return None
            waypoints.append(waypoint)

    if not waypoints:
        if target_xy is None:
            return None
        waypoints = [(target_xy[0], target_xy[1], altitude, 0.0)]

    if target_xy is None:
        target_xy = (waypoints[-1][0], waypoints[-1][1])

    mode_raw = payload.get('mode', 'corridor')
    mode = 'corridor' if mode_raw is None else str(mode_raw).strip().lower()
    if mode not in VALID_MODES:
        mode = 'corridor'

    mission_id = payload.get('mission_id')
    if mission_id is not None:
        mission_id = str(mission_id)

    reason = payload.get('reason')
    if reason is not None:
        reason = str(reason)

    budget_s = payload.get('budget_s')
    if budget_s is not None:
        budget_s = _as_float(budget_s)

    ugv_xy = payload.get('ugv_xy')
    if ugv_xy is not None:
        ugv_xy = _as_xy(ugv_xy)
        if ugv_xy is None:
            return None

    return {
        'waypoints': waypoints,
        'target_xy': target_xy,
        'mission_id': mission_id,
        'mode': mode,
        'reason': reason,
        'budget_s': budget_s,
        'ugv_xy': ugv_xy,
    }


class UavScoutExecutorCore:
    """ROS-free state machine driving the UAV scout mission."""

    def __init__(self, config: ScoutExecutorConfig | None = None):
        self.config = config if config is not None else ScoutExecutorConfig()

        self.bridge_ready = False
        self.state = STATE_WAIT_BRIDGE

        self.uav_xyz = (0.0, 0.0, 0.0)
        self.uav_yaw = 0.0
        self.ugv_xy = None

        self.waypoints = []
        self.target_xy = None
        self.mode = 'corridor'
        self.mission_id = None
        self.last_completed_mission_id = None

        self.waypoint_idx = 0
        self.waypoint_started_s = 0.0
        self.last_send_s = float('-inf')

        self.missions_received = 0
        self.completed_missions = 0
        self.preemptions = 0

        self._mission_active = False

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    def update_bridge_state(self, raw_text: str) -> None:
        """Update :attr:`bridge_ready` from a JSON or plain-text status."""
        ready = False
        text = raw_text.strip() if isinstance(raw_text, str) else ''
        if text:
            try:
                payload = json.loads(text)
            except (TypeError, ValueError):
                payload = None

            if isinstance(payload, dict):
                flag = payload.get('ready_for_goals')
                if isinstance(flag, str):
                    flag = flag.strip().upper() in PLAIN_READY_STRINGS
                state = str(payload.get('state', '')).strip().upper()
                ready = bool(flag) or state in BRIDGE_READY_STATES
            elif isinstance(payload, bool):
                ready = payload
            elif isinstance(payload, str):
                ready = payload.strip().upper() in (
                    BRIDGE_READY_STATES | PLAIN_READY_STRINGS
                )
            else:
                ready = text.upper() in (
                    BRIDGE_READY_STATES | PLAIN_READY_STRINGS
                )
        self.bridge_ready = ready

    def update_uav_odom(self, xyz: tuple[float, float, float],
                        yaw_rad: float = 0.0) -> None:
        """Update the cached UAV pose (invalid input is ignored)."""
        if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
            return
        values = [_as_float(entry) for entry in xyz]
        if any(entry is None for entry in values):
            return
        yaw = _as_float(yaw_rad)
        self.uav_xyz = (values[0], values[1], values[2])
        self.uav_yaw = 0.0 if yaw is None else yaw

    def update_ugv_pose(self, xy: tuple[float, float]) -> None:
        """Update the cached UGV ground position used by the link marker."""
        pair = _as_xy(xy)
        if pair is not None:
            self.ugv_xy = pair

    # ------------------------------------------------------------------
    # Mission lifecycle
    # ------------------------------------------------------------------
    def submit_mission(self, mission: dict, now_s: float) -> bool:
        """Accept *mission* immediately, preempting any running mission.

        Returns ``True`` when the mission was accepted.
        """
        if not isinstance(mission, dict):
            return False

        altitude = _sanitize_altitude(
            mission.get('default_altitude_m', self.config.default_altitude_m)
        )
        raw_waypoints = mission.get('waypoints')
        waypoints = []
        if raw_waypoints is not None:
            if not isinstance(raw_waypoints, (list, tuple)):
                return False
            for item in raw_waypoints:
                waypoint = _normalize_waypoint(item, altitude)
                if waypoint is None:
                    return False
                waypoints.append(waypoint)

        target_xy = None
        if mission.get('target_xy') is not None:
            target_xy = _as_xy(mission.get('target_xy'))
            if target_xy is None:
                return False

        if not waypoints:
            if target_xy is None:
                return False
            waypoints = [(target_xy[0], target_xy[1], altitude, 0.0)]

        mode = str(mission.get('mode') or 'corridor').strip().lower()
        if mode not in VALID_MODES:
            mode = 'corridor'

        mission_id = mission.get('mission_id')
        if mission_id is not None:
            mission_id = str(mission_id)

        try:
            now_s = float(now_s)
        except (TypeError, ValueError):
            return False

        if self._mission_active:
            self.preemptions += 1

        self.waypoints = waypoints
        self.target_xy = (
            target_xy if target_xy is not None
            else (waypoints[-1][0], waypoints[-1][1])
        )
        self.mode = mode
        self.mission_id = mission_id
        self.waypoint_idx = 0
        self.waypoint_started_s = now_s
        self.last_send_s = float('-inf')
        self._mission_active = True
        self.missions_received += 1
        self.state = STATE_SCOUTING
        return True

    def _finish_mission(self) -> None:
        self.last_completed_mission_id = self.mission_id
        self.completed_missions += 1
        self._mission_active = False
        self.waypoints = []
        self.target_xy = None
        self.mission_id = None
        self.waypoint_idx = 0
        self.last_send_s = float('-inf')
        self.state = STATE_HOVER_STANDBY

    def _current_reached(self) -> bool:
        waypoint = self.waypoints[self.waypoint_idx]
        dx = self.uav_xyz[0] - waypoint[0]
        dy = self.uav_xyz[1] - waypoint[1]
        dz = self.uav_xyz[2] - waypoint[2]
        if self.waypoint_idx < len(self.waypoints) - 1:
            # Intermediate waypoint: use the wider fly-through radius so the
            # UAV keeps its speed and lets SUPER blend through the corner.
            reach_xy = max(
                self.config.reach_radius_xy_m,
                self.config.intermediate_reach_radius_xy_m,
            )
        else:
            # Final waypoint: keep the tight radius so the mission really ends
            # on target instead of "finishing" while still metres away.
            reach_xy = self.config.reach_radius_xy_m
        return (
            math.hypot(dx, dy) <= reach_xy
            and abs(dz) <= self.config.reach_radius_z_m
        )

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------
    def step(self, now_s: float) -> ExecutorOutput:
        """Advance the state machine and report what should be published."""
        try:
            now_s = float(now_s)
        except (TypeError, ValueError):
            now_s = 0.0

        if not self.bridge_ready:
            # Keep waypoint timeout anchored to when the UAV actually becomes
            # airborne/ready rather than draining during PX4 takeoff.
            self.waypoint_started_s = now_s
            self.state = STATE_WAIT_BRIDGE
            return ExecutorOutput(
                publish_goal_xyzyaw=None,
                state=self.state,
                status_dict=self.get_status(),
            )

        if not self._mission_active or not self.waypoints:
            self.state = STATE_HOVER_STANDBY
            return ExecutorOutput(
                publish_goal_xyzyaw=None,
                state=self.state,
                status_dict=self.get_status(),
            )

        self.state = STATE_SCOUTING

        while self.waypoint_idx < len(self.waypoints):
            timed_out = (
                now_s - self.waypoint_started_s
                >= self.config.waypoint_timeout_s
            )
            if not (self._current_reached() or timed_out):
                break
            self.waypoint_idx += 1
            self.waypoint_started_s = now_s
            # A fresh waypoint must be dispatched without waiting a full
            # resend interval, otherwise the UAV would stall between legs.
            self.last_send_s = float('-inf')
            if self.waypoint_idx >= len(self.waypoints):
                self._finish_mission()
                return ExecutorOutput(
                    publish_goal_xyzyaw=None,
                    state=self.state,
                    status_dict=self.get_status(),
                )

        current = tuple(self.waypoints[self.waypoint_idx])
        if now_s - self.last_send_s >= self.config.resend_interval_s:
            self.last_send_s = now_s
            return ExecutorOutput(
                publish_goal_xyzyaw=current,
                state=STATE_SCOUTING,
                status_dict=self.get_status(),
            )

        return ExecutorOutput(
            publish_goal_xyzyaw=None,
            state=self.state,
            status_dict=self.get_status(),
        )

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    def get_status(self) -> dict:
        """Return a JSON-safe snapshot of the executor state."""
        return {
            'state': self.state,
            'bridge_ready': bool(self.bridge_ready),
            'uav_xy': [float(self.uav_xyz[0]), float(self.uav_xyz[1])],
            'uav_z': float(self.uav_xyz[2]),
            'mission_id': self.mission_id,
            'last_completed_mission_id': self.last_completed_mission_id,
            'mode': self.mode,
            'target_xy': (
                [float(self.target_xy[0]), float(self.target_xy[1])]
                if self.target_xy is not None else None
            ),
            'waypoint_idx': int(self.waypoint_idx),
            'waypoints_total': int(len(self.waypoints)),
            'missions_received': int(self.missions_received),
            'completed_missions': int(self.completed_missions),
            'preemptions': int(self.preemptions),
        }


def _yaw_to_quaternion(yaw_rad: float):
    """Convert a yaw angle to ``(x, y, z, w)`` without importing tf."""
    half = 0.5 * float(yaw_rad)
    return (0.0, 0.0, math.sin(half), math.cos(half))


def _yaw_from_quaternion(orientation) -> float:
    """Extract planar yaw from a quaternion-like object."""
    try:
        x = float(orientation.x)
        y = float(orientation.y)
        z = float(orientation.z)
        w = float(orientation.w)
    except (AttributeError, TypeError, ValueError):
        return 0.0
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    if abs(siny_cosp) < 1e-12 and abs(cosy_cosp) < 1e-12:
        return 0.0
    return math.atan2(siny_cosp, cosy_cosp)


def main(argv=None) -> None:
    """ROS entry point; every ROS import is scoped to this function."""
    import argparse
    import threading

    import rospy
    from geometry_msgs.msg import (
        Point,
        PoseStamped,
        PoseWithCovarianceStamped,
    )
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String
    from visualization_msgs.msg import Marker, MarkerArray

    parser = argparse.ArgumentParser(
        description='Demand-driven UAV scout waypoint executor for SUPER.'
    )
    parser.add_argument('--altitude', type=float, default=7.0,
                        help='Default scout altitude in metres.')
    parser.add_argument('--rate-hz', type=float, default=10.0,
                        help='Executor loop rate in hertz.')
    parser.add_argument('--mission-topic', default='/callis/active_recon/mission')
    parser.add_argument('--status-topic', default='/callis/active_recon/status')
    parser.add_argument('--goal-topic', default='/callis/super/goal')
    parser.add_argument('--odom-topic', default='/callis/super/odom')
    parser.add_argument('--bridge-state-topic',
                        default='/callis/super/bridge_state')
    parser.add_argument('--ugv-pose-topic', default='/callis/ugv/pose')
    parser.add_argument('--marker-topic',
                        default='/callis/scout/corridor_markers')
    parser.add_argument('--map-frame', default='callis_map')
    args, _unknown = parser.parse_known_args(argv)

    rospy.init_node('callis_uav_scout_executor', anonymous=False)

    config = ScoutExecutorConfig(
        default_altitude_m=float(args.altitude),
        map_frame=str(args.map_frame),
    )
    core = UavScoutExecutorCore(config)
    core_lock = threading.Lock()
    map_frame = config.map_frame

    goal_pub = rospy.Publisher(args.goal_topic, PoseStamped, queue_size=10)
    status_pub = rospy.Publisher(args.status_topic, String, queue_size=10, latch=True)
    marker_pub = rospy.Publisher(args.marker_topic, MarkerArray, queue_size=5)

    # AnyMsg lets us accept both Odometry and PoseStamped producers without a
    # hard compile-time dependency on whichever the SUPER bridge happens to use.
    pose_types = {
        'nav_msgs/Odometry': Odometry,
        'geometry_msgs/PoseStamped': PoseStamped,
        'geometry_msgs/PoseWithCovarianceStamped': PoseWithCovarianceStamped,
    }

    def _decode_pose(msg):
        if not isinstance(msg, rospy.AnyMsg):
            return msg
        header = getattr(msg, '_connection_header', None) or {}
        cls = pose_types.get(str(header.get('type', '')))
        if cls is None:
            return None
        parsed = cls()
        try:
            parsed.deserialize(msg._buff)
        except Exception:  # pragma: no cover - malformed wire data
            return None
        return parsed

    def _extract_pose(msg):
        pose = getattr(msg, 'pose', None)
        if pose is None:
            return None
        inner = getattr(pose, 'pose', None)
        return inner if inner is not None else pose

    def mission_cb(msg):
        mission = parse_mission_payload(
            msg.data, default_altitude_m=config.default_altitude_m
        )
        if mission is None:
            rospy.logwarn('Ignoring invalid scout mission payload: %r', msg.data)
            return
        now_s = rospy.get_time()
        with core_lock:
            accepted = core.submit_mission(mission, now_s)
            if accepted and mission.get('ugv_xy') is not None:
                core.update_ugv_pose(mission['ugv_xy'])
        if accepted:
            rospy.loginfo(
                'Scout mission %s accepted (%d waypoint(s), mode=%s)',
                mission.get('mission_id'), len(mission['waypoints']),
                mission.get('mode'),
            )

    def bridge_state_cb(msg):
        with core_lock:
            core.update_bridge_state(msg.data)

    def odom_cb(msg):
        decoded = _decode_pose(msg)
        pose = _extract_pose(decoded) if decoded is not None else None
        if pose is None:
            return
        position = pose.position
        with core_lock:
            core.update_uav_odom(
                (position.x, position.y, position.z),
                _yaw_from_quaternion(pose.orientation),
            )

    def ugv_pose_cb(msg):
        decoded = _decode_pose(msg)
        pose = _extract_pose(decoded) if decoded is not None else None
        if pose is None:
            return
        with core_lock:
            core.update_ugv_pose((pose.position.x, pose.position.y))

    rospy.Subscriber(args.mission_topic, String, mission_cb, queue_size=10)
    rospy.Subscriber(args.bridge_state_topic, String, bridge_state_cb,
                     queue_size=10)
    rospy.Subscriber(args.odom_topic, rospy.AnyMsg, odom_cb, queue_size=10)
    rospy.Subscriber(args.ugv_pose_topic, rospy.AnyMsg, ugv_pose_cb,
                     queue_size=10)

    def _marker(marker_id, marker_type, action):
        marker = Marker()
        marker.header.frame_id = map_frame
        marker.header.stamp = rospy.Time.now()
        marker.ns = 'callis_scout'
        marker.id = marker_id
        marker.type = marker_type
        marker.action = action
        marker.pose.orientation.w = 1.0
        return marker

    def _point(x, y, z):
        point = Point()
        point.x = float(x)
        point.y = float(y)
        point.z = float(z)
        return point

    def build_markers():
        markers = []
        status = core.get_status()
        target = status['target_xy']
        active = core._mission_active

        # Marker 0: vertical beacon over the target.
        if active and target is not None:
            beacon = _marker(0, Marker.CYLINDER, Marker.ADD)
            beacon.pose.position.x = target[0]
            beacon.pose.position.y = target[1]
            beacon.pose.position.z = 4.0
            beacon.pose.orientation.w = 1.0
            beacon.scale.x = 1.2
            beacon.scale.y = 1.2
            beacon.scale.z = 8.0
            beacon.color.r = 0.15
            beacon.color.g = 1.0
            beacon.color.b = 0.75
            beacon.color.a = 0.55
            markers.append(beacon)
        else:
            markers.append(_marker(0, Marker.CYLINDER, Marker.DELETE))

        # Marker 1: polyline through the remaining scout waypoints.
        remaining = (
            core.waypoints[core.waypoint_idx:] if active else []
        )
        if core.state == STATE_SCOUTING and len(remaining) >= 2:
            line = _marker(1, Marker.LINE_STRIP, Marker.ADD)
            line.scale.x = 0.08
            line.color.r = 0.0
            line.color.g = 0.9
            line.color.b = 1.0
            line.color.a = 0.9
            for waypoint in remaining:
                line.points.append(
                    _point(waypoint[0], waypoint[1], waypoint[2])
                )
            markers.append(line)
        else:
            markers.append(_marker(1, Marker.LINE_STRIP, Marker.DELETE))

        # Marker 2: UGV -> UAV -> target collaboration link.
        if active and core.ugv_xy is not None and target is not None:
            link = _marker(2, Marker.LINE_LIST, Marker.ADD)
            link.scale.x = 0.07
            link.color.r = 1.0
            link.color.g = 0.75
            link.color.b = 0.1
            link.color.a = 0.9
            target_z = (
                core.waypoints[core.waypoint_idx][2]
                if core.waypoint_idx < len(core.waypoints) else 7.0
            )
            link.points.append(
                _point(core.ugv_xy[0], core.ugv_xy[1], 0.1)
            )
            link.points.append(
                _point(core.uav_xyz[0], core.uav_xyz[1], core.uav_xyz[2])
            )
            link.points.append(
                _point(core.uav_xyz[0], core.uav_xyz[1], core.uav_xyz[2])
            )
            link.points.append(
                _point(target[0], target[1], target_z)
            )
            markers.append(link)
        else:
            markers.append(_marker(2, Marker.LINE_LIST, Marker.DELETE))

        array = MarkerArray()
        array.markers = markers
        return array

    def publish_goal(waypoint):
        x, y, z, yaw = waypoint
        msg = PoseStamped()
        msg.header.frame_id = map_frame
        msg.header.stamp = rospy.Time.now()
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = float(z)
        qx, qy, qz, qw = _yaw_to_quaternion(yaw)
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        goal_pub.publish(msg)

    rate_hz = float(args.rate_hz)
    if not math.isfinite(rate_hz) or rate_hz <= 0.0:
        rate_hz = 10.0
    loop_period_s = 1.0 / rate_hz

    import signal
    import time as _time
    stop_event = threading.Event()

    def _on_stop(_signum, _frame):
        stop_event.set()
        try:
            rospy.signal_shutdown('signal')
        except Exception:
            pass

    for _sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(_sig, _on_stop)
        except Exception:
            pass

    last_status_s = float('-inf')
    last_marker_s = float('-inf')
    last_state = None

    rospy.loginfo(
        'callis_uav_scout_executor ready: mission=%s goal=%s status=%s',
        args.mission_topic, args.goal_topic, args.status_topic,
    )

    try:
        while not stop_event.is_set() and not rospy.is_shutdown():
            tick_start = _time.monotonic()
            now_s = rospy.get_time()
            with core_lock:
                output = core.step(now_s)

            if output.publish_goal_xyzyaw is not None:
                publish_goal(output.publish_goal_xyzyaw)

            if output.state != last_state or now_s - last_status_s >= 1.0:
                status_pub.publish(String(data=json.dumps(
                    output.status_dict, sort_keys=True
                )))
                last_status_s = now_s
                last_state = output.state

            if now_s - last_marker_s >= 0.5:
                with core_lock:
                    marker_arr = build_markers()
                marker_pub.publish(marker_arr)
                last_marker_s = now_s

            rem = loop_period_s - (_time.monotonic() - tick_start)
            if rem > 0.0:
                stop_event.wait(rem)
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()