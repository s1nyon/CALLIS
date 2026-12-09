#!/usr/bin/env python3
"""RViz robot model marker publisher for the Callis simulation.

The SE(3)/quaternion helpers and the primitive model builders in this module
are pure Python (standard library only).  ``rospy`` and all ROS message types
are imported lazily in :func:`main` / :class:`RvizRobotMarkersNode.__init__` so
that host-side unit tests can import the module without a ROS installation.

The node publishes lightweight, recognizable UAV and UGV marker models on
``/callis/rviz/robot_models`` and stops doing any work while RViz is not
subscribed to the topic.
"""

from __future__ import annotations

import math
import signal
import sys
import threading
import time

__all__ = [
    "quat_normalize",
    "quat_multiply",
    "quat_from_euler_xyz",
    "quat_to_rot_matrix",
    "compose_pose",
    "build_uav_model_specs",
    "build_ugv_model_specs",
    "transform_model_specs",
    "pose_message_to_parts",
    "RvizRobotMarkersNode",
    "main",
]

_IDENTITY_QUAT = (0.0, 0.0, 0.0, 1.0)
_ZERO_VEC = (0.0, 0.0, 0.0)
_VALID_SHAPES = ("cube", "cylinder", "sphere", "arrow")


# ---------------------------------------------------------------------------
# Pure-Python SE(3) / quaternion helpers
# ---------------------------------------------------------------------------
def quat_normalize(q_xyzw):
    """Return the unit quaternion of ``q_xyzw``.

    A degenerate (zero-length) input collapses to the identity quaternion so
    marker generation can never emit NaNs into RViz.
    """
    x, y, z, w = (float(v) for v in q_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return _IDENTITY_QUAT
    inv = 1.0 / norm
    return (x * inv, y * inv, z * inv, w * inv)


def quat_multiply(q1, q2):
    """Hamilton product ``q1 * q2`` for xyzw quaternions.

    The result rotates a vector first by ``q2`` and then by ``q1``.
    """
    x1, y1, z1, w1 = (float(v) for v in q1)
    x2, y2, z2, w2 = (float(v) for v in q2)
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def quat_from_euler_xyz(roll, pitch, yaw):
    """Quaternion (xyzw) for fixed-axis XYZ Euler angles (radians).

    Equivalent to the ROS ``tf.transformations.quaternion_from_euler``
    convention (roll about X, then pitch about Y, then yaw about Z).
    """
    half_roll = 0.5 * float(roll)
    half_pitch = 0.5 * float(pitch)
    half_yaw = 0.5 * float(yaw)

    cr, sr = math.cos(half_roll), math.sin(half_roll)
    cp, sp = math.cos(half_pitch), math.sin(half_pitch)
    cy, sy = math.cos(half_yaw), math.sin(half_yaw)

    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def quat_to_rot_matrix(q_xyzw):
    """Convert an xyzw quaternion to a 3x3 rotation matrix (row-major tuple)."""
    x, y, z, w = quat_normalize(q_xyzw)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def _rotate_vector(q_xyzw, vector):
    """Rotate a 3-vector by ``q_xyzw``."""
    rot = quat_to_rot_matrix(q_xyzw)
    vx, vy, vz = (float(v) for v in vector)
    return (
        rot[0][0] * vx + rot[0][1] * vy + rot[0][2] * vz,
        rot[1][0] * vx + rot[1][1] * vy + rot[1][2] * vz,
        rot[2][0] * vx + rot[2][1] * vy + rot[2][2] * vz,
    )


def _add_vectors(a, b):
    return (float(a[0]) + float(b[0]), float(a[1]) + float(b[1]), float(a[2]) + float(b[2]))


def compose_pose(parent_pos, parent_quat_xyzw, local_pos, local_quat_xyzw):
    """Compose a local pose with a parent pose.

    Returns ``(world_pos, world_quat_xyzw)`` where the world quaternion is the
    normalized product ``parent_quat * local_quat``.
    """
    rotated = _rotate_vector(parent_quat_xyzw, local_pos)
    world_pos = _add_vectors(parent_pos, rotated)
    world_quat = quat_normalize(quat_multiply(parent_quat_xyzw, local_quat_xyzw))
    return world_pos, world_quat


# ---------------------------------------------------------------------------
# Primitive model spec builders
# ---------------------------------------------------------------------------
def _make_spec(spec_id, namespace, shape, local_pos, local_quat, size, rgba,
               arrow_points=None):
    """Create one validated primitive marker description."""
    spec = {
        "id": str(spec_id),
        "ns": str(namespace),
        "shape": str(shape),
        "local_pos": [float(v) for v in local_pos],
        "local_quat_xyzw": [float(v) for v in local_quat],
        "size": [float(v) for v in size],
        "rgba": [float(v) for v in rgba],
    }
    if arrow_points is not None:
        spec["arrow_points"] = [
            [float(v) for v in point] for point in arrow_points
        ]
    return spec


def _quat_identity():
    return (0.0, 0.0, 0.0, 1.0)


def _apply_scale(specs, scale):
    """Scale positions/sizes (and arrow endpoints) of a spec list in place."""
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be a finite positive number, got %r" % (scale,))
    if scale == 1.0:
        return specs

    for spec in specs:
        spec["local_pos"] = [v * scale for v in spec["local_pos"]]
        spec["size"] = [v * scale for v in spec["size"]]
        if "arrow_points" in spec:
            spec["arrow_points"] = [
                [v * scale for v in point] for point in spec["arrow_points"]
            ]
    return specs


def build_uav_model_specs(scale=1.0):
    """Return primitive marker specs for the Callis UAV (280 mm class)."""
    identity = _quat_identity()
    ns = "uav_model"
    specs = [
        # Central carbon fuselage.
        _make_spec(
            "fuselage", ns, "cube",
            (0.0, 0.0, 0.0), identity,
            (0.38, 0.28, 0.12), (0.14, 0.18, 0.24, 1.0),
        ),
        # Bright cyan avionics canopy sitting on top of the fuselage.
        _make_spec(
            "avionics_canopy", ns, "cube",
            (0.0, 0.0, 0.08), identity,
            (0.26, 0.20, 0.08), (0.0, 0.85, 1.0, 1.0),
        ),
        # Diagonal X-frame arms.
        _make_spec(
            "arm_yaw_plus_45", ns, "cube",
            (0.0, 0.0, 0.0), quat_from_euler_xyz(0.0, 0.0, math.radians(45.0)),
            (0.96, 0.065, 0.045), (0.25, 0.30, 0.36, 1.0),
        ),
        _make_spec(
            "arm_yaw_minus_45", ns, "cube",
            (0.0, 0.0, 0.0), quat_from_euler_xyz(0.0, 0.0, math.radians(-45.0)),
            (0.96, 0.065, 0.045), (0.25, 0.30, 0.36, 1.0),
        ),
        # Motor pods at the four arm tips.
        _make_spec(
            "motor_front_left", ns, "cylinder",
            (0.34, 0.34, 0.02), identity,
            (0.09, 0.09, 0.08), (0.55, 0.60, 0.68, 1.0),
        ),
        _make_spec(
            "motor_front_right", ns, "cylinder",
            (0.34, -0.34, 0.02), identity,
            (0.09, 0.09, 0.08), (0.55, 0.60, 0.68, 1.0),
        ),
        _make_spec(
            "motor_rear_left", ns, "cylinder",
            (-0.34, 0.34, 0.02), identity,
            (0.09, 0.09, 0.08), (0.55, 0.60, 0.68, 1.0),
        ),
        _make_spec(
            "motor_rear_right", ns, "cylinder",
            (-0.34, -0.34, 0.02), identity,
            (0.09, 0.09, 0.08), (0.55, 0.60, 0.68, 1.0),
        ),
        # Translucent rotor discs; front pair cyan, rear pair soft white.
        _make_spec(
            "rotor_front_left", ns, "cylinder",
            (0.34, 0.34, 0.075), identity,
            (0.42, 0.42, 0.015), (0.05, 0.92, 1.0, 0.55),
        ),
        _make_spec(
            "rotor_front_right", ns, "cylinder",
            (0.34, -0.34, 0.075), identity,
            (0.42, 0.42, 0.015), (0.05, 0.92, 1.0, 0.55),
        ),
        _make_spec(
            "rotor_rear_left", ns, "cylinder",
            (-0.34, 0.34, 0.075), identity,
            (0.42, 0.42, 0.015), (0.85, 0.93, 1.0, 0.45),
        ),
        _make_spec(
            "rotor_rear_right", ns, "cylinder",
            (-0.34, -0.34, 0.075), identity,
            (0.42, 0.42, 0.015), (0.85, 0.93, 1.0, 0.45),
        ),
        # Forward-down (30 deg about +Y) RGB camera gimbal.
        _make_spec(
            "rgb_camera_gimbal", ns, "cube",
            (0.20, 0.0, -0.07), quat_from_euler_xyz(0.0, math.radians(30.0), 0.0),
            (0.10, 0.11, 0.08), (1.0, 0.45, 0.08, 1.0),
        ),
        # Landing skids.
        _make_spec(
            "landing_skid_left", ns, "cube",
            (0.0, 0.15, -0.13), identity,
            (0.42, 0.03, 0.03), (0.18, 0.22, 0.28, 1.0),
        ),
        _make_spec(
            "landing_skid_right", ns, "cube",
            (0.0, -0.15, -0.13), identity,
            (0.42, 0.03, 0.03), (0.18, 0.22, 0.28, 1.0),
        ),
        # Forward heading arrow.
        _make_spec(
            "heading_arrow", ns, "arrow",
            (0.62, 0.0, 0.0), identity,
            (0.055, 0.14, 0.16), (0.0, 0.92, 1.0, 1.0),
            arrow_points=[(0.26, 0.0, 0.0), (0.98, 0.0, 0.0)],
        ),
    ]
    return _apply_scale(specs, scale)


def build_ugv_model_specs(scale=1.0):
    """Return primitive marker specs for the Husky-like Callis UGV."""
    identity = _quat_identity()
    wheel_quat = quat_from_euler_xyz(math.pi / 2.0, 0.0, 0.0)
    ns = "ugv_model"
    specs = [
        # Dark lower chassis and iconic yellow top deck.
        _make_spec(
            "chassis", ns, "cube",
            (0.0, 0.0, 0.16), identity,
            (0.98, 0.46, 0.20), (0.16, 0.18, 0.22, 1.0),
        ),
        _make_spec(
            "yellow_top_deck", ns, "cube",
            (0.0, 0.0, 0.30), identity,
            (0.94, 0.52, 0.10), (0.98, 0.74, 0.08, 1.0),
        ),
        # Chunky wheels, axle along Y, with yellow hubcaps.
        _make_spec(
            "wheel_front_left", ns, "cylinder",
            (0.28, 0.30, 0.065), wheel_quat,
            (0.33, 0.33, 0.12), (0.10, 0.11, 0.13, 1.0),
        ),
        _make_spec(
            "wheel_front_right", ns, "cylinder",
            (0.28, -0.30, 0.065), wheel_quat,
            (0.33, 0.33, 0.12), (0.10, 0.11, 0.13, 1.0),
        ),
        _make_spec(
            "wheel_rear_left", ns, "cylinder",
            (-0.28, 0.30, 0.065), wheel_quat,
            (0.33, 0.33, 0.12), (0.10, 0.11, 0.13, 1.0),
        ),
        _make_spec(
            "wheel_rear_right", ns, "cylinder",
            (-0.28, -0.30, 0.065), wheel_quat,
            (0.33, 0.33, 0.12), (0.10, 0.11, 0.13, 1.0),
        ),
        _make_spec(
            "hubcap_front_left", ns, "cylinder",
            (0.28, 0.30, 0.065), wheel_quat,
            (0.14, 0.14, 0.13), (0.96, 0.72, 0.10, 1.0),
        ),
        _make_spec(
            "hubcap_front_right", ns, "cylinder",
            (0.28, -0.30, 0.065), wheel_quat,
            (0.14, 0.14, 0.13), (0.96, 0.72, 0.10, 1.0),
        ),
        _make_spec(
            "hubcap_rear_left", ns, "cylinder",
            (-0.28, 0.30, 0.065), wheel_quat,
            (0.14, 0.14, 0.13), (0.96, 0.72, 0.10, 1.0),
        ),
        _make_spec(
            "hubcap_rear_right", ns, "cylinder",
            (-0.28, -0.30, 0.065), wheel_quat,
            (0.14, 0.14, 0.13), (0.96, 0.72, 0.10, 1.0),
        ),
        # Sensor arch and VLP-16 turret.
        _make_spec(
            "sensor_arch", ns, "cube",
            (0.12, 0.0, 0.43), identity,
            (0.08, 0.36, 0.16), (0.28, 0.32, 0.38, 1.0),
        ),
        _make_spec(
            "vlp16_lidar", ns, "cylinder",
            (0.12, 0.0, 0.55), identity,
            (0.12, 0.12, 0.10), (0.12, 0.55, 0.95, 1.0),
        ),
        # Front bumper / headlight bar.
        _make_spec(
            "front_bumper", ns, "cube",
            (0.51, 0.0, 0.20), identity,
            (0.06, 0.46, 0.06), (1.0, 0.94, 0.70, 1.0),
        ),
        # Forward heading arrow.
        _make_spec(
            "heading_arrow", ns, "arrow",
            (0.895, 0.0, 0.28), identity,
            (0.06, 0.15, 0.18), (1.0, 0.58, 0.08, 1.0),
            arrow_points=[(0.54, 0.0, 0.28), (1.25, 0.0, 0.28)],
        ),
    ]
    return _apply_scale(specs, scale)


def transform_model_specs(specs, robot_pos_xyz, robot_quat_xyzw,
                          remove_pitch_rad=0.0):
    """Transform model specs into world coordinates.

    ``remove_pitch_rad`` is applied as a body-frame correction around Y (useful
    for vision/odometry poses that carry a known forward-down mounting tilt).
    Arrows receive world-space endpoints; their ``world_pos`` /
    ``world_quat_xyzw`` are zero/identity because RViz consumes ``points`` for
    ``Marker.ARROW``.
    """
    if remove_pitch_rad != 0.0:
        body_quat = quat_multiply(
            robot_quat_xyzw,
            quat_from_euler_xyz(0.0, -float(remove_pitch_rad), 0.0),
        )
    else:
        body_quat = quat_normalize(robot_quat_xyzw)
    body_quat = quat_normalize(body_quat)

    robot_pos = (float(robot_pos_xyz[0]), float(robot_pos_xyz[1]),
                 float(robot_pos_xyz[2]))

    transformed = []
    for spec in specs:
        out = dict(spec)
        if spec.get("shape") == "arrow":
            world_points = []
            for point in spec.get("arrow_points", []):
                rotated = _rotate_vector(body_quat, point)
                world_points.append(_add_vectors(robot_pos, rotated))
            out["world_points"] = world_points
            out["world_pos"] = (0.0, 0.0, 0.0)
            out["world_quat_xyzw"] = _IDENTITY_QUAT
        else:
            out["world_pos"] = compose_pose(
                robot_pos, body_quat, spec["local_pos"],
                spec.get("local_quat_xyzw", _IDENTITY_QUAT),
            )[0]
            out["world_quat_xyzw"] = quat_normalize(
                quat_multiply(body_quat, spec.get("local_quat_xyzw",
                                                 _IDENTITY_QUAT))
            )
        transformed.append(out)
    return transformed


# ---------------------------------------------------------------------------
# Lazy ROS node
# ---------------------------------------------------------------------------
def pose_message_to_parts(message):
    """Extract ``((x, y, z), (qx, qy, qz, qw))`` from a ROS-like pose message.

    Supports ``nav_msgs/Odometry``, ``geometry_msgs/PoseStamped`` and
    ``geometry_msgs/Pose`` through duck typing (no ROS import needed).
    """
    pose = message
    if hasattr(pose, "pose") and hasattr(pose.pose, "pose"):
        pose = pose.pose.pose  # Odometry -> PoseWithCovariance -> Pose
    elif hasattr(pose, "pose") and hasattr(pose.pose, "position"):
        pose = pose.pose  # PoseStamped -> Pose

    position = (
        float(pose.position.x),
        float(pose.position.y),
        float(pose.position.z),
    )
    orientation = (
        float(pose.orientation.x),
        float(pose.orientation.y),
        float(pose.orientation.z),
        float(pose.orientation.w),
    )
    return position, quat_normalize(orientation)


class RvizRobotMarkersNode(object):
    """Publish UAV/UGV RViz markers, gated on subscriber connections."""

    UAV_ODOM_FALLBACK_TIMEOUT_S = 1.5

    def __init__(self):
        # Deliberately lazy: the module must stay importable on a non-ROS host.
        import rospy
        from geometry_msgs.msg import PoseStamped, Point, Vector3, Quaternion
        from nav_msgs.msg import Odometry
        from std_msgs.msg import ColorRGBA
        from visualization_msgs.msg import Marker, MarkerArray

        self._rospy = rospy
        self._Point = Point
        self._Vector3 = Vector3
        self._Quaternion = Quaternion
        self._ColorRGBA = ColorRGBA
        self._Marker = Marker
        self._MarkerArray = MarkerArray

        self.frame_id = str(rospy.get_param("~frame_id", "callis_map"))
        self.markers_topic = str(
            rospy.get_param("~markers_topic", "/callis/rviz/robot_models")
        )
        self.uav_odom_topic = str(
            rospy.get_param("~uav_odom_topic", "/callis/super/odom")
        )
        self.uav_pose_topic = str(
            rospy.get_param("~uav_pose_topic", "/callis/live/uav_pose")
        )
        self.uav_fallback_pose_topic = str(
            rospy.get_param(
                "~uav_fallback_pose_topic", "/mavros/local_position/pose"
            )
        )
        self.ugv_pose_topic = str(
            rospy.get_param("~ugv_pose_topic", "/callis/ugv/pose")
        )
        self.uav_scale = float(rospy.get_param("~uav_scale", 1.0))
        self.ugv_scale = float(rospy.get_param("~ugv_scale", 1.0))
        self.uav_pose_pitch_compensation_rad = float(
            rospy.get_param("~uav_pose_pitch_compensation_rad", 0.34906585)
        )
        self.max_rate_hz = float(rospy.get_param("~max_rate_hz", 20.0))
        if not math.isfinite(self.max_rate_hz) or self.max_rate_hz <= 0.0:
            self.max_rate_hz = 20.0

        # Pre-build static local specs once so 20 Hz ticks only transform poses.
        self._uav_base_specs = build_uav_model_specs(self.uav_scale)
        self._ugv_base_specs = build_ugv_model_specs(self.ugv_scale)

        self._lock = threading.Lock()
        self._uav_odom = None
        self._uav_odom_wall_time = -math.inf
        self._uav_live_pose = None
        self._uav_fallback_pose = None
        self._uav_fallback_frame_id = "uav/odom"
        self._ugv_pose = None

        self.stop_event = threading.Event()

        self._markers_pub = rospy.Publisher(
            self.markers_topic, MarkerArray, queue_size=2
        )
        self._subscribers = [
            rospy.Subscriber(
                self.uav_odom_topic, Odometry, self._on_uav_odom, queue_size=1
            ),
            rospy.Subscriber(
                self.uav_pose_topic, PoseStamped, self._on_uav_live_pose,
                queue_size=1,
            ),
            rospy.Subscriber(
                self.ugv_pose_topic, PoseStamped, self._on_ugv_pose, queue_size=1
            ),
        ]
        if self.uav_fallback_pose_topic:
            self._subscribers.append(
                rospy.Subscriber(
                    self.uav_fallback_pose_topic,
                    PoseStamped,
                    self._on_uav_fallback_pose,
                    queue_size=1,
                )
            )

    # -- callbacks ---------------------------------------------------------
    def _on_uav_odom(self, message):
        pose = pose_message_to_parts(message)
        with self._lock:
            self._uav_odom = pose
            self._uav_odom_wall_time = time.monotonic()

    def _on_uav_live_pose(self, message):
        pose = pose_message_to_parts(message)
        with self._lock:
            self._uav_live_pose = pose

    def _on_uav_fallback_pose(self, message):
        pose = pose_message_to_parts(message)
        frame = str(getattr(getattr(message, "header", None), "frame_id", "") or "")
        with self._lock:
            self._uav_fallback_pose = pose
            if frame:
                self._uav_fallback_frame_id = frame

    def _on_ugv_pose(self, message):
        pose = pose_message_to_parts(message)
        with self._lock:
            self._ugv_pose = pose

    # -- pose selection ----------------------------------------------------
    def _select_uav_pose(self, now_wall):
        """Return ``(pos, quat, remove_pitch_rad)`` for the UAV or ``None``."""
        with self._lock:
            odom = self._uav_odom
            odom_age = now_wall - self._uav_odom_wall_time
            if odom is not None and odom_age <= self.UAV_ODOM_FALLBACK_TIMEOUT_S:
                return odom[0], odom[1], 0.0
            if self._uav_live_pose is not None:
                return (
                    self._uav_live_pose[0],
                    self._uav_live_pose[1],
                    self.uav_pose_pitch_compensation_rad,
                )
        return None

    def _select_uav_fallback(self):
        with self._lock:
            if self._uav_fallback_pose is None:
                return None
            return (
                self._uav_fallback_pose[0],
                self._uav_fallback_pose[1],
                self._uav_fallback_frame_id,
            )

    def _select_ugv_pose(self):
        with self._lock:
            return self._ugv_pose

    # -- marker assembly ---------------------------------------------------
    def _point_msg(self, values):
        point = self._Point()
        point.x, point.y, point.z = (float(v) for v in values)
        return point

    def _spec_to_marker(self, spec, marker_id, stamp, frame_id=None):
        marker = self._Marker()
        marker.header.frame_id = self.frame_id if frame_id is None else frame_id
        marker.header.stamp = stamp
        marker.ns = spec["ns"]
        marker.id = int(marker_id)
        marker.type = {
            "cube": self._Marker.CUBE,
            "cylinder": self._Marker.CYLINDER,
            "sphere": self._Marker.SPHERE,
            "arrow": self._Marker.ARROW,
        }[spec["shape"]]
        marker.action = self._Marker.ADD

        marker.pose.position = self._point_msg(spec["world_pos"])
        quat = self._Quaternion()
        (quat.x, quat.y, quat.z, quat.w) = (
            float(v) for v in spec["world_quat_xyzw"]
        )
        marker.pose.orientation = quat

        scale = self._Vector3()
        scale.x, scale.y, scale.z = (float(v) for v in spec["size"])
        marker.scale = scale

        color = self._ColorRGBA()
        color.r, color.g, color.b, color.a = (float(v) for v in spec["rgba"])
        marker.color = color

        if spec["shape"] == "arrow":
            marker.points = [
                self._point_msg(point)
                for point in spec.get("world_points", [])
            ]

        return marker

    def build_markers(self, stamp=None):
        """Build the ``MarkerArray`` content for the current robot positions."""
        if stamp is None:
            stamp = self._rospy.Time(0)

        markers = []
        uav_base = getattr(self, "_uav_base_specs", None)
        if uav_base is None:
            uav_base = build_uav_model_specs(self.uav_scale)
        ugv_base = getattr(self, "_ugv_base_specs", None)
        if ugv_base is None:
            ugv_base = build_ugv_model_specs(self.ugv_scale)

        uav_pose = self._select_uav_pose(time.monotonic())
        if uav_pose is not None:
            uav_specs = transform_model_specs(
                uav_base,
                uav_pose[0], uav_pose[1], remove_pitch_rad=uav_pose[2],
            )
            markers.extend(
                self._spec_to_marker(spec, index, stamp)
                for index, spec in enumerate(uav_specs)
            )
        else:
            fallback = self._select_uav_fallback()
            if fallback is not None:
                uav_specs = transform_model_specs(
                    uav_base, fallback[0], fallback[1], remove_pitch_rad=0.0
                )
                markers.extend(
                    self._spec_to_marker(
                        spec, index, stamp, frame_id=fallback[2]
                    )
                    for index, spec in enumerate(uav_specs)
                )

        ugv_pose = self._select_ugv_pose()
        if ugv_pose is not None:
            ugv_specs = transform_model_specs(
                ugv_base, ugv_pose[0], ugv_pose[1],
            )
            markers.extend(
                self._spec_to_marker(spec, index, stamp)
                for index, spec in enumerate(ugv_specs)
            )

        return markers

    def publish_once(self):
        """Publish one MarkerArray; no-op while RViz has no subscription."""
        if self._markers_pub.get_num_connections() == 0:
            return False
        markers = self.build_markers(self._rospy.Time(0))
        if not markers:
            return False
        array = self._MarkerArray()
        array.markers = markers
        self._markers_pub.publish(array)
        return True

    # -- main loop ---------------------------------------------------------
    def spin(self):
        """Wall-clock loop; ``stop_event.wait`` is immune to sim-time jumps."""
        period = 1.0 / self.max_rate_hz
        while not self.stop_event.is_set() and not self._rospy.is_shutdown():
            try:
                self.publish_once()
            except Exception as exc:  # keep the node alive across publisher races
                self._rospy.logwarn_throttle(
                    5.0, "rviz_robot_markers publish failed: %s" % (exc,)
                )
            self.stop_event.wait(period)


def main(argv=None):
    """ROS entry point (all ROS imports happen here)."""
    import rospy

    rospy.init_node(
        "rviz_robot_markers", argv=argv, anonymous=False, disable_signals=True
    )
    node = RvizRobotMarkersNode()

    def _handle_stop(_signum, _frame):
        node.stop_event.set()

    for signal_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, signal_name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _handle_stop)
        except (ValueError, OSError):
            pass

    rospy.on_shutdown(node.stop_event.set)
    node.spin()
    node.stop_event.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())