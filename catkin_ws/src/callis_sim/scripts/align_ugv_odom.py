#!/usr/bin/env python3
"""Align Gazebo's world frame with robot_localization's odometry frame.

The node waits for the UGV (Husky by default) to stand still, then estimates

    T_map_odom = T_world_base * inv(T_odom_base)

from a synchronized pair of Gazebo model states and filtered odometry.  The
result is published as a static ``world_frame -> odom_frame`` transform.  If
the robot never becomes stationary, the node falls back to the configured
spawn pose after ``~align_timeout_s``.

Only the ROS-specific imports live inside ``main()`` / ``UgvOdomAligner`` so
the rigid-transform helpers below can be unit-tested without ROS installed.
"""

import copy
import math
import threading

import numpy as np


# ---------------------------------------------------------------------------
# Pure geometry helpers (no ROS imports)
# ---------------------------------------------------------------------------


def normalize_quaternion(quaternion):
    """Return a unit quaternion in ROS order ``(x, y, z, w)``."""
    q = np.asarray(quaternion, dtype=float).reshape(-1)
    if q.size != 4:
        raise ValueError("quaternion must have 4 elements (x, y, z, w)")
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("quaternion is zero or contains non-finite values")
    return q / norm


def quaternion_to_matrix(quaternion):
    """Convert a quaternion ``(x, y, z, w)`` to a 4x4 homogeneous matrix."""
    x, y, z, w = normalize_quaternion(quaternion)

    matrix = np.eye(4, dtype=float)
    matrix[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    matrix[0, 1] = 2.0 * (x * y - z * w)
    matrix[0, 2] = 2.0 * (x * z + y * w)
    matrix[1, 0] = 2.0 * (x * y + z * w)
    matrix[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    matrix[1, 2] = 2.0 * (y * z - x * w)
    matrix[2, 0] = 2.0 * (x * z - y * w)
    matrix[2, 1] = 2.0 * (y * z + x * w)
    matrix[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return matrix


def matrix_to_quaternion(matrix):
    """Convert a 3x3 rotation or 4x4 homogeneous matrix to ``(x, y, z, w)``.

    The returned quaternion is normalized and has a non-negative ``w`` so the
    result is deterministic.  A quaternion and its negation represent the same
    rotation, so callers should compare rotations rather than raw signs.
    """
    array = np.asarray(matrix, dtype=float)
    if array.shape == (4, 4):
        rotation = array[:3, :3]
    elif array.shape == (3, 3):
        rotation = array
    else:
        raise ValueError("matrix must have shape (3, 3) or (4, 4)")

    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        w = (rotation[2, 1] - rotation[1, 2]) / scale
        x = 0.25 * scale
        y = (rotation[0, 1] + rotation[1, 0]) / scale
        z = (rotation[0, 2] + rotation[2, 0]) / scale
    elif rotation[1, 1] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        w = (rotation[0, 2] - rotation[2, 0]) / scale
        x = (rotation[0, 1] + rotation[1, 0]) / scale
        y = 0.25 * scale
        z = (rotation[1, 2] + rotation[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        w = (rotation[1, 0] - rotation[0, 1]) / scale
        x = (rotation[0, 2] + rotation[2, 0]) / scale
        y = (rotation[1, 2] + rotation[2, 1]) / scale
        z = 0.25 * scale

    quaternion = normalize_quaternion((x, y, z, w))
    if quaternion[3] < 0.0:
        quaternion = -quaternion
    return quaternion


def quaternion_from_yaw(yaw):
    """Return a planar quaternion for a yaw angle in radians."""
    half_yaw = 0.5 * float(yaw)
    return np.array([0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw)], dtype=float)


def yaw_from_quaternion(quaternion):
    """Extract the planar yaw angle in radians from ``(x, y, z, w)``."""
    x, y, z, w = normalize_quaternion(quaternion)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(angle):
    """Wrap an angle to the interval ``[-pi, pi]``."""
    return math.atan2(math.sin(float(angle)), math.cos(float(angle)))


def _vector_size(value, size):
    try:
        array = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return False
    return array.size == size and bool(np.all(np.isfinite(array)))


def _extract_xyz(value):
    if all(hasattr(value, attr) for attr in ("x", "y", "z")):
        return (float(value.x), float(value.y), float(value.z))
    return value


def _extract_xyzw(value):
    if all(hasattr(value, attr) for attr in ("x", "y", "z", "w")):
        return (float(value.x), float(value.y), float(value.z), float(value.w))
    return value


def _compose_pose(position, orientation):
    translation = np.asarray(_extract_xyz(position), dtype=float).reshape(-1)
    if translation.size != 3:
        raise ValueError("position must have 3 elements (x, y, z)")
    if not np.all(np.isfinite(translation)):
        raise ValueError("position contains non-finite values")

    matrix = quaternion_to_matrix(_extract_xyzw(orientation))
    matrix[:3, 3] = translation
    return matrix


def pose_to_matrix(pose):
    """Convert a pose-like value to a 4x4 homogeneous matrix.

    Supported inputs are:
      * an existing 3x3 rotation or 4x4 homogeneous matrix;
      * a ``(position, orientation)`` pair where position has 3 elements and
        orientation is a quaternion in ``(x, y, z, w)`` order;
      * a flat 7-vector ``(x, y, z, qx, qy, qz, qw)``;
      * a ROS-style object exposing ``position`` + ``orientation`` or
        ``translation`` + ``rotation`` (no ROS message classes are imported).
    """
    if isinstance(pose, dict):
        if "position" in pose and "orientation" in pose:
            return _compose_pose(pose["position"], pose["orientation"])

    position = getattr(pose, "position", None)
    orientation = getattr(pose, "orientation", None)
    if position is not None and orientation is not None:
        return _compose_pose(position, orientation)

    translation = getattr(pose, "translation", None)
    rotation = getattr(pose, "rotation", None)
    if translation is not None and rotation is not None:
        return _compose_pose(translation, rotation)

    if isinstance(pose, (tuple, list)) and len(pose) == 2:
        if _vector_size(pose[0], 3) and _vector_size(pose[1], 4):
            return _compose_pose(pose[0], pose[1])

    array = np.asarray(pose, dtype=float)
    if array.shape == (4, 4):
        matrix = np.array(array, dtype=float, copy=True)
        if not np.all(np.isfinite(matrix)):
            raise ValueError("homogeneous matrix contains non-finite values")
        return matrix
    if array.shape == (3, 3):
        matrix = np.eye(4, dtype=float)
        matrix[:3, :3] = array
        return matrix
    if array.shape == (7,):
        return _compose_pose(array[:3], array[3:])

    raise TypeError(
        "unsupported pose type; expected a 4x4 matrix, a (position, quaternion) "
        "pair, a flat 7-vector, or a pose-like object"
    )


def matrix_to_pose(matrix):
    """Convert a 4x4 transform to ``(position_xyz, quaternion_xyzw)``."""
    transform = np.asarray(matrix, dtype=float)
    if transform.shape != (4, 4):
        raise ValueError("transform must have shape (4, 4)")
    return transform[:3, 3].copy(), matrix_to_quaternion(transform)


def pose_to_components(pose):
    """Return ``(position_xyz, quaternion_xyzw)`` for any supported pose."""
    return matrix_to_pose(pose_to_matrix(pose))


def compute_map_to_odom_transform(world_pose, odom_pose, *args):
    """Return ``T_map_odom = T_world_base * inv(T_odom_base)``.

    ``world_pose`` and ``odom_pose`` may use any representation accepted by
    :func:`pose_to_matrix`.  For convenience the four-argument form
    ``(world_position, world_orientation, odom_position, odom_orientation)``
    is also accepted.
    """
    if args:
        if len(args) != 2:
            raise TypeError("expected 2 poses or 4 position/orientation arguments")
        world_position, world_orientation = world_pose, odom_pose
        odom_position, odom_orientation = args
        world_matrix = pose_to_matrix((world_position, world_orientation))
        odom_matrix = pose_to_matrix((odom_position, odom_orientation))
    else:
        world_matrix = pose_to_matrix(world_pose)
        odom_matrix = pose_to_matrix(odom_pose)

    return world_matrix @ np.linalg.inv(odom_matrix)


def _apply_transform(transform, position, orientation):
    translation = np.asarray(_extract_xyz(position), dtype=float).reshape(-1)
    if translation.size != 3:
        raise ValueError("position must have 3 elements")
    rotation = np.asarray(transform, dtype=float)[:3, :3]
    quaternion = normalize_quaternion(_extract_xyzw(orientation))

    mapped_position = rotation @ translation + np.asarray(transform, dtype=float)[:3, 3]
    mapped_rotation = rotation @ quaternion_to_matrix(quaternion)[:3, :3]
    mapped_quaternion = matrix_to_quaternion(mapped_rotation)
    return mapped_position, mapped_quaternion


def _replace_pose(pose, position, quaternion):
    """Best-effort replacement of a pose-like object's fields."""
    try:
        result = copy.deepcopy(pose)
    except Exception:
        return position, quaternion

    if hasattr(result, "position") and hasattr(result, "orientation"):
        try:
            result.position.x = float(position[0])
            result.position.y = float(position[1])
            result.position.z = float(position[2])
            result.orientation.x = float(quaternion[0])
            result.orientation.y = float(quaternion[1])
            result.orientation.z = float(quaternion[2])
            result.orientation.w = float(quaternion[3])
            return result
        except (AttributeError, TypeError, ValueError):
            return position, quaternion

    if hasattr(result, "translation") and hasattr(result, "rotation"):
        try:
            result.translation.x = float(position[0])
            result.translation.y = float(position[1])
            result.translation.z = float(position[2])
            result.rotation.x = float(quaternion[0])
            result.rotation.y = float(quaternion[1])
            result.rotation.z = float(quaternion[2])
            result.rotation.w = float(quaternion[3])
            return result
        except (AttributeError, TypeError, ValueError):
            return position, quaternion

    return position, quaternion


def transform_pose(transform, pose, orientation=None):
    """Apply a 4x4 transform to a pose.

    With two arguments ``pose`` may be a matrix, a pose-like object, a flat
    7-vector, or a ``(position, quaternion)`` pair.  The result mirrors the
    input form: a matrix in, a matrix out; a pose object in, a pose object out;
    otherwise ``(position_xyz, quaternion_xyzw)``.

    With three arguments call ``transform_pose(T, position, quaternion)`` to
    receive ``(position_xyz, quaternion_xyzw)`` directly.
    """
    transform_matrix = np.asarray(transform, dtype=float)
    if transform_matrix.shape != (4, 4):
        raise ValueError("transform must have shape (4, 4)")

    if orientation is not None:
        return _apply_transform(transform_matrix, pose, orientation)

    if isinstance(pose, (tuple, list)) and len(pose) == 2:
        if _vector_size(pose[0], 3) and _vector_size(pose[1], 4):
            return _apply_transform(transform_matrix, pose[0], pose[1])

    position = getattr(pose, "position", None)
    orientation = getattr(pose, "orientation", None)
    if position is not None and orientation is not None:
        mapped_position, mapped_quaternion = _apply_transform(
            transform_matrix, position, orientation
        )
        return _replace_pose(pose, mapped_position, mapped_quaternion)

    translation = getattr(pose, "translation", None)
    rotation = getattr(pose, "rotation", None)
    if translation is not None and rotation is not None:
        mapped_position, mapped_quaternion = _apply_transform(
            transform_matrix, translation, rotation
        )
        return _replace_pose(pose, mapped_position, mapped_quaternion)

    array = np.asarray(pose, dtype=float)
    if array.shape == (4, 4):
        return transform_matrix @ array
    if array.shape == (7,):
        mapped_position, mapped_quaternion = _apply_transform(
            transform_matrix, array[:3], array[3:]
        )
        return np.concatenate((mapped_position, mapped_quaternion))

    raise TypeError(
        "unsupported pose type; expected a 4x4 matrix, a (position, quaternion) "
        "pair, a flat 7-vector, or a pose-like object"
    )


# Common aliases, useful for callers coming from tf.transformations.
quat_to_matrix = quaternion_to_matrix
matrix_to_quat = matrix_to_quaternion
quaternion_from_matrix = matrix_to_quaternion
matrix_from_quaternion = quaternion_to_matrix


# ---------------------------------------------------------------------------
# ROS 1 node
# ---------------------------------------------------------------------------


class UgvOdomAligner:
    """Collect a stationary sample and bridge odometry into the Gazebo map."""

    def __init__(self):
        import rospy
        import tf2_ros
        from gazebo_msgs.msg import ModelStates
        from geometry_msgs.msg import PoseStamped, TransformStamped
        from nav_msgs.msg import Odometry, Path

        self._rospy = rospy
        self._PoseStamped = PoseStamped
        self._TransformStamped = TransformStamped
        self._Path = Path

        self.world_frame = str(rospy.get_param("~world_frame", "callis_map"))
        self.odom_frame = str(rospy.get_param("~odom_frame", "odom"))
        self.gazebo_model = str(rospy.get_param("~gazebo_model", "husky"))
        self.model_states_topic = str(
            rospy.get_param("~model_states_topic", "/gazebo/model_states")
        )
        self.odom_topic = str(
            rospy.get_param("~odom_topic", "/odometry/filtered")
        )

        self.position_tolerance = max(
            0.0, float(rospy.get_param("~position_tolerance", 0.02))
        )
        self.angle_tolerance = math.radians(
            max(0.0, float(rospy.get_param("~angle_tolerance_deg", 2.0)))
        )
        self.sample_count = max(1, int(rospy.get_param("~sample_count", 10)))
        self.align_timeout_s = max(
            0.0, float(rospy.get_param("~align_timeout_s", 8.0))
        )
        self.data_timeout_s = max(
            0.0, float(rospy.get_param("~data_timeout_s", 1.0))
        )

        self.publish_rate_hz = float(rospy.get_param("~publish_rate_hz", 20.0))
        if not np.isfinite(self.publish_rate_hz) or self.publish_rate_hz <= 0.0:
            rospy.logwarn(
                "~publish_rate_hz must be positive; using the default 20.0 Hz"
            )
            self.publish_rate_hz = 20.0
        self.trajectory_min_distance = max(
            0.0, float(rospy.get_param("~trajectory_min_distance", 0.10))
        )

        self.spawn_x = float(rospy.get_param("~spawn_x", 0.0))
        self.spawn_y = float(rospy.get_param("~spawn_y", 0.0))
        self.spawn_z = float(rospy.get_param("~spawn_z", 0.0))
        # ROS convention: spawn_yaw is expressed in radians.
        self.spawn_yaw = float(rospy.get_param("~spawn_yaw", 0.0))
        # Optional world->callis_map origin offset (e.g., UAV GNSS ENU anchor at uav_x, uav_y).
        self.map_origin = np.array(
            [
                float(rospy.get_param("~map_origin_x", 0.0)),
                float(rospy.get_param("~map_origin_y", 0.0)),
                float(rospy.get_param("~map_origin_z", 0.0)),
            ],
            dtype=float,
        )

        self.pose_topic = str(
            rospy.get_param("~pose_topic", "/callis/ugv/pose")
        )
        self.trajectory_topic = str(
            rospy.get_param("~trajectory_topic", "/callis/ugv/trajectory")
        )
        self.continuous_correction = bool(
            rospy.get_param("~continuous_correction", False)
        )
        self.correction_noise_xy_m = max(
            0.0, float(rospy.get_param("~correction_noise_xy_m", 0.0))
        )
        self.correction_noise_yaw_rad = max(
            0.0, float(rospy.get_param("~correction_noise_yaw_rad", 0.0))
        )
        self._rng = np.random.default_rng(42)

        self._lock = threading.Lock()
        self._world_pose = None  # (gazebo pose, receipt time)
        self._odom_msg = None
        self._first_odom_pose = None
        self._odom_receipt_time = None
        self._odom_sequence = 0
        self._last_sampled_sequence = -1

        self._samples = []
        self._alignment_samples = 0
        self._map_to_odom = None
        self._aligned = False
        self._used_fallback = False
        self._start_time = None

        self._trajectory = self._Path()
        self._trajectory.header.frame_id = self.world_frame
        self._last_trajectory_position = None

        self._static_broadcaster = tf2_ros.StaticTransformBroadcaster()
        self._dynamic_broadcaster = tf2_ros.TransformBroadcaster()
        self._pose_publisher = rospy.Publisher(
            self.pose_topic, PoseStamped, queue_size=10
        )
        self._trajectory_publisher = rospy.Publisher(
            self.trajectory_topic, Path, queue_size=1
        )

        self._model_subscriber = rospy.Subscriber(
            self.model_states_topic,
            ModelStates,
            self._on_model_states,
            queue_size=1,
        )
        self._odom_subscriber = rospy.Subscriber(
            self.odom_topic,
            Odometry,
            self._on_odometry,
            queue_size=20,
        )

        # Sampling is timer-driven so Gazebo and odometry callbacks are always
        # paired with fresh data and the timeout advances even without input.
        self._align_timer = rospy.Timer(
            rospy.Duration(0.02), self._on_align_timer
        )
        self._publish_timer = rospy.Timer(
            rospy.Duration(1.0 / self.publish_rate_hz),
            self._on_publish_timer,
        )

        rospy.loginfo(
            "UGV odometry aligner waiting for model '%s' on %s and odometry on %s",
            self.gazebo_model,
            self.model_states_topic,
            self.odom_topic,
        )

    # -- subscriptions -----------------------------------------------------

    def _on_model_states(self, msg):
        try:
            index = list(msg.name).index(self.gazebo_model)
        except ValueError:
            with self._lock:
                self._world_pose = None
                self._samples = []
            self._rospy.logwarn_throttle(
                5.0,
                "Model '%s' is not present in %s",
                self.gazebo_model,
                self.model_states_topic,
            )
            return

        receipt_time = self._rospy.Time.now()
        with self._lock:
            self._world_pose = (msg.pose[index], receipt_time)

    def _on_odometry(self, msg):
        receipt_time = self._rospy.Time.now()
        with self._lock:
            if self._first_odom_pose is None:
                self._first_odom_pose = msg.pose.pose
            self._odom_msg = msg
            self._odom_receipt_time = receipt_time
            self._odom_sequence += 1

    # -- alignment ---------------------------------------------------------

    def _fresh_pair_locked(self, now):
        if self._world_pose is None or self._odom_msg is None:
            return None
        if self._odom_receipt_time is None:
            return None

        world_age = (now - self._world_pose[1]).to_sec()
        odom_age = (now - self._odom_receipt_time).to_sec()
        if not (
            -0.5 <= world_age <= self.data_timeout_s
            and -0.5 <= odom_age <= self.data_timeout_s
        ):
            return None
        return self._world_pose[0], self._odom_msg.pose.pose

    def _try_collect_sample_locked(self, now):
        if self._odom_sequence == self._last_sampled_sequence:
            return False
        self._last_sampled_sequence = self._odom_sequence

        pair = self._fresh_pair_locked(now)
        if pair is None:
            self._samples = []
            return False

        world_pose, odom_pose = pair
        try:
            world_position, world_quaternion = pose_to_components(world_pose)
            odom_position, odom_quaternion = pose_to_components(odom_pose)
        except (TypeError, ValueError):
            self._samples = []
            return False

        values = (world_position, world_quaternion, odom_position, odom_quaternion)
        if not all(np.all(np.isfinite(value)) for value in values):
            self._samples = []
            return False

        world_yaw = yaw_from_quaternion(world_quaternion)
        odom_yaw = yaw_from_quaternion(odom_quaternion)
        sample = (world_position, world_yaw, odom_position, odom_yaw)

        if not self._samples:
            self._samples.append(sample)
        else:
            reference = self._samples[0]
            world_moved = (
                float(np.linalg.norm(world_position - reference[0]))
                > self.position_tolerance
            )
            world_turned = (
                abs(wrap_angle(world_yaw - reference[1])) > self.angle_tolerance
            )
            odom_moved = (
                float(np.linalg.norm(odom_position - reference[2]))
                > self.position_tolerance
            )
            odom_turned = (
                abs(wrap_angle(odom_yaw - reference[3])) > self.angle_tolerance
            )

            if world_moved or world_turned or odom_moved or odom_turned:
                # Start a new stationary window with the current sample.
                self._samples = [sample]
            else:
                self._samples.append(sample)

        if len(self._samples) < self.sample_count:
            return False

        self._map_to_odom = compute_map_to_odom_transform(
            (world_position - self.map_origin, world_quaternion),
            (odom_position, odom_quaternion),
        )
        self._alignment_samples = len(self._samples)
        self._aligned = True
        return True

    def _fallback_transform_locked(self):
        spawn_matrix = pose_to_matrix(
            (
                (
                    self.spawn_x - float(self.map_origin[0]),
                    self.spawn_y - float(self.map_origin[1]),
                    self.spawn_z - float(self.map_origin[2]),
                ),
                quaternion_from_yaw(self.spawn_yaw),
            )
        )

        odom_matrix = np.eye(4, dtype=float)
        # Use the first odometry pose, not the latest one: the spawn pose
        # describes the robot at startup.  Using the latest pose after the
        # robot has moved would incorrectly pull the current base back to the
        # spawn point.
        if self._first_odom_pose is not None:
            try:
                odom_matrix = pose_to_matrix(self._first_odom_pose)
            except (TypeError, ValueError):
                self._rospy.logwarn(
                    "First odometry pose is invalid; using identity for the "
                    "fallback odometry pose"
                )

        return spawn_matrix @ np.linalg.inv(odom_matrix)

    def _on_align_timer(self, _event):
        now = self._rospy.Time.now()
        pending_transform = None
        used_fallback = False
        sample_count = 0

        with self._lock:
            if self._aligned:
                return

            if self._start_time is None:
                self._start_time = now
            elapsed = (now - self._start_time).to_sec()
            if elapsed < 0.0:
                # A simulated clock reset should restart the timeout window.
                self._start_time = now
                elapsed = 0.0

            self._try_collect_sample_locked(now)

            if not self._aligned and elapsed >= self.align_timeout_s:
                self._map_to_odom = self._fallback_transform_locked()
                self._aligned = True
                self._used_fallback = True
                self._alignment_samples = 0

            if self._aligned:
                pending_transform = self._map_to_odom.copy()
                used_fallback = self._used_fallback
                sample_count = self._alignment_samples

        if pending_transform is None:
            return

        if self.continuous_correction:
            self._publish_dynamic_transform(pending_transform, self._rospy.Time.now())
        else:
            self._publish_static_transform(pending_transform)
        if used_fallback:
            self._rospy.logwarn(
                "UGV odometry alignment timed out after %.2f s; using spawn "
                "fallback (x=%.3f, y=%.3f, z=%.3f, yaw=%.3f rad)",
                self.align_timeout_s,
                self.spawn_x,
                self.spawn_y,
                self.spawn_z,
                self.spawn_yaw,
            )
        else:
            self._rospy.loginfo(
                "UGV odometry aligned %s -> %s from %d stationary samples (continuous_correction=%s)",
                self.world_frame,
                self.odom_frame,
                sample_count,
                self.continuous_correction,
            )

    def _build_transform_msg(self, transform, stamp):
        position, quaternion = matrix_to_pose(transform)
        message = self._TransformStamped()
        message.header.stamp = stamp
        message.header.frame_id = self.world_frame
        message.child_frame_id = self.odom_frame
        message.transform.translation.x = float(position[0])
        message.transform.translation.y = float(position[1])
        message.transform.translation.z = float(position[2])
        message.transform.rotation.x = float(quaternion[0])
        message.transform.rotation.y = float(quaternion[1])
        message.transform.rotation.z = float(quaternion[2])
        message.transform.rotation.w = float(quaternion[3])
        return message

    def _publish_static_transform(self, transform):
        message = self._build_transform_msg(transform, self._rospy.Time.now())
        self._static_broadcaster.sendTransform(message)

    def _publish_dynamic_transform(self, transform, stamp):
        message = self._build_transform_msg(transform, stamp)
        self._dynamic_broadcaster.sendTransform(message)

    # -- publishing --------------------------------------------------------

    def _on_publish_timer(self, _event):
        now = self._rospy.Time.now()
        with self._lock:
            if not self._aligned or self._map_to_odom is None:
                return
            if self._odom_msg is None:
                return
            map_to_odom = self._map_to_odom.copy()
            odom_msg = self._odom_msg
            world_pose_entry = self._world_pose

        stamp = odom_msg.header.stamp
        if stamp == self._rospy.Time(0):
            stamp = now

        try:
            odom_position, odom_quaternion = pose_to_components(
                odom_msg.pose.pose
            )
            if self.continuous_correction and world_pose_entry is not None:
                world_pose, world_receipt = world_pose_entry
                world_age = (now - world_receipt).to_sec()
                if -0.5 <= world_age <= max(self.data_timeout_s, 1.0):
                    w_pos, w_quat = pose_to_components(world_pose)
                    w_yaw = yaw_from_quaternion(w_quat)
                    if self.correction_noise_xy_m > 0.0:
                        w_pos = w_pos.copy()
                        w_pos[0] += float(self._rng.normal(0.0, self.correction_noise_xy_m))
                        w_pos[1] += float(self._rng.normal(0.0, self.correction_noise_xy_m))
                    if self.correction_noise_yaw_rad > 0.0:
                        w_yaw = wrap_angle(
                            w_yaw + float(self._rng.normal(0.0, self.correction_noise_yaw_rad))
                        )
                    # Keep callis_map -> odom strictly horizontal (planar yaw) while preserving
                    # true ground height so Husky's wheels stay on z=0 in RViz and 3D scans level.
                    map_to_odom = compute_map_to_odom_transform(
                        (w_pos - self.map_origin, quaternion_from_yaw(w_yaw)),
                        (odom_position, quaternion_from_yaw(yaw_from_quaternion(odom_quaternion))),
                    )
                    with self._lock:
                        self._map_to_odom = map_to_odom.copy()
            if self.continuous_correction:
                self._publish_dynamic_transform(map_to_odom, stamp)
            position, quaternion = transform_pose(
                map_to_odom, odom_position, odom_quaternion
            )
        except (TypeError, ValueError):
            self._rospy.logwarn_throttle(
                2.0, "Cannot transform the latest odometry pose"
            )
            return

        if not (
            np.all(np.isfinite(position)) and np.all(np.isfinite(quaternion))
        ):
            return

        pose_message = self._PoseStamped()
        pose_message.header.stamp = stamp
        pose_message.header.frame_id = self.world_frame
        pose_message.pose.position.x = float(position[0])
        pose_message.pose.position.y = float(position[1])
        pose_message.pose.position.z = float(position[2])
        pose_message.pose.orientation.x = float(quaternion[0])
        pose_message.pose.orientation.y = float(quaternion[1])
        pose_message.pose.orientation.z = float(quaternion[2])
        pose_message.pose.orientation.w = float(quaternion[3])

        self._pose_publisher.publish(pose_message)

        with self._lock:
            if (
                self._last_trajectory_position is None
                or float(
                    np.linalg.norm(position - self._last_trajectory_position)
                )
                > self.trajectory_min_distance
            ):
                traj_pose = copy.deepcopy(pose_message)
                # Lift trajectory ribbon slightly above road/costmap for crisp RViz visibility.
                traj_pose.pose.position.z = max(float(position[2]), 0.32)
                self._trajectory.poses.append(traj_pose)
                self._last_trajectory_position = position.copy()
            self._trajectory.header.stamp = stamp
            self._trajectory.header.frame_id = self.world_frame
            trajectory = self._trajectory

        self._trajectory_publisher.publish(trajectory)


def main():
    import rospy

    rospy.init_node("align_ugv_odom")
    UgvOdomAligner()
    rospy.spin()


if __name__ == "__main__":
    main()