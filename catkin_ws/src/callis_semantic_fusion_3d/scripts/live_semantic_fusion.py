#!/usr/bin/env python3
"""Real-time incremental 3-D semantic fusion for the Callis live demo.

The core :class:`LiveSemanticMapEngine` is ROS-free and host-testable.
``main()`` imports ``rospy``/``sensor_msgs`` lazily and wires the engine to
FAST-LIO, the online RGB segmentation and odometry.

Geometry and semantics stay in the truth-free FAST-LIO ``camera_init`` frame.
``/Odometry`` supplies ``T_camera_init_lidar``.  ``T_lidar_camera`` is loaded
from ``sensor_frames.json`` with exactly the offline fusion convention::

    T_base_camera = T_base_rgb_camera_link @ T_rgb_camera_link_optical
    T_lidar_camera = inv(T_base_lidar) @ T_base_camera

The RGB mounting uses ``rpy`` (roll, pitch, yaw); the optical transform uses
``optical_quaternion_xyzw``.

``camera_init`` is the FAST-LIO init frame, which inherits the tilted
``upright_tilted`` MID-360 mount (20 deg nose-down).  To show the map level, the
node broadcasts a latched static ``callis_map -> camera_init`` TF built from
``T_base_lidar``; all live topics keep publishing in ``camera_init`` so RViz
rotates the whole session at once with no point-copy overhead::

    p_map = R_base_lidar @ p_camera_init + t_base_lidar
"""
from __future__ import annotations

import argparse
import bisect
from collections import OrderedDict, deque
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic_fusion_utils as fusion_utils
import semantic_projection_filters as proj_filters


FRAME_ID = "camera_init"
TRAJECTORY_MIN_STEP_M = 0.15
CAMERA_INFO_QUEUE = 60
SEMANTIC_PAIR_QUEUE = 12
FUSION_BACKLOG = 8


# ---------------------------------------------------------------------------
# Extrinsics (pure NumPy; no ROS)
# ---------------------------------------------------------------------------
def _quaternion_from_euler(roll, pitch, yaw):
    """Return ``[x, y, z, w]`` with the same convention as tf sxyz."""
    ai, aj, ak = 0.5 * float(roll), 0.5 * float(pitch), 0.5 * float(yaw)
    ci, si = math.cos(ai), math.sin(ai)
    cj, sj = math.cos(aj), math.sin(aj)
    ck, sk = math.cos(ak), math.sin(ak)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk
    return np.asarray([
        cj * sc - sj * cs,
        cj * ss + sj * cc,
        cj * cs - sj * sc,
        cj * cc + sj * ss,
    ], dtype=np.float64)


def _quaternion_matrix(quaternion_xyzw):
    """3x3 rotation for a quaternion, mirroring tf.transformations exactly."""
    quaternion = np.asarray(quaternion_xyzw, dtype=np.float64)
    if quaternion.shape != (4,):
        raise ValueError("quaternion must have four components x,y,z,w")
    norm_squared = float(np.dot(quaternion, quaternion))
    if norm_squared < 1e-15:
        return np.eye(3, dtype=np.float64)
    scaled = quaternion * math.sqrt(2.0 / norm_squared)
    outer = np.outer(scaled, scaled)
    return np.asarray([
        [1.0 - outer[1, 1] - outer[2, 2],
         outer[0, 1] - outer[2, 3],
         outer[0, 2] + outer[1, 3]],
        [outer[0, 1] + outer[2, 3],
         1.0 - outer[0, 0] - outer[2, 2],
         outer[1, 2] - outer[0, 3]],
        [outer[0, 2] - outer[1, 3],
         outer[1, 2] + outer[0, 3],
         1.0 - outer[0, 0] - outer[1, 1]],
    ], dtype=np.float64)


def _quaternion_from_matrix(rotation):
    """Return ``[x, y, z, w]`` for a 3x3 rotation (or 4x4 transform)."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape == (4, 4):
        matrix = matrix[:3, :3]
    if matrix.shape != (3, 3):
        raise ValueError("rotation must be a 3x3 matrix or 4x4 transform")
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(
            1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        w = (matrix[2, 1] - matrix[1, 2]) / scale
        x = 0.25 * scale
        y = (matrix[0, 1] + matrix[1, 0]) / scale
        z = (matrix[0, 2] + matrix[2, 0]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(
            1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        w = (matrix[0, 2] - matrix[2, 0]) / scale
        x = (matrix[0, 1] + matrix[1, 0]) / scale
        y = 0.25 * scale
        z = (matrix[1, 2] + matrix[2, 1]) / scale
    else:
        scale = math.sqrt(
            1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        w = (matrix[1, 0] - matrix[0, 1]) / scale
        x = (matrix[0, 2] + matrix[2, 0]) / scale
        y = (matrix[1, 2] + matrix[2, 1]) / scale
        z = 0.25 * scale
    quaternion = np.asarray([x, y, z, w], dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-15:
        return np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return quaternion / norm


def _transform(xyz, rotation=None, quaternion_xyzw=None, rpy=None):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = np.asarray(xyz, dtype=np.float64).reshape(3)
    if rpy is not None:
        rotation = _quaternion_matrix(_quaternion_from_euler(*rpy))
    elif quaternion_xyzw is not None:
        rotation = _quaternion_matrix(quaternion_xyzw)
    if rotation is None:
        rotation = np.eye(3, dtype=np.float64)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64)
    return transform


def load_sensor_frames(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"sensor frame config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8")), path


def _installation(config, section, name):
    profile = config[section]
    installations = profile.get("installations", {})
    selected = name or profile.get("default_installation")
    if selected not in installations:
        choices = ", ".join(sorted(installations)) or "<none>"
        raise ValueError(
            f"unknown {section} installation {selected!r}; choose from {choices}")
    return selected, {**profile, **installations[selected]}


def load_t_lidar_camera(sensor_frames, lidar_install="upright_tilted",
                        rgb_install="forward_down_30"):
    """Load ``T_lidar_camera`` with the exact offline fusion convention."""
    if isinstance(sensor_frames, dict):
        config = sensor_frames
    else:
        config, _ = load_sensor_frames(sensor_frames)
    _, lidar = _installation(config, "lidar", lidar_install)
    _, rgb = _installation(config, "rgb", rgb_install)
    t_base_lidar = _transform(lidar["xyz"], rpy=lidar["rpy"])
    t_base_rgb_link = _transform(rgb["xyz"], rpy=rgb["rpy"])
    t_rgb_link_optical = _transform(
        (0.0, 0.0, 0.0), quaternion_xyzw=rgb["optical_quaternion_xyzw"])
    t_base_camera = t_base_rgb_link @ t_rgb_link_optical
    return np.linalg.inv(t_base_lidar) @ t_base_camera


def load_base_lidar_transform(sensor_frames, lidar_install="upright_tilted"):
    """Load the 4x4 ``T_base_lidar`` (level map ``<-`` FAST-LIO init) transform.

    ``rpy`` is the sensor installation rotation relative to the level
    ``uav/base_link`` (``callis_map``) frame.  For the 20 deg nose-down
    ``upright_tilted`` MID-360 profile this removes the tilt seen in
    ``camera_init``::

        p_map = R_base_lidar @ p_camera_init + t_base_lidar
    """
    if isinstance(sensor_frames, dict):
        config = sensor_frames
    else:
        config, _ = load_sensor_frames(sensor_frames)
    _, lidar = _installation(config, "lidar", lidar_install)
    return _transform(lidar["xyz"], rpy=lidar["rpy"])


def default_sensor_frames():
    candidate = (Path(__file__).resolve().parents[2]
                 / "callis_sim" / "config" / "sensor_frames_low_alt.json")
    if candidate.is_file():
        return candidate
    try:
        import rospkg

        return Path(rospkg.RosPack().get_path("callis_sim")) / "config" / "sensor_frames_low_alt.json"
    except Exception:
        return candidate


def default_class_config():
    candidate = (Path(__file__).resolve().parents[2]
                 / "callis_road_segmentation" / "config"
                 / "semantic_classes_v1.json")
    if candidate.is_file():
        return candidate
    try:
        import rospkg

        return (Path(rospkg.RosPack().get_path("callis_road_segmentation"))
                / "config" / "semantic_classes_v1.json")
    except Exception:
        return candidate


# ---------------------------------------------------------------------------
# Incremental engine
# ---------------------------------------------------------------------------
_PACK_AXIS_BIAS = 1 << 20
_PACK_AXIS_MIN = -(1 << 20)
_PACK_AXIS_MAX = (1 << 20) - 1


def _pack_voxel_keys(keys_n3):
    """Encode [N, 3] int64 voxel keys into compact Python-hashable keys.

    Coordinates within [-2^20, 2^20 - 1] (covering +/-83 km at 0.08 m) pack
    into a single int64 scalar for ~5x faster dict construction and lookup;
    out-of-range coordinates fall back transparently to 3-int tuples.
    """
    keys = np.asarray(keys_n3, dtype=np.int64)
    if len(keys) == 0:
        return []
    if (
        int(keys.min()) >= _PACK_AXIS_MIN
        and int(keys.max()) <= _PACK_AXIS_MAX
    ):
        packed = (
            ((keys[:, 0] + _PACK_AXIS_BIAS) << 42)
            | ((keys[:, 1] + _PACK_AXIS_BIAS) << 21)
            | (keys[:, 2] + _PACK_AXIS_BIAS)
        )
        return packed.tolist()
    return [tuple(row) for row in keys.tolist()]


def build_voxel_index(voxel_keys):
    """Build a key -> row dict outside the node lock for O(1) map swaps."""
    packed = _pack_voxel_keys(voxel_keys)
    return dict(zip(packed, range(len(packed))))


class LiveSemanticMapEngine:
    """Incremental voxel map with soft per-class observations.

    Rows are keyed by integer ``(ix, iy, iz)`` cells of ``voxel_m`` metres and
    store a running centroid, point count, accumulated class scores, observed
    frame count, finalized label/confidence and the canonical taxonomy color.
    A cell remains Unknown until the configured evidence gates accept it.
    """

    def __init__(self, voxel_m=0.10, class_config=None, t_lidar_camera=None,
                 sensor_frames=None, lidar_install="upright_tilted",
                 rgb_install="forward_down_30", camera_max_depth_m=30.0,
                 z_buffer_tolerance_m=0.25, min_views=2,
                 min_confidence=0.35, single_view_min_confidence=0.75,
                 max_gap_ms=220.0, max_odoms=600, min_depth_m=0.02,
                 zbuf_dilate_px=0, boundary_erode_px=0,
                 weight_ref_range_m=20.0, denoise_isolated=False,
                 height_prior=False, odom_guard_enabled=True,
                 odom_z_min=-80.0, odom_z_max=80.0, odom_max_step_m=15.0,
                 scan_min_range_m=0.0, scan_max_range_m=0.0,
                 min_voxel_points=1):
        if voxel_m <= 0.0:
            raise ValueError("voxel_m must be positive")
        if camera_max_depth_m <= 0.0:
            raise ValueError("camera_max_depth_m must be positive")
        if z_buffer_tolerance_m < 0.0:
            raise ValueError("z_buffer_tolerance_m must be non-negative")
        if min_views < 1:
            raise ValueError("min_views must be positive")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be within [0, 1]")
        if not 0.0 <= single_view_min_confidence <= 1.0:
            raise ValueError("single_view_min_confidence must be within [0, 1]")
        if max_gap_ms < 0.0:
            raise ValueError("max_gap_ms must be non-negative")
        if max_odoms < 2:
            raise ValueError("max_odoms must be at least 2")
        if int(zbuf_dilate_px) < 0:
            raise ValueError("zbuf_dilate_px must be non-negative")
        if int(boundary_erode_px) < 0:
            raise ValueError("boundary_erode_px must be non-negative")
        if not math.isfinite(float(weight_ref_range_m)) or float(weight_ref_range_m) <= 0.0:
            raise ValueError("weight_ref_range_m must be a positive finite value")
        if not math.isfinite(float(scan_min_range_m)) or float(scan_min_range_m) < 0.0:
            raise ValueError("scan_min_range_m must be non-negative")
        if not math.isfinite(float(scan_max_range_m)) or float(scan_max_range_m) < 0.0:
            raise ValueError("scan_max_range_m must be non-negative")
        if float(scan_max_range_m) > 0.0 and float(scan_max_range_m) <= float(scan_min_range_m):
            raise ValueError("scan_max_range_m must exceed scan_min_range_m")
        if int(min_voxel_points) < 1:
            raise ValueError("min_voxel_points must be positive")

        self.voxel_m = float(voxel_m)
        self.camera_max_depth_m = float(camera_max_depth_m)
        self.z_buffer_tolerance_m = float(z_buffer_tolerance_m)
        self.min_views = int(min_views)
        self.min_confidence = float(min_confidence)
        self.single_view_min_confidence = float(single_view_min_confidence)
        self.max_gap_ns = int(round(float(max_gap_ms) * 1e6))
        self.min_depth_m = float(min_depth_m)
        self.max_odoms = int(max_odoms)
        self.zbuf_dilate_px = int(zbuf_dilate_px)
        self.boundary_erode_px = int(boundary_erode_px)
        self.weight_ref_range_m = float(weight_ref_range_m)
        self.denoise_isolated = bool(denoise_isolated)
        self.height_prior = bool(height_prior)
        self.scan_min_range_m = float(scan_min_range_m)
        self.scan_max_range_m = float(scan_max_range_m)
        self.min_voxel_points = int(min_voxel_points)
        self.odom_guard_enabled = bool(odom_guard_enabled)
        self.odom_z_min = float(odom_z_min)
        self.odom_z_max = float(odom_z_max)
        self.odom_max_step_m = max(1.0, float(odom_max_step_m))
        self.odom_diverged = False
        self.odom_divergence_reason = None
        self.rejected_odom_count = 0
        self.rejected_scan_count = 0

        class_path = class_config or default_class_config()
        if isinstance(class_path, dict):
            self.class_config = class_path
            self.class_config_path = None
            self.class_ids = self._trainable_ids(class_path)
        else:
            self.class_config, self.class_ids = fusion_utils.load_class_config(
                class_path)
            self.class_config_path = Path(class_path)
        self.num_classes = len(self.class_ids)
        self.class_to_column = {int(class_id): index
                                for index, class_id in enumerate(self.class_ids)}
        self.class_column = np.full(256, -1, dtype=np.int16)
        for class_id, column in self.class_to_column.items():
            self.class_column[class_id] = column

        palette = fusion_utils.class_palette(self.class_config)
        self._palette = np.zeros((256, 3), dtype=np.uint8)
        self._palette[:, :] = np.asarray(palette.get(0, [100, 116, 139]),
                                         dtype=np.uint8)
        for class_id, color in palette.items():
            self._palette[int(class_id)] = np.asarray(color, dtype=np.uint8)

        if t_lidar_camera is None:
            if sensor_frames is None:
                sensor_frames = default_sensor_frames()
            t_lidar_camera = load_t_lidar_camera(
                sensor_frames, lidar_install=lidar_install,
                rgb_install=rgb_install)
        self.t_lidar_camera = np.asarray(
            t_lidar_camera, dtype=np.float64).reshape(4, 4)
        if not np.allclose(self.t_lidar_camera[3], [0.0, 0.0, 0.0, 1.0]):
            raise ValueError("t_lidar_camera must be a homogeneous 4x4 transform")

        self._capacity = 0
        self._n = 0
        self._xyz = np.empty((0, 3), dtype=np.float64)
        self._keys = np.empty((0, 3), dtype=np.int64)
        self._counts = np.empty(0, dtype=np.uint32)
        self._scores = np.empty((0, self.num_classes), dtype=np.float32)
        self._votes = np.empty((0, self.num_classes), dtype=np.uint16)
        self._observations = np.empty(0, dtype=np.uint32)
        self._labels = np.empty(0, dtype=np.uint8)
        self._confidence = np.empty(0, dtype=np.float32)
        self._colors = np.empty((0, 3), dtype=np.uint8)
        self._index = {}

        self._odoms = []
        self._odom_stamps = []
        self.fused_frames = 0
        self.last_fusion_ms = 0.0
        self.last_fusion_stamp_ns = 0

    @staticmethod
    def _trainable_ids(config):
        rows = [row for row in config["classes"] if row.get("trainable")]
        rows.sort(key=lambda row: int(row.get("train_index", 0)))
        class_ids = [int(row["id"]) for row in rows]
        if not class_ids:
            raise ValueError("class config has no trainable classes")
        return class_ids

    # -- accessors ----------------------------------------------------------
    @property
    def voxel_count(self):
        return self._n

    @property
    def odom_count(self):
        return len(self._odoms)

    @property
    def xyz(self):
        return self._xyz[:self._n].copy()

    @property
    def labels(self):
        return self._labels[:self._n].copy()

    @property
    def semantic_ids(self):
        return self._labels[:self._n].copy()

    @property
    def confidence(self):
        return self._confidence[:self._n].copy()

    @property
    def confidences(self):
        return self._confidence[:self._n].copy()

    @property
    def observations(self):
        return self._observations[:self._n].copy()

    @property
    def point_counts(self):
        return self._counts[:self._n].copy()

    @property
    def class_scores(self):
        return self._scores[:self._n].copy()

    @property
    def class_votes(self):
        return self._votes[:self._n].copy()

    @property
    def colors(self):
        return self._colors[:self._n].copy()

    def voxel_keys(self):
        return self._keys[:self._n].copy()

    # -- storage ------------------------------------------------------------
    def _ensure_capacity(self, required):
        if required <= self._capacity:
            return
        capacity = max(required, max(1024, self._capacity * 2))
        xyz = np.empty((capacity, 3), dtype=np.float64)
        keys = np.empty((capacity, 3), dtype=np.int64)
        counts = np.empty(capacity, dtype=np.uint32)
        scores = np.zeros((capacity, self.num_classes), dtype=np.float32)
        votes = np.zeros((capacity, self.num_classes), dtype=np.uint16)
        observations = np.empty(capacity, dtype=np.uint32)
        labels = np.empty(capacity, dtype=np.uint8)
        confidence = np.empty(capacity, dtype=np.float32)
        colors = np.empty((capacity, 3), dtype=np.uint8)
        if self._n:
            xyz[:self._n] = self._xyz[:self._n]
            keys[:self._n] = self._keys[:self._n]
            counts[:self._n] = self._counts[:self._n]
            scores[:self._n] = self._scores[:self._n]
            votes[:self._n] = self._votes[:self._n]
            observations[:self._n] = self._observations[:self._n]
            labels[:self._n] = self._labels[:self._n]
            confidence[:self._n] = self._confidence[:self._n]
            colors[:self._n] = self._colors[:self._n]
        self._xyz, self._keys, self._counts = xyz, keys, counts
        self._scores, self._observations = scores, observations
        self._votes = votes
        self._labels, self._confidence = labels, confidence
        self._colors = colors
        self._capacity = capacity

    def filter_scan_range(self, xyz_array, sensor_origin_xyz):
        """Crop scan points to ``[scan_min_range_m, scan_max_range_m]`` from origin."""
        points = np.asarray(xyz_array, dtype=np.float64)
        if points.size == 0 or sensor_origin_xyz is None:
            return points
        if self.scan_min_range_m <= 0.0 and self.scan_max_range_m <= 0.0:
            return points
        origin = np.asarray(sensor_origin_xyz, dtype=np.float64).reshape(3)
        diff = points[:, :3] - origin
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        keep = np.ones(len(points), dtype=bool)
        if self.scan_min_range_m > 0.0:
            keep &= dist_sq >= (self.scan_min_range_m * self.scan_min_range_m)
        if self.scan_max_range_m > 0.0:
            keep &= dist_sq <= (self.scan_max_range_m * self.scan_max_range_m)
        return points if np.all(keep) else points[keep]

    def add_scan(self, xyz_array, sensor_origin_xyz=None):
        """Merge one registered scan; return the number of new voxels.

        ``np.unique`` performs the key reduction and ``bincount`` the sums, so
        a ~1000-point scan stays well under the 2 ms demo budget.
        """
        if self.odom_guard_enabled and self.odom_diverged:
            self.rejected_scan_count += 1
            return 0
        points = np.asarray(xyz_array, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError("xyz_array must have shape [N, >=3]")
        points = points[:, :3]
        finite = np.isfinite(points).all(axis=1)
        if self.odom_guard_enabled:
            finite &= (
                (points[:, 2] >= self.odom_z_min - 15.0)
                & (points[:, 2] <= self.odom_z_max + 35.0)
                & (np.abs(points[:, 0]) <= 1500.0)
                & (np.abs(points[:, 1]) <= 1500.0)
            )
        if not np.all(finite):
            points = points[finite]
        if sensor_origin_xyz is not None and len(points):
            points = self.filter_scan_range(points, sensor_origin_xyz)
        if not len(points):
            return 0
        keys = np.floor(points / self.voxel_m).astype(np.int64)
        unique_keys, inverse, counts = np.unique(
            keys, axis=0, return_inverse=True, return_counts=True)
        sums = np.empty((len(unique_keys), 3), dtype=np.float64)
        for axis in range(3):
            sums[:, axis] = np.bincount(
                inverse, weights=points[:, axis], minlength=len(unique_keys))
        packed_keys = _pack_voxel_keys(unique_keys)
        index_get = self._index.get
        rows = np.fromiter(
            (index_get(key, -1) for key in packed_keys),
            dtype=np.int64, count=len(unique_keys))
        existing = rows >= 0
        new_mask = ~existing
        new_count = int(np.count_nonzero(new_mask))
        if new_count:
            self._ensure_capacity(self._n + new_count)
        if np.any(existing):
            row = rows[existing]
            added = counts[existing].astype(np.uint32)
            old_count = self._counts[row].astype(np.float64)
            total = old_count + added
            self._xyz[row] = (
                self._xyz[row] * old_count[:, None] + sums[existing]) / total[:, None]
            self._counts[row] = total.astype(np.uint32)
        if new_count:
            start = self._n
            stop = start + new_count
            new_keys = unique_keys[new_mask]
            self._xyz[start:stop] = sums[new_mask] / counts[new_mask, None]
            self._keys[start:stop] = new_keys
            self._counts[start:stop] = counts[new_mask].astype(np.uint32)
            self._scores[start:stop] = 0.0
            self._votes[start:stop] = 0
            self._observations[start:stop] = 0
            self._labels[start:stop] = 0
            self._confidence[start:stop] = 0.0
            self._colors[start:stop] = self._palette[0]
            new_packed = [packed_keys[i] for i in np.flatnonzero(new_mask)]
            self._index.update(zip(new_packed, range(start, stop)))
            self._n = stop
        return new_count

    # -- odometry -----------------------------------------------------------
    def check_odom_sane(self, stamp_ns, position_xyz):
        """Return ``(is_sane, reason)`` for an incoming odometry translation."""
        position = np.asarray(position_xyz, dtype=np.float64).reshape(3)
        if not np.isfinite(position).all():
            return False, "non_finite_odom"
        if not self.odom_guard_enabled:
            return True, None
        z = float(position[2])
        if z < self.odom_z_min or z > self.odom_z_max:
            return False, (
                f"odom_z_out_of_bounds:{z:.2f}m not in "
                f"[{self.odom_z_min:.1f}, {self.odom_z_max:.1f}]"
            )
        if abs(float(position[0])) > 1500.0 or abs(float(position[1])) > 1500.0:
            return False, (
                f"odom_xy_out_of_bounds:({position[0]:.1f},{position[1]:.1f})"
            )
        if self._odoms:
            prev_stamp, prev_pos, _ = self._odoms[-1]
            dt_s = abs(int(stamp_ns) - int(prev_stamp)) * 1e-9
            step_m = float(np.linalg.norm(position - prev_pos))
            if step_m > self.odom_max_step_m and (dt_s <= 1.5 or step_m > 50.0):
                return False, (
                    f"odom_jump:{step_m:.2f}m in {dt_s:.3f}s "
                    f"(limit={self.odom_max_step_m:.1f}m)"
                )
        return True, None

    def add_odom(self, stamp_ns, position_xyz, quat_xyzw):
        """Insert a pose into the bounded, timestamp-sorted ring buffer.

        Returns ``True`` when accepted, or ``False`` if rejected by the
        odometry divergence guard.
        """
        stamp = int(stamp_ns)
        position = np.asarray(position_xyz, dtype=np.float64).reshape(3)
        quaternion = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
        norm = float(np.linalg.norm(quaternion))
        if not np.isfinite(position).all() or not math.isfinite(norm) or norm < 1e-12:
            raise ValueError("odometry position/quaternion must be finite")
        if self.odom_guard_enabled:
            sane, reason = self.check_odom_sane(stamp, position)
            if not sane:
                self.odom_diverged = True
                if self.odom_divergence_reason is None:
                    self.odom_divergence_reason = reason
                self.rejected_odom_count += 1
                return False
        quaternion = quaternion / norm
        item = (stamp, position, quaternion)
        if self._odom_stamps and stamp == self._odom_stamps[-1]:
            self._odoms[-1] = item
            return True
        if not self._odom_stamps or stamp > self._odom_stamps[-1]:
            self._odom_stamps.append(stamp)
            self._odoms.append(item)
        else:
            index = bisect.bisect_left(self._odom_stamps, stamp)
            if index < len(self._odom_stamps) and self._odom_stamps[index] == stamp:
                self._odoms[index] = item
                return True
            self._odom_stamps.insert(index, stamp)
            self._odoms.insert(index, item)
        overflow = len(self._odoms) - self.max_odoms
        if overflow > 0:
            del self._odoms[:overflow]
            del self._odom_stamps[:overflow]
        return True

    @staticmethod
    def _slerp(quat0, quat1, alpha):
        q0 = np.asarray(quat0, dtype=np.float64)
        q1 = np.asarray(quat1, dtype=np.float64)
        q0 = q0 / np.linalg.norm(q0)
        q1 = q1 / np.linalg.norm(q1)
        dot = float(np.dot(q0, q1))
        if dot < 0.0:
            q1 = -q1
            dot = -dot
        dot = min(1.0, max(-1.0, dot))
        if dot > 0.9995:
            result = q0 + alpha * (q1 - q0)
            return result / np.linalg.norm(result)
        theta0 = math.acos(dot)
        sin_theta0 = math.sin(theta0)
        return ((math.sin((1.0 - alpha) * theta0) * q0
                 + math.sin(alpha * theta0) * q1) / sin_theta0)

    def _interpolate_odom(self, stamp_ns):
        """Return ``(T_camera_init_lidar, (stamp0, stamp1))`` or ``None``."""
        if not self._odoms:
            return None
        stamp = int(stamp_ns)
        stamps = self._odom_stamps
        index = bisect.bisect_left(stamps, stamp)
        if index < len(stamps) and stamps[index] == stamp:
            _, position, quaternion = self._odoms[index]
            return _transform(position, quaternion_xyzw=quaternion), (stamp, stamp)
        if index == 0:
            first_stamp, position, quaternion = self._odoms[0]
            if first_stamp - stamp > self.max_gap_ns:
                return None
            return (_transform(position, quaternion_xyzw=quaternion),
                    (first_stamp, first_stamp))
        if index == len(stamps):
            last_stamp, position, quaternion = self._odoms[-1]
            if stamp - last_stamp > self.max_gap_ns:
                return None
            return (_transform(position, quaternion_xyzw=quaternion),
                    (last_stamp, last_stamp))
        stamp0, position0, quat0 = self._odoms[index - 1]
        stamp1, position1, quat1 = self._odoms[index]
        if stamp1 - stamp0 > self.max_gap_ns:
            return None
        span = float(stamp1 - stamp0)
        alpha = 0.0 if span <= 0.0 else float(stamp - stamp0) / span
        position = (1.0 - alpha) * position0 + alpha * position1
        quaternion = self._slerp(quat0, quat1, alpha)
        return _transform(position, quaternion_xyzw=quaternion), (stamp0, stamp1)

    def interpolate_odom(self, stamp_ns):
        """Public pose interpolation; returns a 4x4 matrix or ``None``."""
        result = self._interpolate_odom(stamp_ns)
        return None if result is None else result[0].copy()

    # -- semantic fusion ----------------------------------------------------
    def fuse_semantic_frame(self, stamp_ns, class_ids_hw, confidence_u8_hw, K_3x3):
        """Project one semantic frame into the current incremental map.

        A voxel receives at most one vote per frame.  Only pixels whose class is
        one of the seven trainable taxonomy IDs and whose confidence clears
        ``min_confidence`` contribute.  Unknown/grass/ignore IDs (0/4/255) are
        never converted into evidence.
        """
        start = time.perf_counter()
        if self.odom_guard_enabled and self.odom_diverged:
            self.last_fusion_ms = (time.perf_counter() - start) * 1000.0
            return {
                "stamp_ns": int(stamp_ns), "accepted": False,
                "reason": f"odom diverged ({self.odom_divergence_reason})",
                "candidate_voxels": 0, "visible_voxels": 0,
                "voted_voxels": 0, "fusion_ms": self.last_fusion_ms,
                "fused_frames": self.fused_frames,
            }
        class_ids = np.asarray(class_ids_hw)
        confidence = np.asarray(confidence_u8_hw)
        if class_ids.ndim != 2 or confidence.shape != class_ids.shape:
            raise ValueError("class_ids_hw and confidence_u8_hw must share [H, W]")
        if class_ids.dtype != np.uint8:
            class_ids = class_ids.astype(np.uint8)
        if confidence.dtype != np.uint8:
            if np.issubdtype(confidence.dtype, np.floating):
                finite = np.isfinite(confidence)
                if np.any(confidence[finite] <= 1.0):
                    confidence = np.rint(np.clip(confidence, 0.0, 1.0) * 255.0)
                else:
                    confidence = np.rint(np.clip(confidence, 0.0, 255.0))
            confidence = confidence.astype(np.uint8)
        height, width = class_ids.shape
        k = np.asarray(K_3x3, dtype=np.float64).reshape(3, 3)
        interpolated = self._interpolate_odom(stamp_ns)
        if interpolated is None:
            self.last_fusion_ms = (time.perf_counter() - start) * 1000.0
            return {
                "stamp_ns": int(stamp_ns), "accepted": False,
                "reason": "no odometry within max_gap_ms",
                "candidate_voxels": 0, "visible_voxels": 0,
                "voted_voxels": 0, "fusion_ms": self.last_fusion_ms,
                "fused_frames": self.fused_frames,
            }
        t_camera_init_lidar, bracket = interpolated
        t_camera_init_camera = t_camera_init_lidar @ self.t_lidar_camera

        n = self._n
        if n:
            delta = self._xyz[:n] - t_camera_init_camera[:3, 3]
            squared_distance = np.einsum("ij,ij->i", delta, delta)
            candidate_mask = squared_distance <= self.camera_max_depth_m ** 2
            candidate_rows = np.flatnonzero(candidate_mask)
        else:
            candidate_rows = np.empty(0, dtype=np.int64)
        candidate_count = len(candidate_rows)

        voted_rows = np.empty(0, dtype=np.int64)
        visible_count = 0
        if candidate_count:
            rotation = t_camera_init_camera[:3, :3]
            camera_xyz = (self._xyz[candidate_rows]
                          - t_camera_init_camera[:3, 3]) @ rotation
            depth = camera_xyz[:, 2]
            distance = np.linalg.norm(camera_xyz, axis=1)
            valid = ((depth > self.min_depth_m)
                     & (depth < self.camera_max_depth_m)
                     & (distance >= self.min_depth_m)
                     & (distance <= self.camera_max_depth_m))
            if np.any(valid):
                rows = candidate_rows[valid]
                cam = camera_xyz[valid]
                z = depth[valid]
                u = np.rint(k[0, 0] * cam[:, 0] / z + k[0, 2]).astype(np.int32)
                v = np.rint(k[1, 1] * cam[:, 1] / z + k[1, 2]).astype(np.int32)
                inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
                rows, u, v, z = rows[inside], u[inside], v[inside], z[inside]
                if len(rows):
                    visible_count = len(rows)
                    if self.boundary_erode_px > 0:
                        class_ids = proj_filters.erode_semantic_boundaries(
                            class_ids, radius_px=self.boundary_erode_px)
                    keep = proj_filters.dilated_zbuffer_visibility(
                        u, v, z, height, width,
                        tolerance_m=self.z_buffer_tolerance_m,
                        dilate_radius_px=self.zbuf_dilate_px)
                    rows, u, v, z = rows[keep], u[keep], v[keep], z[keep]
                    predicted = class_ids[v, u]
                    pixel_confidence = confidence[v, u].astype(np.float32) / 255.0
                    columns = self.class_column[predicted]
                    valid_class = columns >= 0
                    valid_confidence = pixel_confidence >= self.min_confidence
                    keep = valid_class & valid_confidence
                    if self.height_prior and np.any(keep) and candidate_count >= 20:
                        local_ground_z = float(
                            np.percentile(self._xyz[candidate_rows, 2], 5.0)
                        )
                        h_ag = self._xyz[rows, 2] - local_ground_z
                        bad_ground = (
                            np.isin(predicted, (1, 5, 6)) & (h_ag > 2.5)
                        )
                        bad_vehicle = (predicted == 7) & (h_ag > 3.2)
                        keep = keep & ~(bad_ground | bad_vehicle)
                    if np.any(keep):
                        voted_rows = rows[keep]
                        columns = columns[keep].astype(np.int64)
                        weight = proj_filters.distance_vote_weight(
                            z[keep], ref_range_m=self.weight_ref_range_m)
                        scores = pixel_confidence[keep] * weight
                        self._scores[voted_rows, columns] += scores.astype(np.float32)
                        self._votes[voted_rows, columns] += 1
                        self._observations[voted_rows] += 1
                        labels, map_confidence, _ = (
                            fusion_utils.finalize_vote_labels(
                                self._votes[voted_rows],
                                self._scores[voted_rows],
                                self._observations[voted_rows],
                                self.class_ids,
                                self.min_views,
                                single_view_min_confidence=(
                                    self.single_view_min_confidence)))
                        self._labels[voted_rows] = labels
                        self._confidence[voted_rows] = map_confidence
                        self._colors[voted_rows] = self._palette[labels]
        self.fused_frames += 1
        self.last_fusion_ms = (time.perf_counter() - start) * 1000.0
        self.last_fusion_stamp_ns = int(stamp_ns)
        return {
            "stamp_ns": int(stamp_ns),
            "accepted": True,
            "candidate_voxels": candidate_count,
            "visible_voxels": visible_count,
            "voted_voxels": int(len(voted_rows)),
            "fusion_ms": self.last_fusion_ms,
            "fused_frames": self.fused_frames,
            "odom_bracket_ns": bracket,
        }

    # -- export -------------------------------------------------------------
    @staticmethod
    def pack_rgb_float32(colors):
        """Pack uint8 RGB as the float32 bit pattern expected by RViz RGB8."""
        colors = np.asarray(colors, dtype=np.uint8)
        if colors.ndim != 2 or colors.shape[1] != 3:
            raise ValueError("colors must have shape [N, 3]")
        packed = ((colors[:, 0].astype(np.uint32) << 16)
                  | (colors[:, 1].astype(np.uint32) << 8)
                  | colors[:, 2].astype(np.uint32))
        return packed.astype(np.uint32, copy=False).view(np.float32)

    def _export_mask(self, min_points=None):
        threshold = self.min_voxel_points if min_points is None else int(min_points)
        if threshold > 1 and self._n > 0:
            return self._counts[:self._n] >= np.uint32(threshold)
        return None

    def snapshot_publish_arrays(self, min_points=None):
        """Fast copy of ``(xyz float32 [N,3], colors uint8 [N,3])`` for lock-free publish."""
        n = self._n
        mask = self._export_mask(min_points=min_points)
        if mask is not None:
            return (
                np.ascontiguousarray(self._xyz[:n][mask], dtype=np.float32),
                np.ascontiguousarray(self._colors[:n][mask], dtype=np.uint8),
            )
        return (
            np.ascontiguousarray(self._xyz[:n], dtype=np.float32),
            np.ascontiguousarray(self._colors[:n], dtype=np.uint8),
        )

    def export_pointcloud_arrays(self, min_points=None):
        """Return ``(xyz float32 [N,3], rgb_packed float32 [N])``."""
        xyz, colors = self.snapshot_publish_arrays(min_points=min_points)
        rgb = np.ascontiguousarray(self.pack_rgb_float32(colors))
        return xyz, rgb

    def labeled_fraction(self):
        if not self._n:
            return 0.0
        return float(np.count_nonzero(self._labels[:self._n] != 0)) / self._n

    def stats(self):
        return {
            "voxel_count": int(self._n),
            "labeled_pct": round(100.0 * self.labeled_fraction(), 4),
            "last_fusion_ms": round(float(self.last_fusion_ms), 4),
            "fused_frames": int(self.fused_frames),
            "odom_diverged": bool(self.odom_diverged),
            "odom_divergence_reason": self.odom_divergence_reason,
            "rejected_odom_count": int(self.rejected_odom_count),
            "rejected_scan_count": int(self.rejected_scan_count),
        }

    def replace_map_from_arrays(
        self,
        xyz,
        voxel_keys,
        counts,
        scores,
        votes,
        observations,
        labels,
        confidence,
        colors,
        prebuilt_index=None,
    ):
        """Replace the active global voxel map with reassembled submap arrays.

        When ``prebuilt_index`` (from :func:`build_voxel_index`) is supplied,
        array references are swapped directly in O(1) without copying or
        rebuilding the hash table under lock.
        """
        n = int(len(xyz))
        if n == 0:
            self._capacity = 0
            self._n = 0
            self._index = {}
            self._xyz = np.empty((0, 3), dtype=np.float64)
            self._keys = np.empty((0, 3), dtype=np.int64)
            self._counts = np.empty(0, dtype=np.uint32)
            self._scores = np.empty((0, self.num_classes), dtype=np.float32)
            self._votes = np.empty((0, self.num_classes), dtype=np.uint16)
            self._observations = np.empty(0, dtype=np.uint32)
            self._labels = np.empty(0, dtype=np.uint8)
            self._confidence = np.empty(0, dtype=np.float32)
            self._colors = np.empty((0, 3), dtype=np.uint8)
            return
        keys = np.ascontiguousarray(voxel_keys, dtype=np.int64)
        self._xyz = np.ascontiguousarray(xyz, dtype=np.float64)
        self._keys = keys
        self._counts = np.ascontiguousarray(counts, dtype=np.uint32)
        self._scores = np.ascontiguousarray(scores, dtype=np.float32)
        self._votes = np.ascontiguousarray(votes, dtype=np.uint16)
        self._observations = np.ascontiguousarray(observations, dtype=np.uint32)
        self._labels = np.ascontiguousarray(labels, dtype=np.uint8)
        self._confidence = np.ascontiguousarray(confidence, dtype=np.float32)
        self._colors = np.ascontiguousarray(colors, dtype=np.uint8)
        self._index = (
            prebuilt_index if prebuilt_index is not None else build_voxel_index(keys)
        )
        self._capacity = n
        self._n = n

    def denoise_labels(self):
        """Remove isolated salt-and-pepper known labels in place (Unknown untouched)."""
        if self._n == 0:
            return 0
        cleaned, flipped = proj_filters.denoise_isolated_voxel_labels(
            self.voxel_keys(), self._labels[:self._n]
        )
        if flipped > 0:
            self._labels[:self._n] = cleaned
            self._colors[:self._n] = self._palette[cleaned]
        return int(flipped)

    def save_npz(self, path, frame_id=None, min_points=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp.npz")
        active_frame = FRAME_ID if frame_id is None else str(frame_id)
        n = self._n
        mask = self._export_mask(min_points=min_points)
        if mask is not None:
            xyz = np.ascontiguousarray(self._xyz[:n][mask], dtype=np.float32)
            rgb_packed = np.ascontiguousarray(
                self.pack_rgb_float32(self._colors[:n][mask]))
            keys_out = self.voxel_keys()[mask]
            labels_out = self._labels[:n][mask].copy()
            confidence_out = self._confidence[:n][mask].copy()
            obs_out = self._observations[:n][mask].copy()
            scores_out = self._scores[:n][mask].copy()
            votes_out = self._votes[:n][mask].copy()
            counts_out = self._counts[:n][mask].copy()
        else:
            xyz, rgb_packed = self.export_pointcloud_arrays(min_points=1)
            keys_out = self.voxel_keys()
            labels_out = self._labels[:n].copy()
            confidence_out = self._confidence[:n].copy()
            obs_out = self._observations[:n].copy()
            scores_out = self._scores[:n].copy()
            votes_out = self._votes[:n].copy()
            counts_out = self._counts[:n].copy()
        np.savez_compressed(
            temporary,
            xyz=xyz,
            rgb=rgb_packed.view(np.uint32).copy(),
            voxel_keys=keys_out,
            labels=labels_out,
            label=labels_out,
            confidence=confidence_out,
            observation_counts=obs_out,
            point_counts=counts_out,
            class_scores=scores_out,
            class_vote_count=votes_out,
            semantic_ids_by_channel=np.asarray(self.class_ids, dtype=np.uint8),
            class_ids=np.asarray(self.class_ids, dtype=np.uint8),
            voxel_m=np.float32(self.voxel_m),
            T_lidar_camera=self.t_lidar_camera,
            frame_id=np.asarray(active_frame),
            metadata_json=np.asarray(json.dumps({
                "frame_id": active_frame,
                "voxel_m": self.voxel_m,
                "class_ids": self.class_ids,
                "min_views": self.min_views,
                "min_confidence": self.min_confidence,
                "single_view_min_confidence": self.single_view_min_confidence,
                "camera_max_depth_m": self.camera_max_depth_m,
                "z_buffer_tolerance_m": self.z_buffer_tolerance_m,
                "zbuf_dilate_px": self.zbuf_dilate_px,
                "boundary_erode_px": self.boundary_erode_px,
                "weight_ref_range_m": self.weight_ref_range_m,
                "denoise_isolated": self.denoise_isolated,
                "height_prior": self.height_prior,
                "scan_min_range_m": self.scan_min_range_m,
                "scan_max_range_m": self.scan_max_range_m,
                "min_voxel_points": self.min_voxel_points,
                "fused_frames": self.fused_frames,
            }, sort_keys=True)),
        )
        temporary.replace(path)


# ---------------------------------------------------------------------------
# ROS helpers (lazy imports keep the engine host-testable)
# ---------------------------------------------------------------------------
_POINT_FIELD_DTYPES = {
    1: "i1", 2: "u1", 3: "i2", 4: "u2",
    5: "i4", 6: "u4", 7: "f4", 8: "f8",
}


def pointcloud2_to_xyz(message):
    """Convert a PointCloud2 message to a contiguous ``[N, 3]`` array."""
    if message.width * message.height == 0:
        return np.empty((0, 3), dtype=np.float64)
    endian = ">" if message.is_bigendian else "<"
    field_map = {field.name: field for field in message.fields
                 if field.name in ("x", "y", "z")}
    if sorted(field_map) != ["x", "y", "z"]:
        raise ValueError(f"PointCloud2 is missing x/y/z fields: {sorted(field_map)}")
    names, formats, offsets = [], [], []
    for name in ("x", "y", "z"):
        field = field_map[name]
        if field.datatype not in _POINT_FIELD_DTYPES:
            raise ValueError(f"unsupported PointField datatype {field.datatype}")
        names.append(name)
        formats.append(endian + _POINT_FIELD_DTYPES[field.datatype])
        offsets.append(int(field.offset))
    dtype = np.dtype({"names": names, "formats": formats,
                      "offsets": offsets, "itemsize": int(message.point_step)})
    view = np.ndarray((int(message.height), int(message.width)), dtype=dtype,
                      buffer=message.data,
                      strides=(int(message.row_step), int(message.point_step)))
    xyz = np.column_stack((view["x"].ravel(), view["y"].ravel(),
                           view["z"].ravel())).astype(np.float64)
    return xyz[np.isfinite(xyz).all(axis=1)]


def image_to_mono8(message):
    """Return a ``[H, W]`` uint8 array from a mono8 Image, honouring row step."""
    if message.encoding not in ("mono8", "8UC1"):
        raise ValueError(f"expected mono8 image, got {message.encoding!r}")
    data = np.frombuffer(message.data, dtype=np.uint8)
    step = int(message.step)
    if step < int(message.width):
        raise ValueError("Image step is smaller than width")
    rows = data[:step * int(message.height)].reshape(int(message.height), step)
    return np.ascontiguousarray(rows[:, :int(message.width)])


def _make_pointcloud2(xyz, rgb, stamp, frame_id=FRAME_ID):
    from sensor_msgs.msg import PointField, PointCloud2

    points = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"),
                                       ("z", "<f4"), ("rgb", "<f4")])
    points["x"] = xyz[:, 0]
    points["y"] = xyz[:, 1]
    points["z"] = xyz[:, 2]
    points["rgb"] = rgb
    message = PointCloud2()
    message.header.stamp = stamp
    message.header.frame_id = frame_id
    message.height = 1
    message.width = int(len(xyz))
    message.fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
        PointField("rgb", 12, PointField.FLOAT32, 1),
    ]
    message.is_bigendian = False
    message.point_step = 16
    message.row_step = 16 * int(len(xyz))
    message.data = points.tobytes()
    message.is_dense = True
    return message


def compute_t_map_cam_synced(
    raw_lio_engine,
    fused_stamp_ns,
    fused_xyz,
    fused_quat_xyzw,
    max_extrapolation_ns=50_000_000,
    max_bracket_ns=350_000_000,
):
    """Compute ``T_map_cam = T_map_lidar(t) @ inv(T_lio_lidar(t))`` at a matched timestamp.

    Prevents ghosting caused by multiplying an older fused map pose with a
    newer raw FAST-LIO pose.  Returns ``None`` when the two streams are not
    temporally aligned so the caller retains the previous valid ``T_map_cam``.
    """
    if raw_lio_engine is None:
        return None
    interpolated = raw_lio_engine._interpolate_odom(fused_stamp_ns)
    if interpolated is None:
        return None
    t_lio, (stamp0, stamp1) = interpolated
    stamp = int(fused_stamp_ns)
    if stamp0 == stamp1:
        if abs(stamp - int(stamp0)) > int(max_extrapolation_ns):
            return None
    else:
        if (int(stamp1) - int(stamp0)) > int(max_bracket_ns):
            return None
    t_map = _transform(fused_xyz, quaternion_xyzw=fused_quat_xyzw)
    r_lio = t_lio[:3, :3]
    t_lio_inv = np.eye(4, dtype=np.float64)
    t_lio_inv[:3, :3] = r_lio.T
    t_lio_inv[:3, 3] = -(r_lio.T @ t_lio[:3, 3])
    return t_map @ t_lio_inv


def check_motion_write_gate(
    prev_stamp_ns,
    prev_quat_xyzw,
    stamp_ns,
    quat_xyzw,
    max_angular_vel_rad_s=0.0,
    max_tilt_deg=0.0,
    check_tilt=True,
    r_base_sensor=None,
):
    """Decide whether a LiDAR scan at ``(stamp_ns, quat_xyzw)`` is steady enough to write.

    Rejects scans captured during aggressive rotations (``angular_vel > max_angular_vel_rad_s``)
    or steep body pitch/roll tilts (``tilt_deg > max_tilt_deg``). When ``r_base_sensor``
    (3x3 rotation from sensor frame to level UAV body frame) is provided, the
    sensor mount tilt (e.g. 20 deg upright_tilted MID-360) is removed before
    computing body tilt.
    """
    q = np.asarray(quat_xyzw, dtype=np.float64)
    q_norm = float(np.linalg.norm(q))
    if not np.all(np.isfinite(q)) or q_norm <= 1e-12:
        return True, ""
    q = q / q_norm

    if check_tilt and float(max_tilt_deg) > 0.0:
        r_world_sensor = _quaternion_matrix(q)
        if r_base_sensor is not None:
            r_world_body = r_world_sensor @ np.asarray(r_base_sensor, dtype=np.float64).T
        else:
            r_world_body = r_world_sensor
        cos_tilt = max(-1.0, min(1.0, float(r_world_body[2, 2])))
        tilt_deg = math.degrees(math.acos(cos_tilt))
        if tilt_deg > float(max_tilt_deg):
            return False, f"tilt={tilt_deg:.1f}deg>{float(max_tilt_deg):.1f}deg"

    if (
        float(max_angular_vel_rad_s) > 0.0
        and prev_stamp_ns is not None
        and prev_quat_xyzw is not None
    ):
        dt_s = (int(stamp_ns) - int(prev_stamp_ns)) * 1e-9
        if 0.005 <= dt_s <= 1.0:
            pq = np.asarray(prev_quat_xyzw, dtype=np.float64)
            pq_norm = float(np.linalg.norm(pq))
            if np.all(np.isfinite(pq)) and pq_norm > 1e-12:
                pq = pq / pq_norm
                dot = min(1.0, abs(float(np.dot(pq, q))))
                d_angle = 2.0 * math.acos(dot)
                omega = d_angle / dt_s
                if omega > float(max_angular_vel_rad_s):
                    return False, f"omega={omega:.2f}rad/s>{float(max_angular_vel_rad_s):.2f}rad/s"

    return True, ""


class LiveSemanticFusionNode:
    """ROS bindings around :class:`LiveSemanticMapEngine`."""

    def __init__(self, engine, args, rospy, t_base_lidar=None):
        self.engine = engine
        self.args = args
        self.rospy = rospy
        self.lock = threading.RLock()
        self._raw_odom_lock = threading.RLock()
        self._raw_lio_diverged_reason = None
        self.first_odom = False
        self.first_cloud = False
        self.ready_written = False
        self.latest_pose = None
        self.latest_camera_info = None
        self.camera_infos = OrderedDict()
        self.semantic_pending = OrderedDict()
        self.fusion_queue = deque(maxlen=FUSION_BACKLOG)
        self.trajectory = []
        self.last_trajectory_xyz = None
        self.fusing = False
        self.tf_publisher = None
        self.t_base_lidar = None
        self.gnss_fusion = bool(getattr(args, "gnss_fusion", False))
        self.output_frame_id = (
            getattr(args, "map_frame", "callis_map") if self.gnss_fusion else FRAME_ID
        )

        # GNSS-fusion keyframe submap state (inactive when --gnss-fusion is off)
        self.submap_store = None
        self._raw_lio_engine = None
        self._latest_t_map_cam = None
        self._latest_raw_lio = None
        self._latest_fused_odom = None
        self._optimized_kf_stamps = None
        self._optimized_kf_positions = None
        self._optimized_kf_quats = None
        self._last_reassemble_positions = None
        self._last_reassemble_wall_s = 0.0
        self._last_reassemble_chunk_count = 0
        self._submap_mutation_gen = 0
        self._last_reassemble_gen = 0
        self._reassemble_pending = False
        self._reassemble_in_progress = False
        self._reassemble_count = 0
        self._lio_degraded = False
        self._reassemble_event = threading.Event()
        self._reassemble_stop = threading.Event()
        self._reassemble_thread = None

        # Motion-stability write gate (suppresses scan writes during hard turns / steep tilts)
        self.max_write_angular_vel_rad_s = float(
            getattr(args, "max_write_angular_vel_rad_s", 0.0)
        )
        self.max_write_tilt_deg = float(
            getattr(args, "max_write_tilt_deg", 0.0)
        )
        self._motion_prev_stamp_ns = None
        self._motion_prev_quat = None
        self._motion_write_gated = False
        self._motion_gate_reason = ""
        self.motion_gated_scan_count = 0
        self._motion_r_base_lidar = (
            None
            if t_base_lidar is None
            else np.asarray(t_base_lidar, dtype=np.float64)[:3, :3].copy()
        )

        if self.gnss_fusion:
            import keyframe_submap_store as submap_mod

            # Main engine operates in level callis_map coordinates; tighten its Z guard,
            # while _raw_lio_engine stays in 20-deg tilted camera_init (wide Z bounds).
            self.engine.odom_z_min = -4.0
            self.engine.odom_z_max = 32.0

            if t_base_lidar is None:
                t_base_lidar = load_base_lidar_transform(
                    self.args.sensor_frames, self.args.lidar_install)
            self._motion_r_base_lidar = np.asarray(
                t_base_lidar, dtype=np.float64)[:3, :3].copy()
            self._latest_t_map_cam = np.asarray(
                t_base_lidar, dtype=np.float64).reshape(4, 4)
            self._raw_lio_engine = LiveSemanticMapEngine(
                voxel_m=engine.voxel_m,
                class_config=engine.class_config,
                t_lidar_camera=engine.t_lidar_camera,
                max_gap_ms=engine.max_gap_ns / 1e6,
                max_odoms=max(2400, engine.max_odoms),
                odom_guard_enabled=engine.odom_guard_enabled,
                odom_z_min=-80.0,
                odom_z_max=80.0,
                odom_max_step_m=engine.odom_max_step_m,
            )
            self.submap_store = submap_mod.KeyframeSubmapStore(
                voxel_m=engine.voxel_m,
                class_ids=engine.class_ids,
                t_lidar_camera=engine.t_lidar_camera,
                palette_256x3=engine._palette,
                camera_max_depth_m=engine.camera_max_depth_m,
                z_buffer_tolerance_m=engine.z_buffer_tolerance_m,
                min_depth_m=engine.min_depth_m,
                min_views=engine.min_views,
                min_confidence=engine.min_confidence,
                single_view_min_confidence=engine.single_view_min_confidence,
                keyframe_dist_m=float(getattr(args, "submap_keyframe_dist_m", 3.0)),
                zbuf_dilate_px=engine.zbuf_dilate_px,
                boundary_erode_px=engine.boundary_erode_px,
                weight_ref_range_m=engine.weight_ref_range_m,
                denoise_isolated=engine.denoise_isolated,
                height_prior=engine.height_prior,
                scan_min_range_m=engine.scan_min_range_m,
                scan_max_range_m=engine.scan_max_range_m,
                min_voxel_points=engine.min_voxel_points,
                filter_isolated_geometry=bool(
                    getattr(args, "filter_isolated_geometry", False)
                ),
                isolated_min_neighbors=int(
                    getattr(args, "isolated_min_neighbors", 3)
                ),
                isolated_coarse_scale=int(
                    getattr(args, "isolated_coarse_scale", 2)
                ),
                filter_underground_below_m=float(
                    getattr(args, "filter_underground_below_m", 0.0)
                ),
                smooth_semantic_passes=int(
                    getattr(args, "smooth_semantic_passes", 0)
                ),
            )

        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Odometry, Path
        from sensor_msgs.msg import CameraInfo, Image, PointCloud2
        from std_msgs.msg import String

        self._PoseStamped = PoseStamped
        self._Path = Path
        self._String = String
        self.publishers = {
            "map": rospy.Publisher("/callis/live/semantic_map", PointCloud2,
                                   queue_size=1, latch=True),
            "trajectory": rospy.Publisher("/callis/live/trajectory", Path,
                                          queue_size=1, latch=True),
            "pose": rospy.Publisher("/callis/live/uav_pose", PoseStamped,
                                    queue_size=1),
            "stats": rospy.Publisher("/callis/live/stats", String, queue_size=1),
        }
        self.subscribers = [
            rospy.Subscriber("/cloud_registered", PointCloud2,
                             self.cloud_callback, queue_size=30,
                             tcp_nodelay=True),
            rospy.Subscriber("/Odometry", Odometry,
                             self.raw_lio_odom_callback if self.gnss_fusion else self.odom_callback,
                             queue_size=200, tcp_nodelay=True),
            rospy.Subscriber("/uav/rgb/camera_info", CameraInfo,
                             self.camera_info_callback, queue_size=10),
            rospy.Subscriber("/uav/semantic_segmentation/class_id", Image,
                             self.class_callback, queue_size=10,
                             tcp_nodelay=True),
            rospy.Subscriber("/uav/semantic_segmentation/confidence", Image,
                             self.confidence_callback, queue_size=10,
                             tcp_nodelay=True),
        ]
        if self.gnss_fusion:
            self.subscribers.extend([
                rospy.Subscriber(
                    getattr(args, "gnss_odom_topic", "/callis/lio_gnss/odometry"),
                    Odometry,
                    self.odom_callback,
                    queue_size=200,
                    tcp_nodelay=True,
                ),
                rospy.Subscriber(
                    getattr(args, "gnss_keyframes_topic", "/callis/lio_gnss/keyframe_poses"),
                    String,
                    self.gnss_keyframes_callback,
                    queue_size=4,
                ),
                rospy.Subscriber(
                    getattr(args, "gnss_stats_topic", "/callis/lio_gnss/stats"),
                    String,
                    self.gnss_stats_callback,
                    queue_size=4,
                ),
            ])
        self.fusion_timer = rospy.Timer(
            rospy.Duration(1.0 / args.fusion_rate_hz), self.fusion_timer_callback)
        self.publish_timer = rospy.Timer(
            rospy.Duration(1.0 / args.publish_rate_hz), self.publish_timer_callback)
        if not self.gnss_fusion:
            self._setup_level_tf(t_base_lidar)
        else:
            self._reassemble_thread = threading.Thread(
                target=self._reassemble_worker_loop,
                name="callis_submap_reassemble",
                daemon=True,
            )
            self._reassemble_thread.start()

    def stop_workers(self):
        """Stop the background submap reassembly thread cleanly."""
        self._reassemble_stop.set()
        self._reassemble_event.set()
        if self._reassemble_thread is not None and self._reassemble_thread.is_alive():
            self._reassemble_thread.join(timeout=60.0)

    def _setup_level_tf(self, t_base_lidar):
        """Broadcast the latched level ``map -> camera_init`` static transform."""
        if not getattr(self.args, "publish_level_tf", True):
            self.rospy.loginfo(
                "Level TF disabled; live topics stay tilted in camera_init")
            return
        map_frame = getattr(self.args, "map_frame", "callis_map")
        if map_frame == FRAME_ID:
            self.rospy.logwarn(
                "Ignoring level TF: --map-frame equals child frame %s", FRAME_ID)
            return
        if t_base_lidar is None:
            t_base_lidar = load_base_lidar_transform(
                self.args.sensor_frames, self.args.lidar_install)
        self.t_base_lidar = np.asarray(
            t_base_lidar, dtype=np.float64).reshape(4, 4)
        from tf2_msgs.msg import TFMessage

        self.tf_publisher = self.rospy.Publisher(
            "/tf_static", TFMessage, queue_size=1, latch=True)
        message = self.level_tf_message(
            self.rospy.Time.now(), map_frame, FRAME_ID)
        self.tf_publisher.publish(message)
        self.rospy.loginfo(
            "Broadcasting latched /tf_static %s -> %s (tilt removed)",
            map_frame, FRAME_ID)

    def level_tf_message(self, stamp, parent_frame, child_frame):
        """Build the ``TFMessage`` carrying ``T_parent_child`` (latched once)."""
        from geometry_msgs.msg import TransformStamped
        from tf2_msgs.msg import TFMessage

        transform = TransformStamped()
        transform.header.stamp = stamp
        transform.header.frame_id = parent_frame
        transform.child_frame_id = child_frame
        translation = self.t_base_lidar[:3, 3]
        quaternion = _quaternion_from_matrix(self.t_base_lidar[:3, :3])
        transform.transform.translation.x = float(translation[0])
        transform.transform.translation.y = float(translation[1])
        transform.transform.translation.z = float(translation[2])
        transform.transform.rotation.x = float(quaternion[0])
        transform.transform.rotation.y = float(quaternion[1])
        transform.transform.rotation.z = float(quaternion[2])
        transform.transform.rotation.w = float(quaternion[3])
        message = TFMessage()
        message.transforms = [transform]
        return message

    def _maybe_write_ready(self):
        if self.ready_written or not (self.first_odom and self.first_cloud):
            return
        path = self.args.ready_file
        if path is None:
            self.ready_written = True
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{time.time():.6f}\n", encoding="utf-8")
        self.ready_written = True
        self.rospy.loginfo("FAST-LIO is alive; wrote ready file %s", path)

    def _update_t_map_cam(self):
        if self._latest_fused_odom is None or self._raw_lio_engine is None:
            return
        fused_stamp, fused_xyz, fused_quat = self._latest_fused_odom
        with self._raw_odom_lock:
            synced = compute_t_map_cam_synced(
                self._raw_lio_engine, fused_stamp, fused_xyz, fused_quat
            )
        if synced is not None:
            self._latest_t_map_cam = synced

    def _sync_raw_lio_divergence(self):
        with self._raw_odom_lock:
            reason = self._raw_lio_diverged_reason
        if reason is not None and not self.engine.odom_diverged:
            self.engine.odom_diverged = True
            if self.engine.odom_divergence_reason is None:
                self.engine.odom_divergence_reason = reason

    def raw_lio_odom_callback(self, message):
        stamp = message.header.stamp.to_nsec()
        position = message.pose.pose.position
        quaternion = message.pose.pose.orientation
        xyz = np.asarray([position.x, position.y, position.z], dtype=np.float64)
        quat = np.asarray([quaternion.x, quaternion.y,
                           quaternion.z, quaternion.w], dtype=np.float64)
        # Never acquire self.lock here so /Odometry ingestion is never starved
        # by map reassembly, publishing, or RGB fusion.
        with self._raw_odom_lock:
            accepted = self._raw_lio_engine.add_odom(stamp, xyz, quat)
            if not accepted:
                self._raw_lio_diverged_reason = (
                    self._raw_lio_engine.odom_divergence_reason
                )
                self.rospy.logerr_throttle(
                    2,
                    "Odometry divergence detected on raw LIO (%s); freezing semantic map updates",
                    self._raw_lio_diverged_reason,
                )
                return
            self._latest_raw_lio = (stamp, xyz, quat)

    def gnss_stats_callback(self, message):
        try:
            payload = json.loads(message.data)
        except (ValueError, TypeError):
            return
        degraded = bool(payload.get("lio_degraded", False))
        with self.lock:
            if degraded and not self._lio_degraded:
                self.rospy.logwarn(
                    "LIO-GNSS reported front-end degeneracy (%s); pausing map writes until recovery",
                    payload.get("lio_degraded_reason"),
                )
            elif not degraded and self._lio_degraded:
                self.rospy.loginfo(
                    "LIO-GNSS front-end recovered; resuming live semantic map writes"
                )
            self._lio_degraded = degraded

    def gnss_keyframes_callback(self, message):
        try:
            payload = json.loads(message.data)
        except (ValueError, TypeError):
            return
        frames = payload.get("frames") or []
        if len(frames) < 2 or not payload.get("aligned", False):
            return
        stamps = np.asarray([int(f["stamp_ns"]) for f in frames], dtype=np.int64)
        positions = np.asarray([f["p_map"] for f in frames], dtype=np.float64)
        quats = np.asarray([f["q_map"] for f in frames], dtype=np.float64)
        if not (np.isfinite(positions).all() and np.isfinite(quats).all()):
            return
        if self.engine.odom_guard_enabled:
            z_vals = positions[:, 2]
            if (
                float(np.min(z_vals)) < self.engine.odom_z_min
                or float(np.max(z_vals)) > self.engine.odom_z_max
                or float(np.max(np.abs(positions[:, :2]))) > 1500.0
            ):
                self.rospy.logwarn_throttle(
                    5,
                    "Ignoring diverged GNSS keyframe pose batch (z=[%.1f, %.1f])",
                    float(np.min(z_vals)),
                    float(np.max(z_vals)),
                )
                return
        with self.lock:
            if self.engine.odom_diverged:
                return
            self._optimized_kf_stamps = stamps
            self._optimized_kf_positions = positions
            self._optimized_kf_quats = quats
            threshold = float(getattr(self.args, "submap_reassemble_threshold_m", 0.35))
            trigger = False
            if self._last_reassemble_positions is None:
                trigger = True
            else:
                common = min(len(positions), len(self._last_reassemble_positions))
                if common > 0:
                    delta = np.linalg.norm(
                        positions[:common] - self._last_reassemble_positions[:common],
                        axis=1,
                    )
                    if float(np.max(delta)) >= threshold:
                        trigger = True
            if not trigger and self._should_trigger_periodic_reassemble():
                trigger = True
            if trigger:
                self._reassemble_pending = True
                self._reassemble_event.set()

    def _should_trigger_periodic_reassemble(self):
        """Return True when chunk growth or wall time warrants a periodic reassembly."""
        if not self.gnss_fusion or self.submap_store is None:
            return False
        if self._optimized_kf_stamps is None or len(self._optimized_kf_stamps) < 2:
            return False
        chunk_count = self.submap_store.chunk_count
        new_chunks = chunk_count - self._last_reassemble_chunk_count
        if new_chunks <= 0:
            return False
        chunk_trigger = int(getattr(self.args, "submap_reassemble_chunks", 25))
        if chunk_trigger > 0 and new_chunks >= chunk_trigger:
            return True
        interval_s = float(getattr(self.args, "submap_reassemble_interval_s", 45.0))
        if (
            interval_s > 0.0
            and self._last_reassemble_wall_s > 0.0
            and (time.monotonic() - self._last_reassemble_wall_s) >= interval_s
        ):
            return True
        return False

    def _refresh_trajectory_from_keyframes(self, stamps, positions, quats):
        last_kf_stamp = int(stamps[-1]) if len(stamps) else -1
        tail = [
            item for item in self.trajectory
            if int(item[0]) > last_kf_stamp
        ]
        self.trajectory = [
            (int(s), p.copy(), q.copy())
            for s, p, q in zip(stamps, positions, quats)
        ] + tail
        self.last_trajectory_xyz = (
            self.trajectory[-1][1].copy()
            if self.trajectory
            else None
        )

    def _reassemble_worker_loop(self):
        while not self._reassemble_stop.is_set():
            self._reassemble_event.wait(timeout=2.0)
            self._reassemble_event.clear()
            if self._reassemble_stop.is_set():
                break
            try:
                self._run_async_reassemble_once()
            except Exception as error:
                self.rospy.logwarn_throttle(
                    5, "Background submap reassembly failed: %s", error
                )

    def _run_async_reassemble_once(self):
        """Snapshot chunks under lock, reassemble lock-free, then swap into engine."""
        with self.lock:
            if not self.gnss_fusion or self.submap_store is None:
                return False
            if self.engine.odom_diverged or self._lio_degraded:
                return False
            if self._optimized_kf_stamps is None or len(self._optimized_kf_stamps) < 2:
                return False
            if self.submap_store.chunk_count == 0:
                return False
            if not self._reassemble_pending and not self._should_trigger_periodic_reassemble():
                return False
            now = time.monotonic()
            if self._last_reassemble_wall_s > 0.0 and (now - self._last_reassemble_wall_s) < 12.0:
                return False
            stamps = self._optimized_kf_stamps.copy()
            positions = self._optimized_kf_positions.copy()
            quats = self._optimized_kf_quats.copy()
            chunks_snapshot = self.submap_store.snapshot_chunks()
            snap_chunk_count = self.submap_store.chunk_count
            snap_gen = self._submap_mutation_gen
            self._reassemble_pending = False
            self._reassemble_in_progress = True

        if not chunks_snapshot:
            with self.lock:
                self._reassemble_in_progress = False
            return False

        started = time.perf_counter()
        try:
            merged = self.submap_store.reassemble(
                stamps, positions, quats, chunks_snapshot=chunks_snapshot
            )
            prebuilt_index = build_voxel_index(merged["voxel_keys"])
        except RuntimeError:
            with self.lock:
                self._reassemble_in_progress = False
            return False
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        with self.lock:
            self._reassemble_in_progress = False
            if self._reassemble_stop.is_set() or self.engine.odom_diverged:
                return False
            self.engine.replace_map_from_arrays(
                merged["xyz"],
                merged["voxel_keys"],
                merged["counts"],
                merged["scores"],
                merged["votes"],
                merged["observations"],
                merged["labels"],
                merged["confidence"],
                merged["colors"],
                prebuilt_index=prebuilt_index,
            )
            self._last_reassemble_positions = positions
            self._last_reassemble_chunk_count = snap_chunk_count
            self._last_reassemble_gen = snap_gen
            self._last_reassemble_wall_s = time.monotonic()
            self._reassemble_count += 1
            self._refresh_trajectory_from_keyframes(stamps, positions, quats)
            reassemble_idx = self._reassemble_count

        self.rospy.loginfo(
            "Reassembled global semantic map #%d (async, %.1f ms) [backend=%s] from %d submap chunks -> %d voxels "
            "(sparse_filtered=%d, ug_filtered=%d, isolated_filtered=%d, denoised=%d, smoothed=%d, motion_gated_scans=%d)",
            reassemble_idx,
            elapsed_ms,
            merged.get("backend", "python"),
            merged["chunk_count"],
            merged["voxel_count"],
            int(merged.get("filtered_sparse_voxels", 0)),
            int(merged.get("filtered_underground_voxels", 0)),
            int(merged.get("filtered_isolated_voxels", 0)),
            int(merged.get("denoised_voxels", 0)),
            int(merged.get("smoothed_voxels", 0)),
            int(self.motion_gated_scan_count),
        )
        return True

    def reassemble_global_map(self, force=False):
        """Reassemble all keyframe semantic submaps synchronously (used on shutdown)."""
        if not self.gnss_fusion or self.submap_store is None:
            return False
        if self._optimized_kf_stamps is None or len(self._optimized_kf_stamps) < 2:
            return False
        if self.submap_store.chunk_count == 0:
            return False
        now = time.monotonic()
        if not force and self._last_reassemble_wall_s > 0.0 and (now - self._last_reassemble_wall_s) < 12.0:
            return False
        merged = self.submap_store.reassemble(
            self._optimized_kf_stamps,
            self._optimized_kf_positions,
            self._optimized_kf_quats,
        )
        self.engine.replace_map_from_arrays(
            merged["xyz"],
            merged["voxel_keys"],
            merged["counts"],
            merged["scores"],
            merged["votes"],
            merged["observations"],
            merged["labels"],
            merged["confidence"],
            merged["colors"],
        )
        self._last_reassemble_positions = self._optimized_kf_positions.copy()
        self._last_reassemble_chunk_count = self.submap_store.chunk_count
        self._last_reassemble_gen = self._submap_mutation_gen
        self._last_reassemble_wall_s = now
        self._reassemble_pending = False
        self._reassemble_count += 1
        self._refresh_trajectory_from_keyframes(
            self._optimized_kf_stamps,
            self._optimized_kf_positions,
            self._optimized_kf_quats,
        )
        self.rospy.loginfo(
            "Reassembled global semantic map #%d from %d submap chunks -> %d voxels "
            "(sparse_filtered=%d, isolated_filtered=%d, denoised=%d, smoothed=%d, motion_gated_scans=%d)",
            self._reassemble_count,
            merged["chunk_count"],
            merged["voxel_count"],
            int(merged.get("filtered_sparse_voxels", 0)),
            int(merged.get("filtered_isolated_voxels", 0)),
            int(merged.get("denoised_voxels", 0)),
            int(merged.get("smoothed_voxels", 0)),
            int(self.motion_gated_scan_count),
        )
        return True

    def odom_callback(self, message):
        stamp = message.header.stamp.to_nsec()
        position = message.pose.pose.position
        quaternion = message.pose.pose.orientation
        xyz = np.asarray([position.x, position.y, position.z], dtype=np.float64)
        quat = np.asarray([quaternion.x, quaternion.y,
                           quaternion.z, quaternion.w], dtype=np.float64)
        with self.lock:
            accepted = self.engine.add_odom(stamp, xyz, quat)
            if not accepted:
                self.rospy.logerr_throttle(
                    2,
                    "Odometry divergence detected (%s); freezing semantic map & trajectory",
                    self.engine.odom_divergence_reason,
                )
                return
            if self.max_write_angular_vel_rad_s > 0.0 or self.max_write_tilt_deg > 0.0:
                steady, reason = check_motion_write_gate(
                    self._motion_prev_stamp_ns,
                    self._motion_prev_quat,
                    stamp,
                    quat,
                    max_angular_vel_rad_s=self.max_write_angular_vel_rad_s,
                    max_tilt_deg=self.max_write_tilt_deg,
                    check_tilt=self.gnss_fusion,
                    r_base_sensor=self._motion_r_base_lidar,
                )
                self._motion_write_gated = not steady
                self._motion_gate_reason = reason
                self._motion_prev_stamp_ns = stamp
                self._motion_prev_quat = quat.copy()
            if self.gnss_fusion:
                self._latest_fused_odom = (stamp, xyz, quat)
                self._update_t_map_cam()
            if (self.last_trajectory_xyz is None
                    or np.linalg.norm(xyz - self.last_trajectory_xyz)
                    >= TRAJECTORY_MIN_STEP_M):
                self.trajectory.append((stamp, xyz.copy(), quat.copy()))
                self.last_trajectory_xyz = xyz.copy()
            self.latest_pose = (stamp, xyz, quat)
            self.first_odom = True
            self._maybe_write_ready()

    def cloud_callback(self, message):
        try:
            xyz = pointcloud2_to_xyz(message)
        except (ValueError, TypeError) as error:
            self.rospy.logwarn_throttle(5, "Cannot decode /cloud_registered: %s", error)
            return
        stamp_ns = message.header.stamp.to_nsec()
        with self.lock:
            self._sync_raw_lio_divergence()
            if self._lio_degraded:
                self.engine.rejected_scan_count += 1
                self.rospy.logwarn_throttle(
                    5,
                    "Pausing /cloud_registered map write while LIO-GNSS is in GNSS failover",
                )
                return
            if self.engine.odom_guard_enabled and self.engine.odom_diverged:
                self.engine.rejected_scan_count += 1
                self.rospy.logwarn_throttle(
                    5,
                    "Dropping /cloud_registered scan because odometry diverged (%s)",
                    self.engine.odom_divergence_reason,
                )
                return
            if self._motion_write_gated:
                self.motion_gated_scan_count += 1
                self.first_cloud = True
                self._maybe_write_ready()
                self.rospy.loginfo_throttle(
                    5,
                    "Gating /cloud_registered write during aggressive motion (%s; total=%d)",
                    self._motion_gate_reason,
                    self.motion_gated_scan_count,
                )
                return
            if self.gnss_fusion:
                with self._raw_odom_lock:
                    t_lio = self._raw_lio_engine.interpolate_odom(stamp_ns)
                if t_lio is None:
                    self.engine.rejected_scan_count += 1
                    self.first_cloud = True
                    self._maybe_write_ready()
                    self.rospy.logwarn_throttle(
                        5,
                        "Dropping /cloud_registered scan: no raw LIO odometry within max_gap_ms (total_rejected=%d)",
                        self.engine.rejected_scan_count,
                    )
                    return
                if len(xyz):
                    xyz = self.engine.filter_scan_range(xyz, t_lio[:3, 3])
                t_map_cam = self._latest_t_map_cam
                if t_map_cam is not None and len(xyz):
                    xyz_map = xyz @ t_map_cam[:3, :3].T + t_map_cam[:3, 3]
                else:
                    xyz_map = xyz
                self.engine.add_scan(xyz_map)
                if len(xyz):
                    self.submap_store.add_scan(stamp_ns, xyz, t_lio)
                    self._submap_mutation_gen += 1
            else:
                t_odom = self.engine.interpolate_odom(stamp_ns)
                origin = None if t_odom is None else t_odom[:3, 3]
                self.engine.add_scan(xyz, sensor_origin_xyz=origin)
            self.first_cloud = True
            self._maybe_write_ready()

    def camera_info_callback(self, message):
        stamp = message.header.stamp.to_nsec()
        with self.lock:
            self.latest_camera_info = message
            self.camera_infos[stamp] = message
            while len(self.camera_infos) > CAMERA_INFO_QUEUE:
                self.camera_infos.popitem(last=False)

    def _semantic_callback(self, message, key):
        stamp = message.header.stamp.to_nsec()
        with self.lock:
            entry = self.semantic_pending.get(stamp)
            if entry is None:
                entry = {}
                self.semantic_pending[stamp] = entry
            entry[key] = message
            if "class_ids" in entry and "confidence" in entry:
                pair = self.semantic_pending.pop(stamp)
                try:
                    class_ids = image_to_mono8(pair["class_ids"])
                    confidence = image_to_mono8(pair["confidence"])
                except (ValueError, TypeError) as error:
                    self.rospy.logwarn_throttle(
                        5, "Cannot decode semantic images at %d: %s", stamp, error)
                    return
                if class_ids.shape != confidence.shape:
                    self.rospy.logwarn_throttle(
                        5, "Semantic class/confidence shape mismatch at %d", stamp)
                    return
                self.fusion_queue.append((stamp, class_ids, confidence))
            while len(self.semantic_pending) > SEMANTIC_PAIR_QUEUE:
                self.semantic_pending.popitem(last=False)

    def class_callback(self, message):
        self._semantic_callback(message, "class_ids")

    def confidence_callback(self, message):
        self._semantic_callback(message, "confidence")

    def fusion_timer_callback(self, _event):
        if self.fusing:
            return
        self.fusing = True
        try:
            with self.lock:
                if not self.fusion_queue or self.latest_camera_info is None:
                    return
                stamp, class_ids, confidence = self.fusion_queue.popleft()
                camera_info = self.camera_infos.get(stamp, self.latest_camera_info)
                try:
                    k = np.asarray(camera_info.K, dtype=np.float64).reshape(3, 3)
                except ValueError:
                    self.rospy.logwarn_throttle(5, "Invalid CameraInfo K")
                    return
                self._sync_raw_lio_divergence()
                if self._lio_degraded:
                    self.fusion_queue.clear()
                    return
                if self.engine.odom_guard_enabled and self.engine.odom_diverged:
                    self.fusion_queue.clear()
                    return
                result = self.engine.fuse_semantic_frame(
                    stamp, class_ids, confidence, k)
                if not result.get("accepted"):
                    self.rospy.logwarn_throttle(
                        5, "Skipped semantic fusion: %s", result.get("reason"))
                if self.gnss_fusion and self.submap_store is not None:
                    with self._raw_odom_lock:
                        t_lio = self._raw_lio_engine.interpolate_odom(stamp)
                    if t_lio is not None:
                        self.submap_store.fuse_semantic_frame(
                            stamp, t_lio, class_ids, confidence, k)
                        self._submap_mutation_gen += 1
                    if self._reassemble_pending or self._should_trigger_periodic_reassemble():
                        self._reassemble_pending = True
                        self._reassemble_event.set()
        finally:
            self.fusing = False

    def _pose_stamped(self, item):
        stamp, xyz, quat = item
        message = self._PoseStamped()
        message.header.stamp = self.rospy.Time(
            int(stamp // 1_000_000_000), int(stamp % 1_000_000_000))
        message.header.frame_id = self.output_frame_id
        message.pose.position.x = float(xyz[0])
        message.pose.position.y = float(xyz[1])
        message.pose.position.z = float(xyz[2])
        message.pose.orientation.x = float(quat[0])
        message.pose.orientation.y = float(quat[1])
        message.pose.orientation.z = float(quat[2])
        message.pose.orientation.w = float(quat[3])
        return message

    def publish_timer_callback(self, _event):
        stamp = self.rospy.Time.now()
        with self.lock:
            xyz, colors = self.engine.snapshot_publish_arrays()
            trajectory = list(self.trajectory)
            latest_pose = self.latest_pose
            stats = self.engine.stats()
            output_frame_id = self.output_frame_id
            gnss_fusion = self.gnss_fusion
            submap_chunks = (
                self.submap_store.chunk_count
                if self.submap_store is not None
                else None
            )
            reassemble_count = self._reassemble_count
        # Pack RGB, serialize PointCloud2 and publish completely outside self.lock
        rgb = self.engine.pack_rgb_float32(colors)
        self.publishers["map"].publish(
            _make_pointcloud2(xyz, rgb, stamp, frame_id=output_frame_id))
        path = self._Path()
        path.header.stamp = stamp
        path.header.frame_id = output_frame_id
        path.poses = [self._pose_stamped(item) for item in trajectory]
        self.publishers["trajectory"].publish(path)
        if latest_pose is not None:
            self.publishers["pose"].publish(self._pose_stamped(latest_pose))
        stats.update({
            "stamp_ns": int(stamp.to_nsec()),
            "frame_id": output_frame_id,
            "gnss_fusion": gnss_fusion,
            "published_voxels": int(len(xyz)),
        })
        if submap_chunks is not None:
            stats["submap_chunks"] = submap_chunks
            stats["reassemble_count"] = reassemble_count
        self.publishers["stats"].publish(
            self._String(data=json.dumps(stats, sort_keys=True)))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-frames", type=Path, default=default_sensor_frames(),
                        help="callis_sim/config/sensor_frames.json")
    parser.add_argument("--lidar-install", default="upright_tilted",
                        help="MID-360 installation profile from sensor_frames.json")
    parser.add_argument("--rgb-install", default="forward_down_30",
                        help="RGB installation profile from sensor_frames.json")
    parser.add_argument("--class-config", type=Path, default=default_class_config(),
                        help="semantic_classes_v1.json taxonomy")
    parser.add_argument("--voxel-m", type=float, default=0.10)
    parser.add_argument("--scan-min-range-m", type=float, default=0.0,
                        help="minimum LiDAR point distance from sensor origin in metres (0 disables)")
    parser.add_argument("--scan-max-range-m", type=float, default=0.0,
                        help="maximum LiDAR point distance from sensor origin in metres (0 disables)")
    parser.add_argument("--min-voxel-points", type=int, default=1,
                        help="minimum accumulated LiDAR hits required for a voxel to be published/saved")
    parser.add_argument("--camera-max-depth-m", type=float, default=30.0)
    parser.add_argument("--z-buffer-tolerance-m", type=float, default=0.25)
    parser.add_argument("--zbuf-dilate-px", type=int, default=0,
                        help="foreground z-buffer dilation radius in pixels (0 disables)")
    parser.add_argument("--boundary-erode-px", type=int, default=0,
                        help="semantic class transition erosion radius in pixels (0 disables)")
    parser.add_argument("--weight-ref-range-m", type=float, default=20.0,
                        help="range-dependent vote weight half-value distance in metres")
    parser.add_argument("--denoise-isolated", dest="denoise_isolated",
                        action="store_true", default=False,
                        help="remove isolated 3-D known-class salt-and-pepper voxels on reassembly/save")
    parser.add_argument("--no-denoise-isolated", dest="denoise_isolated",
                        action="store_false",
                        help="disable isolated 3-D voxel label denoising")
    parser.add_argument("--height-prior", dest="height_prior",
                        action="store_true", default=False,
                        help="suppress elevated ground/vehicle misclassifications using local ground height")
    parser.add_argument("--no-height-prior", dest="height_prior",
                        action="store_false",
                        help="disable local ground height prior")
    parser.add_argument("--filter-isolated-geometry", dest="filter_isolated_geometry",
                        action="store_true", default=False,
                        help="drop isolated single-hit stray geometry voxels on submap reassembly")
    parser.add_argument("--isolated-min-neighbors", type=int, default=3,
                        help="minimum coarse-grid 3x3x3 neighbours required to keep a 1-hit voxel")
    parser.add_argument("--isolated-coarse-scale", type=int, default=2,
                        help="coarse-grid cell factor for isolated-geometry filter (e.g. 3 at 0.05 m = 0.15 m)")
    parser.add_argument("--filter-underground-below-m", type=float, default=0.0,
                        help="drop voxels deeper than this many metres below local ground (0 disables)")
    parser.add_argument("--smooth-semantic-passes", type=int, default=0,
                        help="3-D neighbourhood smoothing passes for low-confidence boundary labels")
    parser.add_argument("--max-write-angular-vel-rad-s", type=float, default=0.0,
                        help="skip LiDAR map write above this body angular speed in rad/s (0 disables)")
    parser.add_argument("--max-write-tilt-deg", type=float, default=0.0,
                        help="skip LiDAR map write above this body pitch/roll tilt in degrees (0 disables)")
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--single-view-min-confidence", type=float, default=0.75)
    parser.add_argument("--max-gap-ms", type=float, default=220.0)
    parser.add_argument("--fusion-rate-hz", type=float, default=2.5)
    parser.add_argument("--publish-rate-hz", type=float, default=1.5)
    parser.add_argument("--map-frame", default="callis_map",
                        help="level parent frame for the static map -> camera_init TF")
    parser.add_argument("--publish-level-tf", dest="publish_level_tf",
                        action="store_true", default=True,
                        help="broadcast the latched level /tf_static (default)")
    parser.add_argument("--no-publish-level-tf", dest="publish_level_tf",
                        action="store_false",
                        help="do not broadcast the level transform")
    parser.add_argument("--ready-file", type=Path,
                        help="write this file once first Odometry and cloud arrive")
    parser.add_argument("--save-final-npz", type=Path,
                        help="save the incremental map on clean shutdown")
    parser.add_argument("--gnss-fusion", action="store_true", default=False,
                        help="consume LIO-GNSS pose-graph backend and reassemble keyframe semantic submaps")
    parser.add_argument("--gnss-odom-topic", default="/callis/lio_gnss/odometry",
                        help="corrected odometry topic from lio_gnss_fusion_node")
    parser.add_argument("--gnss-keyframes-topic", default="/callis/lio_gnss/keyframe_poses",
                        help="latched JSON optimized keyframe poses from lio_gnss_fusion_node")
    parser.add_argument("--gnss-stats-topic", default="/callis/lio_gnss/stats",
                        help="JSON diagnostics topic from lio_gnss_fusion_node (for lio_degraded gating)")
    parser.add_argument("--submap-keyframe-dist-m", type=float, default=3.0,
                        help="translation spacing for local semantic submap chunks")
    parser.add_argument("--submap-reassemble-threshold-m", type=float, default=0.35,
                        help="trigger online global submap reassembly when a keyframe shifts by at least this distance")
    parser.add_argument("--submap-reassemble-chunks", type=int, default=25,
                        help="also trigger async submap reassembly every N new submap chunks (0 disables)")
    parser.add_argument("--submap-reassemble-interval-s", type=float, default=45.0,
                        help="also trigger async submap reassembly after this many seconds with new chunks (0 disables)")
    return parser


def _validate_args(parser, args):
    if not args.sensor_frames.is_file():
        parser.error(f"--sensor-frames does not exist: {args.sensor_frames}")
    if not args.class_config.is_file():
        parser.error(f"--class-config does not exist: {args.class_config}")
    if args.voxel_m <= 0.0:
        parser.error("--voxel-m must be positive")
    if args.scan_min_range_m < 0.0 or not math.isfinite(args.scan_min_range_m):
        parser.error("--scan-min-range-m must be non-negative")
    if args.scan_max_range_m < 0.0 or not math.isfinite(args.scan_max_range_m):
        parser.error("--scan-max-range-m must be non-negative")
    if args.scan_max_range_m > 0.0 and args.scan_max_range_m <= args.scan_min_range_m:
        parser.error("--scan-max-range-m must exceed --scan-min-range-m")
    if args.min_voxel_points < 1:
        parser.error("--min-voxel-points must be positive")
    if args.camera_max_depth_m <= 0.0:
        parser.error("--camera-max-depth-m must be positive")
    if args.z_buffer_tolerance_m < 0.0:
        parser.error("--z-buffer-tolerance-m must be non-negative")
    if args.zbuf_dilate_px < 0:
        parser.error("--zbuf-dilate-px must be non-negative")
    if args.boundary_erode_px < 0:
        parser.error("--boundary-erode-px must be non-negative")
    if args.weight_ref_range_m <= 0.0 or not math.isfinite(args.weight_ref_range_m):
        parser.error("--weight-ref-range-m must be a positive finite value")
    if args.min_views < 1:
        parser.error("--min-views must be positive")
    if not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be within [0, 1]")
    if not 0.0 <= args.single_view_min_confidence <= 1.0:
        parser.error("--single-view-min-confidence must be within [0, 1]")
    if args.max_gap_ms < 0.0:
        parser.error("--max-gap-ms must be non-negative")
    if args.fusion_rate_hz <= 0.0 or not math.isfinite(args.fusion_rate_hz):
        parser.error("--fusion-rate-hz must be a positive finite value")
    if args.publish_rate_hz <= 0.0 or not math.isfinite(args.publish_rate_hz):
        parser.error("--publish-rate-hz must be a positive finite value")
    if not args.map_frame:
        parser.error("--map-frame must be a non-empty frame name")


def main(argv=None):
    parser = build_parser()
    raw_argv = sys.argv[1:] if argv is None else argv
    if any(argument in ("-h", "--help") for argument in raw_argv):
        parser.parse_args(raw_argv)
    try:
        import rospy
    except ModuleNotFoundError as error:
        print("live_semantic_fusion.py requires the Callis ROS environment: "
              f"missing {error.name}", file=sys.stderr)
        return 2
    if argv is None:
        raw_argv = rospy.myargv()[1:]
    args = parser.parse_args(raw_argv)
    _validate_args(parser, args)

    engine = LiveSemanticMapEngine(
        voxel_m=args.voxel_m,
        class_config=args.class_config,
        sensor_frames=args.sensor_frames,
        lidar_install=args.lidar_install,
        rgb_install=args.rgb_install,
        camera_max_depth_m=args.camera_max_depth_m,
        z_buffer_tolerance_m=args.z_buffer_tolerance_m,
        min_views=args.min_views,
        min_confidence=args.min_confidence,
        single_view_min_confidence=args.single_view_min_confidence,
        max_gap_ms=args.max_gap_ms,
        zbuf_dilate_px=args.zbuf_dilate_px,
        boundary_erode_px=args.boundary_erode_px,
        weight_ref_range_m=args.weight_ref_range_m,
        denoise_isolated=args.denoise_isolated,
        height_prior=args.height_prior,
        scan_min_range_m=args.scan_min_range_m,
        scan_max_range_m=args.scan_max_range_m,
        min_voxel_points=args.min_voxel_points,
    )
    rospy.init_node("callis_live_semantic_fusion")
    t_base_lidar = None
    if args.publish_level_tf and args.map_frame != FRAME_ID:
        t_base_lidar = load_base_lidar_transform(
            args.sensor_frames, args.lidar_install)
    node = LiveSemanticFusionNode(engine, args, rospy, t_base_lidar=t_base_lidar)
    rospy.loginfo(
        "Live semantic fusion ready: voxel=%.2f m, range=[%.1f, %.1f] m, "
        "min_voxel_pts=%d, %d classes, max_depth=%.1f m, zbuf_dilate=%d px, "
        "boundary_erode=%d px, weight_ref=%.1f m, denoise_isolated=%s, "
        "height_prior=%s, filter_isolated_geom=%s(nb>=%d), smooth_passes=%d, "
        "motion_gate=(omega<=%.2f rad/s, tilt<=%.1f deg), T_lidar_camera loaded from %s (%s/%s)",
        engine.voxel_m, engine.scan_min_range_m, engine.scan_max_range_m,
        engine.min_voxel_points, engine.num_classes,
        engine.camera_max_depth_m, engine.zbuf_dilate_px,
        engine.boundary_erode_px, engine.weight_ref_range_m,
        engine.denoise_isolated, engine.height_prior,
        bool(getattr(args, "filter_isolated_geometry", False)),
        int(getattr(args, "isolated_min_neighbors", 3)),
        int(getattr(args, "smooth_semantic_passes", 0)),
        float(getattr(args, "max_write_angular_vel_rad_s", 0.0)),
        float(getattr(args, "max_write_tilt_deg", 0.0)),
        args.sensor_frames, args.lidar_install, args.rgb_install)
    rospy.loginfo("Publishing /callis/live/{semantic_map,trajectory,uav_pose,stats} "
                  "in %s (gnss_fusion=%s)", node.output_frame_id, node.gnss_fusion)
    if t_base_lidar is not None and not node.gnss_fusion:
        rospy.loginfo(
            "Level TF %s -> %s: t=%s, pitch=%.2f deg",
            args.map_frame, FRAME_ID,
            np.round(t_base_lidar[:3, 3], 4).tolist(),
            math.degrees(math.asin(max(-1.0, min(1.0, -t_base_lidar[2, 0])))))

    saved = [False]

    def save_final():
        if saved[0] or args.save_final_npz is None:
            return
        saved[0] = True
        node.stop_workers()
        with node.lock:
            if node.gnss_fusion and not engine.odom_diverged:
                needs_reassemble = (
                    node._reassemble_count == 0
                    or node._reassemble_pending
                    or node._submap_mutation_gen > node._last_reassemble_gen
                    or (
                        node.submap_store is not None
                        and node.submap_store.chunk_count > node._last_reassemble_chunk_count
                    )
                )
                if needs_reassemble:
                    node.reassemble_global_map(force=True)
            elif engine.denoise_isolated:
                engine.denoise_labels()
            engine.save_npz(args.save_final_npz, frame_id=node.output_frame_id)
            if node.trajectory:
                traj_csv = Path(args.save_final_npz).with_name("final_trajectory.csv")
                try:
                    with traj_csv.open("w", encoding="utf-8") as fh:
                        fh.write("stamp_s,lio_x_m,lio_y_m,lio_z_m\n")
                        for stamp_ns, p_xyz, _q in node.trajectory:
                            fh.write(
                                f"{int(stamp_ns) * 1e-9:.6f},{float(p_xyz[0]):.6f},"
                                f"{float(p_xyz[1]):.6f},{float(p_xyz[2]):.6f}\n"
                            )
                except Exception:
                    pass
        try:
            rospy.loginfo("Saved final semantic map to %s (frame=%s)",
                          args.save_final_npz, node.output_frame_id)
        except Exception:
            pass

    rospy.on_shutdown(save_final)

    def handle_sigterm(_signum, _frame):
        rospy.signal_shutdown("SIGTERM")

    previous_sigterm = signal.signal(signal.SIGTERM, handle_sigterm)
    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        node.stop_workers()
        save_final()
        for subscriber in node.subscribers:
            subscriber.unregister()
        node.fusion_timer.shutdown()
        node.publish_timer.shutdown()
        signal.signal(signal.SIGTERM, previous_sigterm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())