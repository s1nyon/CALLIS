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
from typing import Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holo_tile_streamer
import holo_viz_palette
import semantic_fusion_utils as fusion_utils
import semantic_projection_filters as proj_filters
import ugv_coop_layer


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

# Coalesce per-tile append chunks once a bucket grows too fragmented so the
# query path never has to concatenate thousands of tiny arrays.
_SPATIAL_CHUNK_COALESCE = 64


def build_spatial_buckets(xyz_rows, tile_m=8.0):
    """Build a 2-D spatial tile index mapping ``(tx, ty) -> [int64 rows]``.

    Designed to run lock-free on a background reassembly thread alongside
    :func:`build_voxel_index` so ``replace_map_from_arrays`` stays O(1) under
    lock.
    """
    rows = np.asarray(xyz_rows, dtype=np.float64)
    n = len(rows)
    if n == 0:
        return {}
    if rows.ndim != 2 or rows.shape[1] < 2:
        raise ValueError("xyz_rows must have shape [N, >=2]")
    tile = float(tile_m)
    tx = np.floor(rows[:, 0] / tile).astype(np.int64)
    ty = np.floor(rows[:, 1] / tile).astype(np.int64)
    tx_min = int(tx.min())
    ty_min = int(ty.min())
    span_y = int(ty.max()) - ty_min + 1
    packed = (tx - tx_min) * span_y + (ty - ty_min)
    order = np.argsort(packed, kind="stable")
    sorted_packed = packed[order]
    starts = np.flatnonzero(
        np.concatenate(([True], sorted_packed[1:] != sorted_packed[:-1])))
    ends = np.concatenate((starts[1:], [n]))
    buckets = {}
    for start, end in zip(starts, ends):
        representative = int(order[start])
        key = (int(tx[representative]), int(ty[representative]))
        buckets[key] = [
            np.ascontiguousarray(order[start:end], dtype=np.int64)
        ]
    return buckets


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
                 max_gap_ms=450.0, max_odoms=1800, min_depth_m=0.02,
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
        self._source_mask = np.empty(0, dtype=np.uint8)
        self._index = {}

        # 2-D spatial tile index: (tx, ty) -> [int64 row-index chunks].
        # Only fuse_semantic_frame()'s local-radius lookup uses it, so the
        # 0.05 m voxel grid stays untouched and lossless.
        self._spatial_tile_m = 8.0
        self._spatial_buckets = {}
        self._tile_stream = holo_tile_streamer.HoloTileStreamState(
            tile_m=self._spatial_tile_m)
        # Dedicated UAV-only tile stream for UGV ICP localization so UGV
        # never registers against its own previously written points.
        self._uav_prior_tile_stream = holo_tile_streamer.HoloTileStreamState(
            tile_m=self._spatial_tile_m)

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

    @property
    def source_mask(self):
        return self._source_mask[:self._n].copy()

    def voxel_keys(self):
        return self._keys[:self._n].copy()

    # -- 2-D spatial tile index --------------------------------------------
    def _spatial_tiles_for_xyz(self, xyz_rows):
        """Return integer ``(tx, ty)`` tile coordinates for ``[N, >=2]`` rows."""
        rows = np.asarray(xyz_rows, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] < 2:
            raise ValueError("xyz_rows must have shape [N, >=2]")
        tile_m = self._spatial_tile_m
        tx = np.floor(rows[:, 0] / tile_m).astype(np.int64)
        ty = np.floor(rows[:, 1] / tile_m).astype(np.int64)
        return tx, ty

    def _spatial_add_rows(self, row_indices, xyz_rows):
        """Append newly created rows to their ``8 m`` spatial tile buckets.

        Existing rows never need updating: their centroid stays inside its
        fixed voxel cell, which cannot straddle an 8 m tile boundary for the
        supported voxel sizes (0.05 / 0.08 / 0.10 m all divide 8.0 exactly).
        """
        rows = np.asarray(row_indices, dtype=np.int64).reshape(-1)
        if len(rows) == 0:
            return
        xyz = np.asarray(xyz_rows, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] < 2 or len(xyz) != len(rows):
            raise ValueError("xyz_rows must provide one [x, y, ...] row per index")
        tx, ty = self._spatial_tiles_for_xyz(xyz)
        if len(rows) == 1:
            order = np.zeros(1, dtype=np.int64)
            starts = np.zeros(1, dtype=np.int64)
            ends = np.ones(1, dtype=np.int64)
        else:
            tx_min = int(tx.min())
            ty_min = int(ty.min())
            span_y = int(ty.max()) - ty_min + 1
            packed = (tx - tx_min) * span_y + (ty - ty_min)
            order = np.argsort(packed, kind="stable")
            sorted_packed = packed[order]
            starts = np.flatnonzero(
                np.concatenate(([True], sorted_packed[1:] != sorted_packed[:-1])))
            ends = np.concatenate((starts[1:], [len(order)]))
        touched_tiles = []
        for start, end in zip(starts, ends):
            representative = int(order[start])
            key = (int(tx[representative]), int(ty[representative]))
            touched_tiles.append(key)
            chunk = np.ascontiguousarray(
                rows[order[start:end]], dtype=np.int64)
            chunks = self._spatial_buckets.get(key)
            if chunks is None:
                self._spatial_buckets[key] = [chunk]
            else:
                chunks.append(chunk)
                if len(chunks) > _SPATIAL_CHUNK_COALESCE:
                    self._spatial_buckets[key] = [np.concatenate(chunks)]
        if touched_tiles:
            self._tile_stream.mark_dirty(touched_tiles)

    def _spatial_rebuild(self):
        """Rebuild the tile index vectorially after a wholesale map swap."""
        if self._n <= 0:
            self._spatial_buckets = {}
            return
        self._spatial_buckets = build_spatial_buckets(
            self._xyz[:self._n], tile_m=self._spatial_tile_m)

    def _spatial_query_candidates(self, cam_xyz, radius_m, xy_bounds=None):
        """Return rows within ``radius_m`` of ``cam_xyz`` using local tiles only.

        When ``xy_bounds=(xmin, xmax, ymin, ymax)`` (e.g. the 2-D AABB of the
        camera frustum) is supplied, the tile scan is further intersected with
        that box so tiles behind or outside the camera FOV are never touched.
        The exact 3-D squared-distance test runs on the gathered local rows.
        """
        empty = np.empty(0, dtype=np.int64)
        if self._n == 0 or not self._spatial_buckets:
            return empty
        center = np.asarray(cam_xyz, dtype=np.float64).reshape(-1)
        if center.shape[0] < 3:
            raise ValueError("cam_xyz must have shape [3]")
        radius = float(radius_m)
        if not math.isfinite(radius) or radius < 0.0:
            return empty
        tile_m = self._spatial_tile_m
        # If an 8 m tile boundary could cut a voxel cell (non-divisor voxel
        # sizes), widen the tile scan by one so the true point can never be
        # missed; the exact distance filter below removes the extra rows.
        ratio = tile_m / self.voxel_m
        aligned = abs(ratio - round(ratio)) <= 1e-9 * max(1.0, abs(ratio))
        pad = 0 if aligned else int(math.ceil(self.voxel_m / tile_m - 1e-12))
        cx, cy = float(center[0]), float(center[1])
        xmin = cx - radius
        xmax = cx + radius
        ymin = cy - radius
        ymax = cy + radius
        if xy_bounds is not None:
            bx0, bx1, by0, by1 = (float(v) for v in xy_bounds)
            if (math.isfinite(bx0) and math.isfinite(bx1)
                    and math.isfinite(by0) and math.isfinite(by1)):
                xmin = max(xmin, bx0)
                xmax = min(xmax, bx1)
                ymin = max(ymin, by0)
                ymax = min(ymax, by1)
                if xmin > xmax or ymin > ymax:
                    return empty
        tx0 = int(math.floor(xmin / tile_m)) - pad
        tx1 = int(math.floor(xmax / tile_m)) + pad
        ty0 = int(math.floor(ymin / tile_m)) - pad
        ty1 = int(math.floor(ymax / tile_m)) + pad
        chunks = []
        buckets = self._spatial_buckets
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                bucket = buckets.get((tx, ty))
                if bucket:
                    chunks.extend(bucket)
        if not chunks:
            return empty
        candidates = (np.concatenate(chunks)
                      if len(chunks) > 1
                      else chunks[0].astype(np.int64, copy=False))
        # Every row belongs to exactly one tile bucket and is appended once on
        # creation, so candidates are already strictly unique without an O(K log K)
        # np.unique sort.
        delta = self._xyz[candidates] - center[:3]
        squared_distance = np.einsum("ij,ij->i", delta, delta)
        return candidates[squared_distance <= radius * radius].astype(
            np.int64, copy=False)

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
        source_mask = np.empty(capacity, dtype=np.uint8)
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
            source_mask[:self._n] = self._source_mask[:self._n]
        self._xyz, self._keys, self._counts = xyz, keys, counts
        self._scores, self._observations = scores, observations
        self._votes = votes
        self._labels, self._confidence = labels, confidence
        self._colors = colors
        self._source_mask = source_mask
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

    def add_scan(self, xyz_array, sensor_origin_xyz=None,
                 source_bit=ugv_coop_layer.SOURCE_UAV):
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
        src_u8 = np.uint8(source_bit)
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
            self._source_mask[row] |= src_u8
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
            self._source_mask[start:stop] = src_u8
            new_packed = [packed_keys[i] for i in np.flatnonzero(new_mask)]
            self._index.update(zip(new_packed, range(start, stop)))
            self._n = stop
            self._spatial_add_rows(
                np.arange(start, stop, dtype=np.int64), self._xyz[start:stop])
            if int(source_bit) & int(ugv_coop_layer.SOURCE_UAV):
                uav_dirty = holo_tile_streamer.tiles_for_xyz(
                    self._xyz[start:stop], tile_m=self._spatial_tile_m
                )
                if uav_dirty:
                    self._uav_prior_tile_stream.mark_dirty(uav_dirty)
        return new_count

    def add_ugv_blindspot_scan(
        self,
        xyz_array,
        suppress_z_voxels=3,
        suppress_xy_voxels=1,
    ):
        """Merge UGV scan into live map without creating double-layer shells near UAV voxels.

        Points landing on an existing voxel update it as SOURCE_BOTH.  New candidate
        voxels that sit within ``+-suppress_z_voxels`` vertically or
        ``+-suppress_xy_voxels`` horizontally of an existing UAV voxel are skipped
        so concentric VLP-16 road rings and thickened wall skins never appear live.
        """
        points = np.asarray(xyz_array, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] < 3 or len(points) == 0:
            return 0
        points = points[:, :3]
        finite = np.isfinite(points).all(axis=1)
        if not np.all(finite):
            points = points[finite]
        if len(points) == 0:
            return 0
        keys = np.floor(points / self.voxel_m).astype(np.int64)
        packed = _pack_voxel_keys(keys)
        index_get = self._index.get
        src_mask = self._source_mask
        uav_bit = int(ugv_coop_layer.SOURCE_UAV)
        offsets = []
        for dz in range(1, int(suppress_z_voxels) + 1):
            offsets.append((0, 0, dz))
            offsets.append((0, 0, -dz))
        for dxy in range(1, int(suppress_xy_voxels) + 1):
            offsets.append((dxy, 0, 0))
            offsets.append((-dxy, 0, 0))
            offsets.append((0, dxy, 0))
            offsets.append((0, -dxy, 0))

        keep = np.ones(len(points), dtype=bool)
        if offsets and self._n > 0:
            # Check unique keys once rather than per raw point.
            uniq_keys, inv = np.unique(keys, axis=0, return_inverse=True)
            uniq_packed = _pack_voxel_keys(uniq_keys)
            uniq_keep = np.ones(len(uniq_keys), dtype=bool)
            for idx_u, pkey in enumerate(uniq_packed):
                row = index_get(pkey, -1)
                if row >= 0:
                    # Exact voxel match: keep so centroid/source_mask updates.
                    continue
                kx, ky, kz = int(uniq_keys[idx_u, 0]), int(uniq_keys[idx_u, 1]), int(uniq_keys[idx_u, 2])
                for dx, dy, dz in offsets:
                    nkey = (((kx + dx + (1 << 20)) << 42)
                            | ((ky + dy + (1 << 20)) << 21)
                            | (kz + dz + (1 << 20)))
                    nrow = index_get(nkey, -1)
                    if nrow >= 0 and (int(src_mask[nrow]) & uav_bit):
                        uniq_keep[idx_u] = False
                        break
            keep = uniq_keep[inv]
        if not np.any(keep):
            return 0
        return self.add_scan(
            points[keep], source_bit=ugv_coop_layer.SOURCE_UGV
        )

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
    def fuse_camera_semantic_frame(
        self,
        stamp_ns,
        class_ids_hw,
        confidence_u8_hw,
        K_3x3,
        t_map_camera,
        source_weight=1.0,
        source_bit=ugv_coop_layer.SOURCE_UAV,
        max_depth_m=None,
        height_prior=None,
        return_votes=False,
        bracket=None,
    ):
        """Project one camera semantic frame (UAV or UGV) into the shared voxel map."""
        start = time.perf_counter()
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
        t_camera_init_camera = np.asarray(t_map_camera, dtype=np.float64).reshape(4, 4)
        cam_max_depth = (
            float(self.camera_max_depth_m)
            if max_depth_m is None
            else float(max_depth_m)
        )
        use_height_prior = (
            self.height_prior if height_prior is None else bool(height_prior)
        )
        src_weight = float(source_weight)
        src_bit = np.uint8(source_bit)

        n = self._n
        if n:
            cam_pos = t_camera_init_camera[:3, 3]
            rotation = t_camera_init_camera[:3, :3]
            xy_bounds = None
            fx, fy = float(k[0, 0]), float(k[1, 1])
            cx_k, cy_k = float(k[0, 2]), float(k[1, 2])
            if fx > 1e-6 and fy > 1e-6 and width > 0 and height > 0:
                rmax = cam_max_depth
                u0 = (-0.5 - cx_k) / fx * rmax
                u1 = (float(width) - 0.5 - cx_k) / fx * rmax
                v0 = (-0.5 - cy_k) / fy * rmax
                v1 = (float(height) - 0.5 - cy_k) / fy * rmax
                frustum_cam = np.asarray(
                    [
                        [0.0, 0.0, 0.0],
                        [u0, v0, rmax],
                        [u1, v0, rmax],
                        [u0, v1, rmax],
                        [u1, v1, rmax],
                    ],
                    dtype=np.float64,
                )
                frustum_map = frustum_cam @ rotation.T + cam_pos
                pad_m = float(self.voxel_m)
                xy_bounds = (
                    float(frustum_map[:, 0].min()) - pad_m,
                    float(frustum_map[:, 0].max()) + pad_m,
                    float(frustum_map[:, 1].min()) - pad_m,
                    float(frustum_map[:, 1].max()) + pad_m,
                )
            candidate_rows = self._spatial_query_candidates(
                cam_pos, cam_max_depth, xy_bounds=xy_bounds)
        else:
            candidate_rows = np.empty(0, dtype=np.int64)
        candidate_count = len(candidate_rows)

        voted_rows = np.empty(0, dtype=np.int64)
        voted_cols = np.empty(0, dtype=np.int64)
        voted_scores = np.empty(0, dtype=np.float32)
        visible_count = 0
        if candidate_count:
            rotation = t_camera_init_camera[:3, :3]
            camera_xyz = (self._xyz[candidate_rows]
                          - t_camera_init_camera[:3, 3]) @ rotation
            depth = camera_xyz[:, 2]
            distance = np.linalg.norm(camera_xyz, axis=1)
            valid = ((depth > self.min_depth_m)
                     & (depth < cam_max_depth)
                     & (distance >= self.min_depth_m)
                     & (distance <= cam_max_depth))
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
                    if use_height_prior and np.any(keep) and candidate_count >= 20:
                        local_ground_z = float(
                            np.percentile(self._xyz[candidate_rows, 2], 5.0)
                        )
                        h_ag = self._xyz[rows, 2] - local_ground_z
                        bad_ground = (
                            np.isin(predicted, (1, 5, 6)) & (h_ag > 2.5)
                        )
                        bad_vehicle = (predicted == 7) & (h_ag > 3.2)
                        keep = keep & ~(bad_ground | bad_vehicle)
                        if src_bit == ugv_coop_layer.SOURCE_UGV and np.any(keep):
                            # Horizontal ground camera grazes flat asphalt near
                            # the horizon and can bleed distant buildings/cars
                            # onto low UAV road voxels; protect ground surfaces.
                            bad_ugv_low_vertical = (
                                np.isin(predicted, (2, 3)) & (h_ag < 0.45)
                            )
                            is_uav_road = (
                                (self._labels[rows] == 1)
                                & (
                                    (
                                        self._source_mask[rows]
                                        & np.uint8(ugv_coop_layer.SOURCE_UAV)
                                    )
                                    != 0
                                )
                            )
                            bad_ugv_road_overwrite = (
                                is_uav_road
                                & np.isin(predicted, (2, 3, 7))
                                & (h_ag < 0.85)
                            )
                            keep = keep & ~(
                                bad_ugv_low_vertical | bad_ugv_road_overwrite
                            )
                    if np.any(keep):
                        voted_rows = rows[keep]
                        voted_cols = columns[keep].astype(np.int64)
                        weight = proj_filters.distance_vote_weight(
                            z[keep], ref_range_m=self.weight_ref_range_m)
                        voted_scores = (
                            pixel_confidence[keep] * weight * src_weight
                        ).astype(np.float32)
                        self._scores[voted_rows, voted_cols] += voted_scores
                        self._votes[voted_rows, voted_cols] += 1
                        self._observations[voted_rows] += 1
                        self._source_mask[voted_rows] |= src_bit
                        labels, map_confidence, _ = (
                            fusion_utils.finalize_vote_labels(
                                self._votes[voted_rows],
                                self._scores[voted_rows],
                                self._observations[voted_rows],
                                self.class_ids,
                                self.min_views,
                                single_view_min_confidence=(
                                    self.single_view_min_confidence)))
                        changed_mask = self._labels[voted_rows] != labels
                        self._labels[voted_rows] = labels
                        self._confidence[voted_rows] = map_confidence
                        self._colors[voted_rows] = self._palette[labels]
                        if np.any(changed_mask):
                            changed_tiles = holo_tile_streamer.tiles_for_xyz(
                                self._xyz[voted_rows[changed_mask]],
                                tile_m=self._spatial_tile_m,
                            )
                            if changed_tiles:
                                self._tile_stream.mark_dirty(changed_tiles)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if src_bit == ugv_coop_layer.SOURCE_UAV:
            self.fused_frames += 1
            self.last_fusion_ms = elapsed_ms
            self.last_fusion_stamp_ns = int(stamp_ns)
        out = {
            "stamp_ns": int(stamp_ns),
            "accepted": True,
            "candidate_voxels": candidate_count,
            "visible_voxels": visible_count,
            "voted_voxels": int(len(voted_rows)),
            "fusion_ms": elapsed_ms,
            "fused_frames": self.fused_frames,
            "odom_bracket_ns": bracket,
        }
        if return_votes:
            out["voted_keys"] = (
                self._keys[voted_rows].copy()
                if len(voted_rows)
                else np.empty((0, 3), dtype=np.int64)
            )
            out["voted_columns"] = voted_cols
            out["voted_scores"] = voted_scores
            out["voted_xyz"] = (
                self._xyz[voted_rows].copy()
                if len(voted_rows)
                else np.empty((0, 3), dtype=np.float64)
            )
        return out

    def fuse_semantic_frame(self, stamp_ns, class_ids_hw, confidence_u8_hw, K_3x3):
        """Project one UAV semantic frame into the current incremental map.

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
        # Validate inputs before odom check (preserves legacy ValueError contract).
        class_ids = np.asarray(class_ids_hw)
        confidence = np.asarray(confidence_u8_hw)
        if class_ids.ndim != 2 or confidence.shape != class_ids.shape:
            raise ValueError("class_ids_hw and confidence_u8_hw must share [H, W]")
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
        return self.fuse_camera_semantic_frame(
            stamp_ns,
            class_ids,
            confidence,
            K_3x3,
            t_camera_init_camera,
            source_weight=1.0,
            source_bit=ugv_coop_layer.SOURCE_UAV,
            bracket=bracket,
        )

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

    def snapshot_publish_arrays_with_labels(self, min_points=None):
        """Copy ``(xyz float32 [N,3], colors uint8 [N,3], labels uint8 [N])``.

        Full-resolution variant used only by the opt-in UGV band export; the
        legacy :meth:`snapshot_publish_arrays` contract is unchanged.
        """
        n = self._n
        mask = self._export_mask(min_points=min_points)
        if mask is not None:
            return (
                np.array(self._xyz[:n][mask], dtype=np.float32, copy=True),
                np.array(self._colors[:n][mask], dtype=np.uint8, copy=True),
                np.array(self._labels[:n][mask], dtype=np.uint8, copy=True),
            )
        return (
            np.array(self._xyz[:n], dtype=np.float32, copy=True),
            np.array(self._colors[:n], dtype=np.uint8, copy=True),
            np.array(self._labels[:n], dtype=np.uint8, copy=True),
        )

    def snapshot_tile_arrays(self, tile_key, min_points=None):
        """Copy ``(xyz float32 [M,3], colors uint8 [M,3], labels uint8 [M])`` for one 8 m tile."""
        chunks = self._spatial_buckets.get(tile_key)
        if not chunks or self._n == 0:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.uint8),
                np.empty((0,), dtype=np.uint8),
            )
        rows = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        threshold = (
            self.min_voxel_points if min_points is None else int(min_points)
        )
        if threshold > 1 and len(rows):
            rows = rows[self._counts[rows] >= threshold]
        if len(rows) == 0:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.uint8),
                np.empty((0,), dtype=np.uint8),
            )
        return (
            np.ascontiguousarray(self._xyz[rows], dtype=np.float32),
            np.ascontiguousarray(self._colors[rows], dtype=np.uint8),
            np.ascontiguousarray(self._labels[rows], dtype=np.uint8),
        )

    def pop_dirty_tile_batch(self, max_tiles=16, priority_xy=None):
        """Pop up to ``max_tiles`` dirty/deleted spatial tiles for incremental RViz publish."""
        return self._tile_stream.pop_batch(
            max_tiles=max_tiles, priority_xy=priority_xy)

    def request_tile_resync(self):
        """Bump tile generation and queue every active tile for a full RViz resync."""
        return self._tile_stream.request_full_resync(
            self._spatial_buckets.keys())

    def tile_stream_stats(self):
        """Return tile streaming diagnostics."""
        return self._tile_stream.stats()

    def snapshot_uav_prior_tile_arrays(
        self, tile_key, z_min=-0.8, z_max=4.8, downsample_m=0.10
    ):
        """Copy pure UAV-only ``xyz float32 [K, 3]`` in one 8 m tile for UGV ICP."""
        chunks = self._spatial_buckets.get(tile_key)
        if not chunks or self._n == 0:
            return np.empty((0, 3), dtype=np.float32)
        rows = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        if len(rows) == 0:
            return np.empty((0, 3), dtype=np.float32)
        uav_mask = (self._source_mask[rows] & np.uint8(ugv_coop_layer.SOURCE_UAV)) != 0
        if not np.any(uav_mask):
            return np.empty((0, 3), dtype=np.float32)
        rows = rows[uav_mask]
        xyz = self._xyz[rows]
        z_keep = (xyz[:, 2] >= float(z_min)) & (xyz[:, 2] <= float(z_max))
        if not np.any(z_keep):
            return np.empty((0, 3), dtype=np.float32)
        xyz = xyz[z_keep]
        leaf = float(downsample_m)
        if leaf > 1e-4 and len(xyz) > 1:
            q = np.floor(xyz / leaf).astype(np.int64)
            _, first_idx = np.unique(q, axis=0, return_index=True)
            xyz = xyz[first_idx]
        return np.ascontiguousarray(xyz, dtype=np.float32)

    def pop_dirty_uav_prior_tile_batch(self, max_tiles=24, priority_xy=None):
        return self._uav_prior_tile_stream.pop_batch(
            max_tiles=max_tiles, priority_xy=priority_xy
        )

    def request_uav_prior_resync(self):
        return self._uav_prior_tile_stream.request_full_resync(
            self._spatial_buckets.keys()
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

    def snapshot_source_arrays(self, min_points=None):
        """Return ``(xyz_float32, source_mask_uint8, labels_uint8)`` snapshot."""
        n = self._n
        if n == 0:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty(0, dtype=np.uint8),
                np.empty(0, dtype=np.uint8),
            )
        mask = self._export_mask(min_points=min_points)
        if mask is None:
            return (
                np.ascontiguousarray(self._xyz[:n], dtype=np.float32),
                self._source_mask[:n].copy(),
                self._labels[:n].copy(),
            )
        return (
            np.ascontiguousarray(self._xyz[:n][mask], dtype=np.float32),
            self._source_mask[:n][mask].copy(),
            self._labels[:n][mask].copy(),
        )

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
        prebuilt_spatial_buckets=None,
        source_mask=None,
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
            self._spatial_buckets = {}
            self._tile_stream.mark_generation_reset(())
            self._uav_prior_tile_stream.mark_generation_reset(())
            self._xyz = np.empty((0, 3), dtype=np.float64)
            self._keys = np.empty((0, 3), dtype=np.int64)
            self._counts = np.empty(0, dtype=np.uint32)
            self._scores = np.empty((0, self.num_classes), dtype=np.float32)
            self._votes = np.empty((0, self.num_classes), dtype=np.uint16)
            self._observations = np.empty(0, dtype=np.uint32)
            self._labels = np.empty(0, dtype=np.uint8)
            self._confidence = np.empty(0, dtype=np.float32)
            self._colors = np.empty((0, 3), dtype=np.uint8)
            self._source_mask = np.empty(0, dtype=np.uint8)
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
        self._source_mask = (
            np.ascontiguousarray(source_mask, dtype=np.uint8)
            if source_mask is not None
            else np.full(n, ugv_coop_layer.SOURCE_UAV, dtype=np.uint8)
        )
        self._index = (
            prebuilt_index if prebuilt_index is not None else build_voxel_index(keys)
        )
        self._capacity = n
        self._n = n
        if prebuilt_spatial_buckets is not None:
            self._spatial_buckets = prebuilt_spatial_buckets
        else:
            self._spatial_rebuild()
        # Refresh tiles in place (same generation) so RViz keeps previously
        # built map continuously visible during periodic GNSS submap reassembly.
        self._tile_stream.mark_inplace_refresh(self._spatial_buckets.keys())
        # For UGV ICP localizer, bump generation so stale pre-reassembly UAV tiles
        # are flushed immediately and replaced by the post-reassembly UAV prior.
        self._uav_prior_tile_stream.mark_generation_reset(
            self._spatial_buckets.keys()
        )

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
            source_out = self._source_mask[:n][mask].copy()
        else:
            xyz, rgb_packed = self.export_pointcloud_arrays(min_points=1)
            keys_out = self.voxel_keys()
            labels_out = self._labels[:n].copy()
            confidence_out = self._confidence[:n].copy()
            obs_out = self._observations[:n].copy()
            scores_out = self._scores[:n].copy()
            votes_out = self._votes[:n].copy()
            counts_out = self._counts[:n].copy()
            source_out = self._source_mask[:n].copy()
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
            source_mask=source_out,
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


def _make_labeled_pointcloud2(xyz, labels, stamp, frame_id=FRAME_ID):
    """Publish a compact 16-byte ``x/y/z/label`` cloud for ``ugv_nav_node``.

    Layout: x f4@0, y f4@4, z f4@8, label u1@12 with three padding bytes, so
    ``point_step=16`` stays 4-byte aligned and matches
    ``unpack_semantic_pointcloud2`` in ``ugv_nav_node.py``.
    """
    from sensor_msgs.msg import PointField, PointCloud2

    points = np.asarray(xyz, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("xyz must have shape [N, 3]")
    label_array = np.asarray(labels).reshape(-1)
    if len(label_array) != len(points):
        raise ValueError("labels must have one entry per point")
    label_array = label_array.astype(np.uint8, copy=False)

    raw = np.zeros((len(points), 16), dtype=np.uint8)
    if len(points):
        float_bytes = np.ascontiguousarray(
            points, dtype="<f4").view(np.uint8).reshape(-1, 12)
        raw[:, :12] = float_bytes
        raw[:, 12] = label_array
    message = PointCloud2()
    message.header.stamp = stamp
    message.header.frame_id = frame_id
    message.height = 1
    message.width = int(len(points))
    message.fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
        PointField("label", 12, PointField.UINT8, 1),
    ]
    message.is_bigendian = False
    message.point_step = 16
    message.row_step = 16 * int(len(points))
    message.data = raw.tobytes()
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


def check_scan_ground_sanity(
    xyz_map,
    min_z_m=-1.1,
    max_underground_frac=0.20,
) -> Tuple[bool, str]:
    """Reject severely tilted/corrupted scans from a low-altitude map write.

    A healthy road/building scan keeps almost all returns at or above the
    ground plane.  When more than ``max_underground_frac`` of the finite
    points fall below ``min_z_m`` the scan is usually captured during a hard
    tilt/roll (or the pose is corrupted), so writing it would smear an
    underground fan through the map.  Empty and small (< 50 point) arrays are
    accepted so startup/sparse frames never trigger the guard.

    Returns ``(True, "")`` when the scan is safe to write, otherwise
    ``(False, reason)``.
    """
    points = np.asarray(xyz_map, dtype=np.float64)
    if points.size == 0 or points.ndim != 2 or points.shape[1] < 3:
        return True, ""
    points = points[:, :3]
    finite = np.all(np.isfinite(points), axis=1)
    points = points[finite]
    if len(points) < 50:
        return True, ""
    underground = int(np.count_nonzero(points[:, 2] < float(min_z_m)))
    underground_frac = underground / float(len(points))
    if underground_frac > float(max_underground_frac):
        return False, (
            "underground_frac=%.2f>%.2f (below z=%.2fm)"
            % (underground_frac, float(max_underground_frac), float(min_z_m))
        )
    return True, ""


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


# ---------------------------------------------------------------------------
# Opt-in UGV band / RViz thinning exports (pure NumPy; no ROS)
# ---------------------------------------------------------------------------
# Priority inside one dedup cube: lethal obstacles > drivable ground > unknown.
# Road/unknown returns may never overwrite a clearance voxel of the same cube.
_UGV_LETHAL_CLASS_IDS = (2, 3, 7)
_UGV_GROUND_CLASS_IDS = (1, 4, 5, 6, 8)
_UGV_LABEL_PRIORITY = np.full(256, 1, dtype=np.int8)
_UGV_LABEL_PRIORITY[0] = 2
_UGV_LABEL_PRIORITY[255] = 2
_UGV_LABEL_PRIORITY[list(_UGV_LETHAL_CLASS_IDS)] = 0


def extract_ugv_band_points(xyz, labels, z_min=-1.2, z_max=2.3, voxel_m=0.10):
    """Extract the full-resolution map's UGV-height semantic band.

    Keeps finite points with ``z_min <= z <= z_max``.  When ``voxel_m > 0``,
    deduplicates them into ``voxel_m`` cubes keeping exactly one representative
    per cube.  Within a cube, lethal classes ``2`` (building), ``3``
    (vegetation) and ``7`` (vehicle) outrank drivable ground ``1/4/5/6/8``,
    which outranks unknown/ignore ``0/255``; a road or unknown return therefore
    can never erase a vehicle/building/tree clearance voxel.

    Returns ``(xyz_out float32 [M, 3], labels_out uint8 [M])`` in input order.
    """
    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("xyz must have shape [N, >=3]")
    points = points[:, :3]
    label_array = np.asarray(labels).reshape(-1)
    if len(label_array) != len(points):
        raise ValueError("labels must have one entry per point")
    label_array = label_array.astype(np.uint8, copy=False)

    if not (math.isfinite(float(z_min)) and math.isfinite(float(z_max))):
        raise ValueError("z_min and z_max must be finite")
    if float(z_min) > float(z_max):
        raise ValueError("z_min must not exceed z_max")
    if not math.isfinite(float(voxel_m)):
        raise ValueError("voxel_m must be finite")

    finite = np.isfinite(points).all(axis=1)
    finite &= (points[:, 2] >= float(z_min)) & (points[:, 2] <= float(z_max))
    points = points[finite]
    label_array = label_array[finite]
    if float(voxel_m) <= 0.0 or len(points) == 0:
        return (
            np.ascontiguousarray(points, dtype=np.float32),
            np.ascontiguousarray(label_array, dtype=np.uint8),
        )

    keys = np.floor(points / float(voxel_m)).astype(np.int64)
    ranks = _UGV_LABEL_PRIORITY[label_array].astype(np.uint64)
    _band_bias = 1 << 19
    _band_min = -(1 << 19)
    _band_max = (1 << 19) - 1
    if (
        int(keys.min()) >= _band_min
        and int(keys.max()) <= _band_max
    ):
        # Single-pass uint64 sort: 20 bits per axis (60 bits total, covering
        # +/-52 km at 0.10 m) in bits [2..61], priority rank (0=lethal,
        # 1=ground, 2=unknown) in bits [0..1].
        packed_voxel = (
            ((keys[:, 0] + _band_bias).astype(np.uint64) << np.uint64(40))
            | ((keys[:, 1] + _band_bias).astype(np.uint64) << np.uint64(20))
            | (keys[:, 2] + _band_bias).astype(np.uint64)
        )
        sort_key = (packed_voxel << np.uint64(2)) | ranks
        order = np.argsort(sort_key, kind="mergesort")
        sorted_voxels = packed_voxel[order]
        keep_mask = np.empty(len(sorted_voxels), dtype=bool)
        keep_mask[0] = True
        keep_mask[1:] = sorted_voxels[1:] != sorted_voxels[:-1]
        chosen = order[keep_mask]
    else:
        index = np.arange(len(points), dtype=np.int64)
        order = np.lexsort((index, ranks, keys[:, 2], keys[:, 1], keys[:, 0]))
        ordered_keys = keys[order]
        _, first = np.unique(ordered_keys, axis=0, return_index=True)
        chosen = order[first]
    chosen.sort()
    return (
        np.ascontiguousarray(points[chosen], dtype=np.float32),
        np.ascontiguousarray(label_array[chosen], dtype=np.uint8),
    )


def decimate_viz_cloud(xyz, colors, max_points):
    """Return a deterministic evenly-strided RViz subset of at most max_points.

    Only the opt-in visualization topic is thinned; the internal voxel map and
    :meth:`LiveSemanticMapEngine.save_npz` always stay at full resolution.
    ``max_points <= 0`` or an already-small cloud returns the inputs unchanged.
    """
    points = np.asarray(xyz)
    color_array = np.asarray(colors)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("xyz must have shape [N, >=3]")
    if color_array.ndim != 2 or color_array.shape[1] != 3:
        raise ValueError("colors must have shape [N, 3]")
    if len(points) != len(color_array):
        raise ValueError("xyz and colors must have the same number of rows")

    limit = int(max_points)
    if limit <= 0 or len(points) <= limit:
        return xyz, colors
    indices = np.linspace(0, len(points) - 1, limit, dtype=np.int64)
    return (
        np.ascontiguousarray(points[indices]),
        np.ascontiguousarray(color_array[indices]),
    )


def decimate_viz_cloud_with_labels(xyz, colors, labels, max_points):
    """Deterministic evenly-strided RViz subset keeping labels aligned."""
    points = np.asarray(xyz)
    color_array = np.asarray(colors)
    label_array = None if labels is None else np.asarray(labels)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("xyz must have shape [N, >=3]")
    if color_array.ndim != 2 or color_array.shape[1] != 3:
        raise ValueError("colors must have shape [N, 3]")
    if len(points) != len(color_array):
        raise ValueError("xyz and colors must have the same number of rows")
    if label_array is not None and (
        label_array.ndim != 1 or len(label_array) != len(points)
    ):
        raise ValueError("labels must have shape [N]")

    limit = int(max_points)
    if limit <= 0 or len(points) <= limit:
        return xyz, colors, labels
    indices = np.linspace(0, len(points) - 1, limit, dtype=np.int64)
    return (
        np.ascontiguousarray(points[indices]),
        np.ascontiguousarray(color_array[indices]),
        None if label_array is None else np.ascontiguousarray(label_array[indices]),
    )


def filter_dynamic_agent_points(
    xyz_map,
    agent_xyz,
    radius_m,
    z_min_offset_m=0.12,
    z_max_offset_m=1.60,
):
    """Return boolean keep-mask removing above-ground returns on a dynamic friendly agent.

    Only removes points inside the horizontal cylinder ``radius_m`` AND strictly
    above the road surface (``z >= agent_z + z_min_offset_m``) up to
    ``agent_z + z_max_offset_m`` so the ground underneath the agent stays intact.
    """
    arr = np.asarray(xyz_map, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
        return np.ones(0, dtype=bool)
    if agent_xyz is None or float(radius_m) <= 0.0:
        return np.ones(arr.shape[0], dtype=bool)
    ax, ay, az = float(agent_xyz[0]), float(agent_xyz[1]), float(agent_xyz[2])
    if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
        return np.ones(arr.shape[0], dtype=bool)
    dx = arr[:, 0] - ax
    dy = arr[:, 1] - ay
    r2 = float(radius_m) * float(radius_m)
    in_agent = (
        ((dx * dx + dy * dy) <= r2)
        & (arr[:, 2] >= az + float(z_min_offset_m))
        & (arr[:, 2] <= az + float(z_max_offset_m))
    )
    return ~in_agent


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

        # Opt-in low-bandwidth map exports; empty topics keep the legacy path.
        self.ugv_band_topic = str(
            getattr(args, "ugv_band_topic", "") or "").strip()
        self.viz_topic = str(getattr(args, "viz_topic", "") or "").strip()
        self.ugv_band_z_min = float(getattr(args, "ugv_band_z_min", -1.2))
        self.ugv_band_z_max = float(getattr(args, "ugv_band_z_max", 2.3))
        self.ugv_band_voxel_m = float(getattr(args, "ugv_band_voxel_m", 0.10))
        self.viz_max_points = int(getattr(args, "viz_max_points", 0))
        self.viz_tiled = bool(getattr(args, "viz_tiled", False))
        self.viz_tile_rate_hz = float(getattr(args, "viz_tile_rate_hz", 4.0))
        self.viz_tiles_per_tick = int(getattr(args, "viz_tiles_per_tick", 16))
        self._last_viz_connections = 0
        self._viz_tiles_sent = 0
        self.viz_style = str(getattr(args, "viz_style", "solid") or "solid").strip()
        self.viz_z_min = float(getattr(args, "viz_z_min", -0.5))
        self.viz_z_max = float(getattr(args, "viz_z_max", 12.0))
        self.viz_bead_spacing_m = float(getattr(args, "viz_bead_spacing_m", 4.0))
        self._optional_map_topics = bool(self.ugv_band_topic or self.viz_topic)

        # Decouple 20 Hz UAV pose/trajectory publishing from the slow map timer
        # so RViz keeps rendering silky-smooth motion, and optionally throttle
        # only the opt-in --viz-topic cloud.
        pose_rate_hz = float(getattr(args, "pose_rate_hz", 20.0))
        self._pose_min_interval_s = (
            1.0 / pose_rate_hz if pose_rate_hz > 0.0 else math.inf
        )
        self._last_pose_pub_mono_s = -math.inf
        self._last_traj_pub_mono_s = -math.inf
        self._viz_publish_interval_s = max(
            0.0, float(getattr(args, "viz_publish_interval_s", 0.0)))
        self._last_viz_pub_mono_s = -math.inf
        self._last_viz_points = None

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
        self._last_reassemble_duration_s = 0.0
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
        self._motion_gate_hold_until_ns = 0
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

        from geometry_msgs.msg import Point, PoseStamped
        from nav_msgs.msg import Odometry, Path
        from sensor_msgs.msg import CameraInfo, Image, PointCloud2
        from std_msgs.msg import ColorRGBA, Empty, String
        from visualization_msgs.msg import Marker, MarkerArray

        self._Point = Point
        self._PoseStamped = PoseStamped
        self._Path = Path
        self._ColorRGBA = ColorRGBA
        self._String = String
        self._Marker = Marker
        self._MarkerArray = MarkerArray
        self.publishers = {
            "map": rospy.Publisher("/callis/live/semantic_map", PointCloud2,
                                   queue_size=1, latch=True),
            "trajectory": rospy.Publisher("/callis/live/trajectory", Path,
                                          queue_size=1, latch=True),
            "trajectory_beads": rospy.Publisher(
                "/callis/live/trajectory_beads", MarkerArray,
                queue_size=1, latch=True),
            "pose": rospy.Publisher("/callis/live/uav_pose", PoseStamped,
                                    queue_size=1),
            "stats": rospy.Publisher("/callis/live/stats", String, queue_size=1),
        }
        if self.ugv_band_topic:
            self.publishers["ugv_band"] = rospy.Publisher(
                self.ugv_band_topic, PointCloud2, queue_size=1, latch=True)
        if self.viz_topic:
            if self.viz_tiled:
                self.publishers["viz"] = rospy.Publisher(
                    self.viz_topic, PointCloud2, queue_size=64, latch=False)
            else:
                self.publishers["viz"] = rospy.Publisher(
                    self.viz_topic, PointCloud2, queue_size=1, latch=True)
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
        self._dynamic_mask_topic = str(getattr(args, "mask_dynamic_pose_topic", "") or "").strip()
        self._dynamic_mask_radius_m = max(0.0, float(getattr(args, "mask_dynamic_radius_m", 1.15)))
        self._dynamic_mask_max_age_s = max(0.1, float(getattr(args, "mask_dynamic_max_age_s", 2.5)))
        self._dynamic_agent_xyz = None
        self._dynamic_agent_mono_s = -math.inf
        self.masked_dynamic_points = 0
        if self._dynamic_mask_topic and self._dynamic_mask_radius_m > 0.0:
            self.subscribers.append(
                rospy.Subscriber(
                    self._dynamic_mask_topic,
                    PoseStamped,
                    self.dynamic_agent_pose_callback,
                    queue_size=5,
                )
            )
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
        self.viz_tile_timer = None
        if self.viz_topic and self.viz_tiled:
            self.subscribers.append(
                rospy.Subscriber(
                    f"{self.viz_topic}/sync_request",
                    Empty,
                    self.viz_sync_request_callback,
                    queue_size=4,
                )
            )

        # Optional air-ground cooperative mapping (UGV registered cloud + RGB seg)
        self.ugv_coop = bool(getattr(args, "ugv_coop", False))
        self.ugv_source_weight = float(getattr(args, "ugv_source_weight", 0.75))
        self.ugv_camera_max_depth_m = float(
            getattr(args, "ugv_camera_max_depth_m", 18.0)
        )
        self.source_viz_topic = str(
            getattr(args, "source_viz_topic", "") or ""
        ).strip()
        self.ugv_coop_store = None
        self.t_base_ugv_camera = None
        self._ugv_poses = []
        self._ugv_pose_stamps = []
        self._ugv_camera_infos = OrderedDict()
        self._ugv_latest_camera_info = None
        self._ugv_semantic_pending = OrderedDict()
        self._ugv_fusion_queue = deque(maxlen=FUSION_BACKLOG)
        self._ugv_scans_ingested = 0
        self._ugv_semantic_frames_fused = 0
        self._ugv_last_sem_pose = None
        self._ugv_sem_min_dist_m = 0.40
        self._ugv_sem_min_yaw_rad = 0.15
        self._ugv_uav_mask_radius_m = 0.85
        if self.ugv_coop:
            xyz_str = str(getattr(args, "ugv_camera_xyz", "0.34,0.0,0.34"))
            rpy_str = str(getattr(args, "ugv_camera_rpy", "0.0,0.08,0.0"))
            ugv_cam_xyz = [float(v) for v in xyz_str.split(",")]
            ugv_cam_rpy = [float(v) for v in rpy_str.split(",")]
            t_base_cam_link = _transform(ugv_cam_xyz, rpy=ugv_cam_rpy)
            t_cam_link_optical = _transform(
                [0.0, 0.0, 0.0], quaternion_xyzw=(-0.5, 0.5, -0.5, 0.5)
            )
            self.t_base_ugv_camera = t_base_cam_link @ t_cam_link_optical
            self.ugv_coop_store = ugv_coop_layer.UgvCoopVoxelStore(
                voxel_m=engine.voxel_m,
                num_classes=engine.num_classes,
                class_ids=engine.class_ids,
                min_views=engine.min_views,
                single_view_min_confidence=engine.single_view_min_confidence,
                source_weight=self.ugv_source_weight,
            )
            if self.source_viz_topic:
                self.publishers["source_viz"] = rospy.Publisher(
                    self.source_viz_topic, PointCloud2, queue_size=1, latch=True
                )
            self.uav_prior_topic = str(
                getattr(args, "uav_prior_topic", "/callis/live/uav_prior_tiles")
                or ""
            ).strip()
            self._last_uav_prior_connections = 0
            self.uav_prior_timer = None
            if self.uav_prior_topic:
                self.publishers["uav_prior"] = rospy.Publisher(
                    self.uav_prior_topic, PointCloud2, queue_size=64, latch=False
                )
                self.subscribers.append(
                    rospy.Subscriber(
                        f"{self.uav_prior_topic}/sync_request",
                        Empty,
                        self.uav_prior_sync_request_callback,
                        queue_size=4,
                    )
                )
                self.uav_prior_timer = rospy.Timer(
                    rospy.Duration(0.20), self.uav_prior_tile_timer_callback
                )
            self.subscribers.extend([
                rospy.Subscriber(
                    getattr(args, "ugv_pose_topic", "/callis/ugv/pose"),
                    PoseStamped,
                    self.ugv_pose_callback,
                    queue_size=100,
                    tcp_nodelay=True,
                ),
                rospy.Subscriber(
                    getattr(args, "ugv_cloud_topic", "/callis/ugv/registered_cloud"),
                    PointCloud2,
                    self.ugv_cloud_callback,
                    queue_size=10,
                    tcp_nodelay=True,
                ),
                rospy.Subscriber(
                    getattr(args, "ugv_camera_info_topic", "/ugv/rgb/camera_info"),
                    CameraInfo,
                    self.ugv_camera_info_callback,
                    queue_size=10,
                ),
                rospy.Subscriber(
                    getattr(args, "ugv_class_topic", "/ugv/semantic_segmentation/class_id"),
                    Image,
                    self.ugv_class_callback,
                    queue_size=10,
                    tcp_nodelay=True,
                ),
                rospy.Subscriber(
                    getattr(args, "ugv_confidence_topic", "/ugv/semantic_segmentation/confidence"),
                    Image,
                    self.ugv_confidence_callback,
                    queue_size=10,
                    tcp_nodelay=True,
                ),
            ])
            rospy.loginfo(
                "UGV cooperative mapping enabled (w_ugv=%.2f, cam_max_depth=%.1fm, source_viz=%s)",
                self.ugv_source_weight,
                self.ugv_camera_max_depth_m,
                self.source_viz_topic or "disabled",
            )
            self.viz_tile_timer = rospy.Timer(
                rospy.Duration(1.0 / self.viz_tile_rate_hz),
                self.tile_publish_timer_callback,
            )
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
            min_cooldown_s = max(12.0, min(90.0, 2.5 * self._last_reassemble_duration_s))
            if self._last_reassemble_wall_s > 0.0 and (now - self._last_reassemble_wall_s) < min_cooldown_s:
                return False
            stamps = self._optimized_kf_stamps.copy()
            positions = self._optimized_kf_positions.copy()
            quats = self._optimized_kf_quats.copy()
            chunks_snapshot = self.submap_store.snapshot_chunks()
            snap_chunk_count = self.submap_store.chunk_count
            snap_gen = self._submap_mutation_gen
            ugv_snap = (
                self.ugv_coop_store.snapshot()
                if self.ugv_coop_store is not None
                else None
            )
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
            if ugv_snap is not None and (
                len(ugv_snap["xyz"]) > 0 or len(ugv_snap.get("keyframes", ())) > 0
            ):
                aligned_ugv = ugv_coop_layer.align_ugv_snapshot_to_uav_keyframes(
                    ugv_snap,
                    stamps,
                    positions,
                    quats,
                    voxel_m=self.engine.voxel_m,
                    num_classes=self.engine.num_classes,
                )
                merged_coop = ugv_coop_layer.merge_with_uav_arrays(
                    merged,
                    aligned_ugv,
                    self.engine._palette,
                    self.engine.class_ids,
                    self.engine.min_views,
                    self.engine.single_view_min_confidence,
                    ugv_min_points=2,
                    suppress_near_uav_z_voxels=2,
                    suppress_near_uav_xy_voxels=1,
                )
                merged.update(merged_coop)
                merged["voxel_count"] = int(len(merged["xyz"]))
            prebuilt_index = build_voxel_index(merged["voxel_keys"])
            prebuilt_spatial = build_spatial_buckets(
                merged["xyz"], tile_m=self.engine._spatial_tile_m
            )
        except RuntimeError:
            with self.lock:
                self._reassemble_in_progress = False
            return False
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        with self.lock:
            self._reassemble_in_progress = False
            if self._reassemble_stop.is_set() or self.engine.odom_diverged or self._lio_degraded:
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
                prebuilt_spatial_buckets=prebuilt_spatial,
                source_mask=merged.get("source_mask"),
            )
            self._last_reassemble_positions = positions
            self._last_reassemble_chunk_count = snap_chunk_count
            self._last_reassemble_gen = snap_gen
            self._last_reassemble_wall_s = time.monotonic()
            self._last_reassemble_duration_s = elapsed_ms * 1e-3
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
        ugv_snap = (
            self.ugv_coop_store.snapshot()
            if self.ugv_coop_store is not None
            else None
        )
        if ugv_snap is not None and (
            len(ugv_snap["xyz"]) > 0 or len(ugv_snap.get("keyframes", ())) > 0
        ):
            aligned_ugv = ugv_coop_layer.align_ugv_snapshot_to_uav_keyframes(
                ugv_snap,
                self._optimized_kf_stamps,
                self._optimized_kf_positions,
                self._optimized_kf_quats,
                voxel_m=self.engine.voxel_m,
                num_classes=self.engine.num_classes,
            )
            merged_coop = ugv_coop_layer.merge_with_uav_arrays(
                merged,
                aligned_ugv,
                self.engine._palette,
                self.engine.class_ids,
                self.engine.min_views,
                self.engine.single_view_min_confidence,
                ugv_min_points=2,
                suppress_near_uav_z_voxels=2,
                suppress_near_uav_xy_voxels=1,
            )
            merged.update(merged_coop)
            merged["voxel_count"] = int(len(merged["xyz"]))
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
            source_mask=merged.get("source_mask"),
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
        trajectory_grew = False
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
                if not steady:
                    # Keep gating for a short hysteresis window so scans that
                    # arrive just after a violent turn are rejected too.
                    self._motion_gate_hold_until_ns = max(
                        self._motion_gate_hold_until_ns,
                        int(stamp) + 350_000_000,
                    )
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
                trajectory_grew = True
            self.latest_pose = (stamp, xyz, quat)
            self.first_odom = True
            self._maybe_write_ready()
            pose_item = self.latest_pose
            trajectory_snapshot = list(self.trajectory) if trajectory_grew else None
        # Publish outside self.lock so odometry ingestion never blocks on RViz.
        now_mono = time.monotonic()
        if (now_mono - self._last_pose_pub_mono_s) >= self._pose_min_interval_s:
            self.publishers["pose"].publish(self._pose_stamped(pose_item))
            self._last_pose_pub_mono_s = now_mono
        if (trajectory_snapshot is not None
                and (now_mono - self._last_traj_pub_mono_s) >= 0.20):
            self.publishers["trajectory"].publish(
                self._trajectory_message(trajectory_snapshot,
                                         self.rospy.Time.now()))
            self._last_traj_pub_mono_s = now_mono

    def _trajectory_message(self, trajectory, stamp):
        """Build a ``nav_msgs/Path`` snapshot for pose/trajectory publishers."""
        path = self._Path()
        path.header.stamp = stamp
        path.header.frame_id = self.output_frame_id
        path.poses = [self._pose_stamped(item) for item in trajectory]
        return path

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
            if self._motion_write_gated or self._motion_gate_hold_until_ns > stamp_ns:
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
                t_map_cam = self._latest_t_map_cam
                if t_map_cam is not None:
                    r_map_lidar_scan = t_map_cam[:3, :3] @ t_lio[:3, :3]
                else:
                    r_map_lidar_scan = t_lio[:3, :3]
                scan_quat = _quaternion_from_matrix(r_map_lidar_scan)
                scan_steady, scan_reason = check_motion_write_gate(
                    None,
                    None,
                    stamp_ns,
                    scan_quat,
                    max_angular_vel_rad_s=0.0,
                    max_tilt_deg=self.max_write_tilt_deg,
                    check_tilt=True,
                    r_base_sensor=self._motion_r_base_lidar,
                )
                if not scan_steady:
                    self.motion_gated_scan_count += 1
                    self.first_cloud = True
                    self._maybe_write_ready()
                    self.rospy.loginfo_throttle(
                        5,
                        "Gating /cloud_registered write from scan tilt (%s; total=%d)",
                        scan_reason,
                        self.motion_gated_scan_count,
                    )
                    return
                if len(xyz):
                    xyz = self.engine.filter_scan_range(xyz, t_lio[:3, 3])
                if t_map_cam is not None and len(xyz):
                    xyz_map = xyz @ t_map_cam[:3, :3].T + t_map_cam[:3, 3]
                else:
                    xyz_map = xyz
                if (
                    len(xyz_map)
                    and self._dynamic_agent_xyz is not None
                    and self._dynamic_mask_radius_m > 0.0
                    and (time.monotonic() - self._dynamic_agent_mono_s) <= self._dynamic_mask_max_age_s
                ):
                    keep_non_agent = filter_dynamic_agent_points(
                        xyz_map, self._dynamic_agent_xyz, self._dynamic_mask_radius_m
                    )
                    dropped = int(len(xyz_map) - np.count_nonzero(keep_non_agent))
                    if dropped > 0:
                        self.masked_dynamic_points += dropped
                        xyz_map = xyz_map[keep_non_agent]
                        xyz = xyz[keep_non_agent]
                sane, sanity_reason = check_scan_ground_sanity(xyz_map)
                if not sane:
                    self.motion_gated_scan_count += 1
                    self.first_cloud = True
                    self._maybe_write_ready()
                    self.rospy.loginfo_throttle(
                        5,
                        "Gating /cloud_registered write from ground sanity (%s; total=%d)",
                        sanity_reason,
                        self.motion_gated_scan_count,
                    )
                    return
                self.engine.add_scan(xyz_map)
                if len(xyz):
                    self.submap_store.add_scan(stamp_ns, xyz, t_lio)
                    self._submap_mutation_gen += 1
            else:
                t_odom = self.engine.interpolate_odom(stamp_ns)
                origin = None if t_odom is None else t_odom[:3, 3]
                if (
                    len(xyz)
                    and self._dynamic_agent_xyz is not None
                    and self._dynamic_mask_radius_m > 0.0
                    and (time.monotonic() - self._dynamic_agent_mono_s) <= self._dynamic_mask_max_age_s
                ):
                    keep_non_agent = filter_dynamic_agent_points(
                        xyz, self._dynamic_agent_xyz, self._dynamic_mask_radius_m
                    )
                    dropped = int(len(xyz) - np.count_nonzero(keep_non_agent))
                    if dropped > 0:
                        self.masked_dynamic_points += dropped
                        xyz = xyz[keep_non_agent]
                self.engine.add_scan(xyz, sensor_origin_xyz=origin)
            self.first_cloud = True
            self._maybe_write_ready()

    def dynamic_agent_pose_callback(self, message):
        pos = message.pose.position
        x, y, z = float(pos.x), float(pos.y), float(pos.z)
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            with self.lock:
                self._dynamic_agent_xyz = (x, y, z)
                self._dynamic_agent_mono_s = time.monotonic()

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

    # -- UGV cooperative mapping callbacks ----------------------------------
    def _t_engine_map(self):
        if self.gnss_fusion:
            return np.eye(4, dtype=np.float64)
        return np.linalg.inv(self.t_base_lidar)

    def _interpolate_ugv_pose(self, stamp_ns):
        if not self._ugv_poses:
            return None
        max_gap_ns = self.engine.max_gap_ns
        idx = bisect.bisect_left(self._ugv_pose_stamps, int(stamp_ns))
        if idx < len(self._ugv_pose_stamps) and self._ugv_pose_stamps[idx] == int(stamp_ns):
            _, pos, quat = self._ugv_poses[idx]
            return _transform(pos, quaternion_xyzw=quat)
        if idx == 0:
            s0, pos0, quat0 = self._ugv_poses[0]
            if abs(s0 - int(stamp_ns)) <= max_gap_ns:
                return _transform(pos0, quaternion_xyzw=quat0)
            return None
        if idx >= len(self._ugv_poses):
            s1, pos1, quat1 = self._ugv_poses[-1]
            if abs(int(stamp_ns) - s1) <= max_gap_ns:
                return _transform(pos1, quaternion_xyzw=quat1)
            return None
        s0, pos0, quat0 = self._ugv_poses[idx - 1]
        s1, pos1, quat1 = self._ugv_poses[idx]
        if (s1 - s0) > max_gap_ns or s1 == s0:
            if abs(int(stamp_ns) - s0) <= max_gap_ns:
                return _transform(pos0, quaternion_xyzw=quat0)
            if abs(s1 - int(stamp_ns)) <= max_gap_ns:
                return _transform(pos1, quaternion_xyzw=quat1)
            return None
        alpha = float(int(stamp_ns) - s0) / float(s1 - s0)
        pos = (1.0 - alpha) * pos0 + alpha * pos1
        quat = LiveSemanticMapEngine._slerp(quat0, quat1, alpha)
        return _transform(pos, quaternion_xyzw=quat)

    def ugv_pose_callback(self, message):
        stamp = int(message.header.stamp.to_nsec())
        pos = np.asarray(
            [
                message.pose.position.x,
                message.pose.position.y,
                message.pose.position.z,
            ],
            dtype=np.float64,
        )
        quat = np.asarray(
            [
                message.pose.orientation.x,
                message.pose.orientation.y,
                message.pose.orientation.z,
                message.pose.orientation.w,
            ],
            dtype=np.float64,
        )
        if not np.isfinite(pos).all() or not np.isfinite(quat).all():
            return
        norm = float(np.linalg.norm(quat))
        if norm < 1e-9:
            return
        quat = quat / norm
        with self.lock:
            if self._ugv_pose_stamps and stamp <= self._ugv_pose_stamps[-1]:
                return
            self._ugv_poses.append((stamp, pos, quat))
            self._ugv_pose_stamps.append(stamp)
            if len(self._ugv_poses) > 400:
                self._ugv_poses.pop(0)
                self._ugv_pose_stamps.pop(0)

    def _nearest_uav_anchor_pose(self, xy_center):
        """Return ``(stamp_ns, pos_3, quat_xyzw_4)`` of the UAV keyframe nearest ``xy_center``."""
        if (
            self._optimized_kf_stamps is not None
            and self._optimized_kf_positions is not None
            and self._optimized_kf_quats is not None
            and len(self._optimized_kf_stamps) > 0
        ):
            xy = np.asarray(xy_center, dtype=np.float64).reshape(2)
            diff = self._optimized_kf_positions[:, :2] - xy[None, :]
            idx = int(np.argmin(np.einsum("ij,ij->i", diff, diff)))
            return (
                int(self._optimized_kf_stamps[idx]),
                self._optimized_kf_positions[idx].copy(),
                self._optimized_kf_quats[idx].copy(),
            )
        if self.latest_pose is not None:
            stamp, pos, quat = self.latest_pose
            return (int(stamp), pos.copy(), quat.copy())
        return None

    def uav_prior_sync_request_callback(self, _msg):
        with self.lock:
            gen = self.engine.request_uav_prior_resync()
        self.rospy.loginfo(
            "Received UGV prior sync_request; streaming UAV-only prior tiles (gen=%d)",
            gen,
        )

    def uav_prior_tile_timer_callback(self, _event):
        """Stream pure UAV-only 8 m tiles to ugv_map_localizer (zero UGV self-pollution)."""
        prior_pub = self.publishers.get("uav_prior")
        if prior_pub is None:
            return
        conns = prior_pub.get_num_connections()
        if conns > self._last_uav_prior_connections:
            with self.lock:
                self.engine.request_uav_prior_resync()
        self._last_uav_prior_connections = conns
        if conns == 0:
            return

        with self.lock:
            if self._ugv_poses:
                ugv_pos = self._ugv_poses[-1][1]
                priority_xy = (float(ugv_pos[0]), float(ugv_pos[1]))
            elif self.latest_pose is not None:
                priority_xy = (
                    float(self.latest_pose[1][0]),
                    float(self.latest_pose[1][1]),
                )
            else:
                priority_xy = None
            gen, dirty_keys, deleted_keys = self.engine.pop_dirty_uav_prior_tile_batch(
                max_tiles=24, priority_xy=priority_xy
            )
            if not dirty_keys and not deleted_keys:
                return
            snapshots = [
                (key, self.engine.snapshot_uav_prior_tile_arrays(key))
                for key in dirty_keys
            ]
            output_frame_id = self.output_frame_id

        stamp = self.rospy.Time.now()
        empty_xyz = np.empty((0, 3), dtype=np.float32)
        empty_rgb = np.empty((0,), dtype=np.float32)
        for key in deleted_keys:
            frame = holo_tile_streamer.format_tile_frame_id(
                output_frame_id, gen, key[0], key[1]
            )
            prior_pub.publish(_make_pointcloud2(empty_xyz, empty_rgb, stamp, frame_id=frame))
        for key, tile_xyz in snapshots:
            frame = holo_tile_streamer.format_tile_frame_id(
                output_frame_id, gen, key[0], key[1]
            )
            if len(tile_xyz) == 0:
                prior_pub.publish(
                    _make_pointcloud2(empty_xyz, empty_rgb, stamp, frame_id=frame)
                )
                continue
            zeros_rgb = np.zeros(len(tile_xyz), dtype=np.float32)
            prior_pub.publish(
                _make_pointcloud2(tile_xyz, zeros_rgb, stamp, frame_id=frame)
            )

    def ugv_cloud_callback(self, message):
        if not self.ugv_coop or self.ugv_coop_store is None:
            return
        try:
            xyz = pointcloud2_to_xyz(message)
        except (ValueError, TypeError) as error:
            self.rospy.logwarn_throttle(
                5, "Cannot decode UGV registered cloud: %s", error
            )
            return
        if len(xyz) == 0:
            return
        with self.lock:
            if self.engine.odom_guard_enabled and self.engine.odom_diverged:
                return
            t_eng_map = self._t_engine_map()
            if not self.gnss_fusion:
                xyz = (xyz @ t_eng_map[:3, :3].T) + t_eng_map[:3, 3]
            if self.latest_pose is not None and self._ugv_uav_mask_radius_m > 0.0:
                uav_xyz = self.latest_pose[1]
                diff = xyz - uav_xyz
                keep = np.einsum("ij,ij->i", diff, diff) > (
                    self._ugv_uav_mask_radius_m * self._ugv_uav_mask_radius_m
                )
                xyz = xyz[keep]
            if len(xyz) == 0:
                return
            anchor_pose = self._nearest_uav_anchor_pose(xyz[:, :2].mean(axis=0))
            self.ugv_coop_store.add_scan(xyz, anchor_pose=anchor_pose)
            self.engine.add_ugv_blindspot_scan(
                xyz, suppress_z_voxels=3, suppress_xy_voxels=1
            )
            self._ugv_scans_ingested += 1

    def ugv_camera_info_callback(self, message):
        stamp = int(message.header.stamp.to_nsec())
        with self.lock:
            self._ugv_camera_infos[stamp] = message
            self._ugv_latest_camera_info = message
            while len(self._ugv_camera_infos) > CAMERA_INFO_QUEUE:
                self._ugv_camera_infos.popitem(last=False)

    def _ugv_semantic_callback(self, message, key):
        stamp = int(message.header.stamp.to_nsec())
        with self.lock:
            entry = self._ugv_semantic_pending.setdefault(stamp, {})
            entry[key] = message
            if "class_ids" in entry and "confidence" in entry:
                pair = self._ugv_semantic_pending.pop(stamp)
                try:
                    class_ids = image_to_mono8(pair["class_ids"])
                    confidence = image_to_mono8(pair["confidence"])
                except (ValueError, TypeError) as error:
                    self.rospy.logwarn_throttle(
                        5, "Cannot decode UGV semantic images at %d: %s", stamp, error
                    )
                    return
                if class_ids.shape != confidence.shape:
                    return
                self._ugv_fusion_queue.append((stamp, class_ids, confidence))
            while len(self._ugv_semantic_pending) > SEMANTIC_PAIR_QUEUE:
                self._ugv_semantic_pending.popitem(last=False)

    def ugv_class_callback(self, message):
        self._ugv_semantic_callback(message, "class_ids")

    def ugv_confidence_callback(self, message):
        self._ugv_semantic_callback(message, "confidence")

    def fusion_timer_callback(self, _event):
        if self.fusing:
            return
        self.fusing = True
        try:
            with self.lock:
                self._sync_raw_lio_divergence()
                if self._lio_degraded:
                    self.fusion_queue.clear()
                    self._ugv_fusion_queue.clear()
                    return
                if self.engine.odom_guard_enabled and self.engine.odom_diverged:
                    self.fusion_queue.clear()
                    self._ugv_fusion_queue.clear()
                    return

                # 1) UAV semantic fusion step
                if self.fusion_queue and self.latest_camera_info is not None:
                    stamp, class_ids, confidence = self.fusion_queue.popleft()
                    camera_info = self.camera_infos.get(stamp, self.latest_camera_info)
                    try:
                        k = np.asarray(camera_info.K, dtype=np.float64).reshape(3, 3)
                    except ValueError:
                        self.rospy.logwarn_throttle(5, "Invalid CameraInfo K")
                        k = None
                    if k is not None:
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

                # 2) UGV cooperative semantic fusion step
                if (
                    self.ugv_coop
                    and self.ugv_coop_store is not None
                    and self.t_base_ugv_camera is not None
                    and self._ugv_fusion_queue
                    and self._ugv_latest_camera_info is not None
                ):
                    u_stamp, u_cls, u_conf = self._ugv_fusion_queue.popleft()
                    u_info = self._ugv_camera_infos.get(
                        u_stamp, self._ugv_latest_camera_info
                    )
                    try:
                        u_k = np.asarray(u_info.K, dtype=np.float64).reshape(3, 3)
                    except ValueError:
                        u_k = None
                    t_map_ugv = self._interpolate_ugv_pose(u_stamp)
                    if u_k is not None and t_map_ugv is not None:
                        ux = float(t_map_ugv[0, 3])
                        uy = float(t_map_ugv[1, 3])
                        uyaw = float(math.atan2(t_map_ugv[1, 0], t_map_ugv[0, 0]))
                        skip_stationary = False
                        if (
                            self._ugv_last_sem_pose is not None
                            and self._ugv_semantic_frames_fused >= 2
                        ):
                            lx, ly, lyaw = self._ugv_last_sem_pose
                            dyaw = abs(math.atan2(math.sin(uyaw - lyaw), math.cos(uyaw - lyaw)))
                            if (
                                math.hypot(ux - lx, uy - ly) < self._ugv_sem_min_dist_m
                                and dyaw < self._ugv_sem_min_yaw_rad
                            ):
                                skip_stationary = True
                        if not skip_stationary:
                            t_eng_cam = (
                                self._t_engine_map()
                                @ t_map_ugv
                                @ self.t_base_ugv_camera
                            )
                            u_res = self.engine.fuse_camera_semantic_frame(
                                u_stamp,
                                u_cls,
                                u_conf,
                                u_k,
                                t_eng_cam,
                                source_weight=self.ugv_source_weight,
                                source_bit=ugv_coop_layer.SOURCE_UGV,
                                max_depth_m=self.ugv_camera_max_depth_m,
                                height_prior=True,
                                return_votes=True,
                            )
                            if u_res.get("voted_voxels", 0) > 0:
                                sem_anchor = self._nearest_uav_anchor_pose(
                                    t_eng_cam[:2, 3]
                                )
                                self.ugv_coop_store.add_semantic_votes(
                                    u_res["voted_keys"],
                                    u_res["voted_columns"],
                                    u_res["voted_scores"],
                                    xyz_fallback=u_res["voted_xyz"],
                                    apply_source_weight=False,
                                    anchor_pose=sem_anchor,
                                )
                                self._ugv_semantic_frames_fused += 1
                                self._ugv_last_sem_pose = (ux, uy, uyaw)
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

    def _trajectory_beads_message(self, trajectory, stamp, frame_id):
        """Build a 2-layer glowing holographic bead MarkerArray along trajectory."""
        array = self._MarkerArray()
        if not trajectory:
            clear = self._Marker()
            clear.header.stamp = stamp
            clear.header.frame_id = frame_id
            clear.action = self._Marker.DELETEALL
            array.markers.append(clear)
            return array

        traj_xyz = np.asarray(
            [item[1] for item in trajectory], dtype=np.float32
        ).reshape(-1, 3)
        beads = holo_viz_palette.sample_trajectory_beads(
            traj_xyz, spacing_m=self.viz_bead_spacing_m
        )
        points = [
            self._Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
            for p in beads
        ]
        layers = (
            (0, "holo_beads_core", 0.24, (0.92, 0.98, 1.00, 0.96)),
            (1, "holo_beads_halo", 0.56, (0.18, 0.86, 1.00, 0.30)),
        )
        for marker_id, ns, diameter, rgba in layers:
            marker = self._Marker()
            marker.header.stamp = stamp
            marker.header.frame_id = frame_id
            marker.ns = ns
            marker.id = marker_id
            marker.type = self._Marker.SPHERE_LIST
            marker.action = self._Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = diameter
            marker.scale.y = diameter
            marker.scale.z = diameter
            marker.color = self._ColorRGBA(
                r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3]
            )
            marker.points = points
            array.markers.append(marker)
        return array

    def viz_sync_request_callback(self, _msg):
        """Queue every active tile on a new generation when RViz connects/resets."""
        with self.lock:
            gen = self.engine.request_tile_resync()
        self.rospy.loginfo(
            "Received RViz viz sync_request; streaming full tiled map (gen=%d)",
            gen,
        )

    def tile_publish_timer_callback(self, _event):
        """Stream dirty 8 m x 8 m full-resolution voxel tiles to RViz."""
        viz_pub = self.publishers.get("viz")
        if viz_pub is None:
            return
        conns = viz_pub.get_num_connections()
        if conns > self._last_viz_connections:
            with self.lock:
                self.engine.request_tile_resync()
        self._last_viz_connections = conns
        if conns == 0:
            return

        with self.lock:
            priority_xy = (
                (float(self.latest_pose[1][0]), float(self.latest_pose[1][1]))
                if self.latest_pose is not None
                else None
            )
            gen, dirty_keys, deleted_keys = self.engine.pop_dirty_tile_batch(
                max_tiles=self.viz_tiles_per_tick,
                priority_xy=priority_xy,
            )
            if not dirty_keys and not deleted_keys:
                return
            snapshots = [
                (key, *self.engine.snapshot_tile_arrays(key))
                for key in dirty_keys
            ]
            output_frame_id = self.output_frame_id
            gnss_fusion = self.gnss_fusion
            t_base_lidar = self.t_base_lidar

        # Style and serialize tiles outside self.lock so LiDAR/fusion never stall.
        stamp = self.rospy.Time.now()
        t_map_source = None if gnss_fusion else t_base_lidar
        empty_xyz = np.empty((0, 3), dtype=np.float32)
        empty_rgb = np.empty((0,), dtype=np.float32)

        for key in deleted_keys:
            frame = holo_tile_streamer.format_tile_frame_id(
                output_frame_id, gen, key[0], key[1])
            viz_pub.publish(
                _make_pointcloud2(empty_xyz, empty_rgb, stamp, frame_id=frame))

        sent = 0
        for key, tile_xyz, tile_colors, tile_labels in snapshots:
            frame = holo_tile_streamer.format_tile_frame_id(
                output_frame_id, gen, key[0], key[1])
            if len(tile_xyz) == 0:
                viz_pub.publish(
                    _make_pointcloud2(empty_xyz, empty_rgb, stamp, frame_id=frame))
                continue
            styled = tile_colors
            if self.viz_style != "solid":
                styled = holo_viz_palette.style_viz_colors(
                    tile_xyz,
                    tile_colors,
                    labels=tile_labels,
                    style=self.viz_style,
                    t_map_source=t_map_source,
                    z_min=self.viz_z_min,
                    z_max=self.viz_z_max,
                )
            rgb = self.engine.pack_rgb_float32(styled)
            viz_pub.publish(
                _make_pointcloud2(tile_xyz, rgb, stamp, frame_id=frame))
            sent += 1
        self._viz_tiles_sent += sent

    def publish_timer_callback(self, _event):
        stamp = self.rospy.Time.now()
        optional_maps = self._optional_map_topics
        with self.lock:
            if optional_maps:
                xyz, colors, labels = (
                    self.engine.snapshot_publish_arrays_with_labels())
            else:
                xyz, colors = self.engine.snapshot_publish_arrays()
                labels = None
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
        # Serialize/publish outside self.lock.
        band_xyz = None
        band_labels = None
        viz_xyz = None
        if optional_maps:
            # Tiny opt-in exports are published every tick (latched) so late
            # subscribers still receive the latest snapshot.
            if self.ugv_band_topic:
                band_xyz, band_labels = extract_ugv_band_points(
                    xyz,
                    labels,
                    z_min=self.ugv_band_z_min,
                    z_max=self.ugv_band_z_max,
                    voxel_m=self.ugv_band_voxel_m,
                )
                self.publishers["ugv_band"].publish(
                    _make_labeled_pointcloud2(
                        band_xyz, band_labels, stamp,
                        frame_id=output_frame_id))
            if self.viz_topic and not self.viz_tiled:
                # Optional wall-time throttle keeps the map timer from flooding
                # RViz; check the gate before decimation to avoid wasted work.
                now_mono = time.monotonic()
                if len(xyz):
                    viz_due = (
                        self._last_viz_pub_mono_s == -math.inf
                        or (now_mono - self._last_viz_pub_mono_s)
                        >= self._viz_publish_interval_s
                    )
                else:
                    # Interval 0 preserves the legacy "publish every tick".
                    viz_due = self._viz_publish_interval_s <= 0.0
                if viz_due:
                    viz_xyz, viz_colors, viz_labels = (
                        decimate_viz_cloud_with_labels(
                            xyz, colors, labels, self.viz_max_points)
                    )
                    if self.viz_style != "solid":
                        t_map_source = (
                            None if gnss_fusion else self.t_base_lidar
                        )
                        viz_colors = holo_viz_palette.style_viz_colors(
                            viz_xyz,
                            viz_colors,
                            labels=viz_labels,
                            style=self.viz_style,
                            t_map_source=t_map_source,
                            z_min=self.viz_z_min,
                            z_max=self.viz_z_max,
                        )
                    viz_rgb = self.engine.pack_rgb_float32(viz_colors)
                    self.publishers["viz"].publish(
                        _make_pointcloud2(
                            viz_xyz, viz_rgb, stamp,
                            frame_id=output_frame_id))
                    self._last_viz_pub_mono_s = now_mono
                    self._last_viz_points = int(len(viz_xyz))
            # Only the heavy full-resolution map is connection-gated when an
            # opt-in export exists; a later subscriber is served next tick.
            if self.publishers["map"].get_num_connections() > 0:
                rgb = self.engine.pack_rgb_float32(colors)
                self.publishers["map"].publish(
                    _make_pointcloud2(xyz, rgb, stamp,
                                      frame_id=output_frame_id))
        else:
            # Legacy default: always publish the full-resolution map.
            rgb = self.engine.pack_rgb_float32(colors)
            self.publishers["map"].publish(
                _make_pointcloud2(xyz, rgb, stamp, frame_id=output_frame_id))
        self.publishers["trajectory"].publish(
            self._trajectory_message(trajectory, stamp))
        beads_pub = self.publishers.get("trajectory_beads")
        if beads_pub is not None and beads_pub.get_num_connections() > 0:
            beads_pub.publish(
                self._trajectory_beads_message(
                    trajectory, stamp, output_frame_id))
        if latest_pose is not None:
            self.publishers["pose"].publish(self._pose_stamped(latest_pose))
        stats.update({
            "stamp_ns": int(stamp.to_nsec()),
            "frame_id": output_frame_id,
            "gnss_fusion": gnss_fusion,
            "published_voxels": int(len(xyz)),
        })
        if band_xyz is not None:
            stats["ugv_band_topic"] = self.ugv_band_topic
            stats["ugv_band_points"] = int(len(band_xyz))
        if self.viz_topic and self.viz_tiled:
            stats["viz_topic"] = self.viz_topic
            stats["viz_style"] = self.viz_style
            stats["viz_tiled"] = True
            stats["viz_tiles_sent"] = int(self._viz_tiles_sent)
            stats["viz_tile_stats"] = self.engine.tile_stream_stats()
        elif self.viz_topic and (viz_xyz is not None or self._last_viz_points is not None):
            stats["viz_topic"] = self.viz_topic
            stats["viz_style"] = self.viz_style
            stats["viz_tiled"] = False
            stats["viz_points"] = (
                int(len(viz_xyz)) if viz_xyz is not None else int(self._last_viz_points)
            )
        if submap_chunks is not None:
            stats["submap_chunks"] = submap_chunks
            stats["reassemble_count"] = reassemble_count
        if self.ugv_coop:
            with self.lock:
                src_xyz, src_mask, src_labels = self.engine.snapshot_source_arrays()
                ugv_scans = int(self._ugv_scans_ingested)
                ugv_sem_frames = int(self._ugv_semantic_frames_fused)
                ugv_store_n = (
                    len(self.ugv_coop_store) if self.ugv_coop_store is not None else 0
                )
            src_stats = ugv_coop_layer.compute_source_stats(
                src_mask, src_xyz, src_labels, z_low_thresh_m=2.5
            )
            src_stats["ugv_scans_ingested"] = ugv_scans
            src_stats["ugv_semantic_frames_fused"] = ugv_sem_frames
            src_stats["ugv_persistent_voxels"] = ugv_store_n
            stats["ugv_coop"] = src_stats
            src_pub = self.publishers.get("source_viz")
            if src_pub is not None and src_pub.get_num_connections() > 0 and len(src_xyz):
                src_rgb_u8 = ugv_coop_layer.source_mask_to_rgb(src_mask)
                if len(src_xyz) > 350000:
                    stride = max(1, len(src_xyz) // 350000)
                    src_xyz_pub = src_xyz[::stride]
                    src_rgb_u8 = src_rgb_u8[::stride]
                else:
                    src_xyz_pub = src_xyz
                src_rgb_f32 = self.engine.pack_rgb_float32(src_rgb_u8)
                src_pub.publish(
                    _make_pointcloud2(
                        src_xyz_pub, src_rgb_f32, stamp, frame_id=output_frame_id
                    )
                )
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
    parser.add_argument("--mask-dynamic-pose-topic", default="",
                        help="optional PoseStamped topic of a friendly ground agent to mask from static map writes")
    parser.add_argument("--mask-dynamic-radius-m", type=float, default=1.15,
                        help="horizontal exclusion radius around dynamic friendly agent in metres")
    parser.add_argument("--mask-dynamic-max-age-s", type=float, default=2.5,
                        help="maximum pose age before dynamic agent masking expires")
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--single-view-min-confidence", type=float, default=0.75)
    parser.add_argument("--max-gap-ms", type=float, default=220.0)
    parser.add_argument("--fusion-rate-hz", type=float, default=2.5)
    parser.add_argument("--publish-rate-hz", type=float, default=1.5)
    parser.add_argument("--pose-rate-hz", type=float, default=20.0,
                        help="max publish rate for /callis/live/uav_pose from odometry (Hz)")
    parser.add_argument("--viz-publish-interval-s", type=float, default=0.0,
                        help="minimum wall-time seconds between opt-in --viz-topic "
                             "PointCloud2 publishes (0 disables extra throttling)")
    parser.add_argument("--ugv-band-topic", default="",
                        help="optional full-resolution UGV height-band semantic topic (empty disables)")
    parser.add_argument("--ugv-band-z-min", type=float, default=-1.2,
                        help="minimum map Z for the opt-in UGV band export in metres")
    parser.add_argument("--ugv-band-z-max", type=float, default=2.3,
                        help="maximum map Z for the opt-in UGV band export in metres")
    parser.add_argument("--ugv-band-voxel-m", type=float, default=0.10,
                        help="UGV band dedup cube edge in metres (<=0 disables dedup)")
    parser.add_argument("--viz-topic", default="",
                        help="optional decimated or tiled RViz PointCloud2 topic (empty disables)")
    parser.add_argument("--viz-max-points", type=int, default=0,
                        help="max points for non-tiled opt-in viz topic (0 disables decimation)")
    parser.add_argument("--viz-tiled", action="store_true", default=False,
                        help="stream full-resolution 8 m x 8 m dirty tiles to --viz-topic with zero decimation")
    parser.add_argument("--viz-tile-rate-hz", type=float, default=4.0,
                        help="dirty-tile streaming timer frequency in Hz when --viz-tiled is enabled")
    parser.add_argument("--viz-tiles-per-tick", type=int, default=16,
                        help="maximum number of 8 m x 8 m tiles published per tick when --viz-tiled is enabled")
    parser.add_argument("--viz-style", choices=holo_viz_palette.VIZ_STYLES,
                        default="solid",
                        help="RViz color aesthetic for --viz-topic (solid, holo_semantic, holo_elevation)")
    parser.add_argument("--viz-z-min", type=float, default=-0.5,
                        help="lower level-Z bound (m) for holographic color modulation")
    parser.add_argument("--viz-z-max", type=float, default=12.0,
                        help="upper level-Z bound (m) for holographic color modulation")
    parser.add_argument("--viz-bead-spacing-m", type=float, default=4.0,
                        help="arc-length spacing (m) for glowing holographic trajectory beads")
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
    parser.add_argument("--ugv-coop", action="store_true", default=False,
                        help="enable air-ground cooperative mapping from UGV registered LiDAR and RGB segmentation")
    parser.add_argument("--ugv-cloud-topic", default="/callis/ugv/registered_cloud",
                        help="gated UGV registered PointCloud2 topic in callis_map frame")
    parser.add_argument("--ugv-pose-topic", default="/callis/ugv/pose",
                        help="UGV PoseStamped topic in callis_map frame")
    parser.add_argument("--ugv-camera-info-topic", default="/ugv/rgb/camera_info",
                        help="UGV RGB CameraInfo topic")
    parser.add_argument("--ugv-class-topic", default="/ugv/semantic_segmentation/class_id",
                        help="UGV semantic segmentation mono8 class_id topic")
    parser.add_argument("--ugv-confidence-topic", default="/ugv/semantic_segmentation/confidence",
                        help="UGV semantic segmentation mono8 confidence topic")
    parser.add_argument("--ugv-source-weight", type=float, default=0.75,
                        help="prior semantic vote weight for UGV observations relative to UAV=1.0")
    parser.add_argument("--ugv-camera-max-depth-m", type=float, default=18.0,
                        help="maximum projection depth (m) for UGV RGB semantic fusion")
    parser.add_argument("--ugv-camera-xyz", default="0.34,0.0,0.34",
                        help="UGV camera link translation x,y,z (m) in base_link")
    parser.add_argument("--ugv-camera-rpy", default="0.0,0.08,0.0",
                        help="UGV camera link roll,pitch,yaw (rad) in base_link")
    parser.add_argument("--source-viz-topic", default="/callis/live/semantic_map_source_viz",
                        help="optional connection-gated UAV/UGV/Both source-colored PointCloud2 topic")
    parser.add_argument("--uav-prior-topic", default="/callis/live/uav_prior_tiles",
                        help="pure UAV-only 8 m tile stream for UGV ICP localization (zero self-pollution)")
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
    if args.pose_rate_hz < 0.0 or not math.isfinite(args.pose_rate_hz):
        parser.error("--pose-rate-hz must be a non-negative finite value")
    if (not math.isfinite(args.viz_publish_interval_s)
            or args.viz_publish_interval_s < 0.0):
        parser.error("--viz-publish-interval-s must be a non-negative finite value")
    if not math.isfinite(args.ugv_band_z_min) or not math.isfinite(args.ugv_band_z_max):
        parser.error("--ugv-band-z-min/--ugv-band-z-max must be finite")
    if args.ugv_band_z_min > args.ugv_band_z_max:
        parser.error("--ugv-band-z-min must not exceed --ugv-band-z-max")
    if not math.isfinite(args.ugv_band_voxel_m) or args.ugv_band_voxel_m < 0.0:
        parser.error("--ugv-band-voxel-m must be non-negative and finite")
    if args.viz_max_points < 0:
        parser.error("--viz-max-points must be non-negative")
    if not math.isfinite(args.viz_tile_rate_hz) or args.viz_tile_rate_hz <= 0.0:
        parser.error("--viz-tile-rate-hz must be a positive finite value")
    if args.viz_tiles_per_tick < 1:
        parser.error("--viz-tiles-per-tick must be >= 1")
    if not math.isfinite(args.viz_z_min) or not math.isfinite(args.viz_z_max):
        parser.error("--viz-z-min/--viz-z-max must be finite")
    if args.viz_z_max <= args.viz_z_min:
        parser.error("--viz-z-max must exceed --viz-z-min")
    if not math.isfinite(args.viz_bead_spacing_m) or args.viz_bead_spacing_m <= 0.0:
        parser.error("--viz-bead-spacing-m must be a positive finite value")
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
    if node.ugv_band_topic:
        rospy.loginfo(
            "Opt-in UGV band export %s: z=[%.2f, %.2f] m, voxel=%.2f m",
            node.ugv_band_topic, node.ugv_band_z_min, node.ugv_band_z_max,
            node.ugv_band_voxel_m)
    if node.viz_topic:
        rospy.loginfo(
            "Opt-in RViz export %s: max_points=%d (0 keeps full resolution)",
            node.viz_topic, node.viz_max_points)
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