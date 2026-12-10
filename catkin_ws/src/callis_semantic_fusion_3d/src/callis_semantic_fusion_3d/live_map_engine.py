"""Pure-NumPy incremental 3-D semantic map engine.

This module is the ROS-free core extracted verbatim from
``scripts/live_semantic_fusion.py`` (lines 235-1560).  It keeps the original
voxel storage, spatial tile index, odometry bracket interpolation, semantic
voting and export semantics; the ROS wiring remains in the live node script.
"""
from __future__ import annotations

import bisect
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

# The engine lives in the installed package, while its pure-Python helpers
# (semantic_fusion_utils, semantic_projection_filters, holo_tile_streamer,
# ugv_coop_layer) stay under the package's scripts directory.
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE_SRC = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _PACKAGE_ROOT / "scripts"
_CALLIS_CORE_SRC = _PACKAGE_ROOT.parent / "callis_core" / "src"
for _dependency_path in (_PACKAGE_SRC, _CALLIS_CORE_SRC, _SCRIPTS_DIR):
    if _dependency_path.is_dir():
        _dependency_entry = str(_dependency_path)
        if _dependency_entry not in sys.path:
            sys.path.insert(0, _dependency_entry)

from callis_core import geometry as core_geometry  # noqa: E402

import holo_tile_streamer  # noqa: E402
import semantic_fusion_utils as fusion_utils  # noqa: E402
import semantic_projection_filters as proj_filters  # noqa: E402
import ugv_coop_layer  # noqa: E402

from callis_semantic_fusion_3d.live_extrinsics import (  # noqa: E402
    _transform,
    default_class_config,
    default_sensor_frames,
    load_t_lidar_camera,
)

FRAME_ID = "camera_init"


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
        # ``callis_core.geometry.pack_voxel_keys`` takes one coordinate array
        # per axis; its 21-bit biased layout is identical to the former
        # inline shift/or expression.
        return core_geometry.pack_voxel_keys(
            keys[:, 0], keys[:, 1], keys[:, 2]
        ).tolist()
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

