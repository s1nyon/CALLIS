#!/usr/bin/env python3
"""Keyframe-anchored semantic submap chunks for drift-free 3-D mapping.

The FAST-LIO front end accumulates geometry in its raw ``camera_init`` frame,
whose drift is only corrected later by the GNSS-LIO pose-graph backend.  If
semantic observations were fused directly in that drifting frame, later pose
corrections would smear already-merged voxels into ghosts.

This module keeps every observation in *local* keyframe submaps:

* a :class:`SubmapChunk` stores voxels in the LiDAR frame of the keyframe that
  opened it (``T_lio_anchor``) and therefore never moves while the run is live;
* :class:`KeyframeSubmapStore` decides when a new anchor is needed, fuses
  camera frames into the chunks that can actually see them, and finally
  re-anchors every chunk with a corrected ``T_map_lidar`` from the backend.

The resulting module is pure NumPy (Python 3.8+): no SciPy, no ROS and no
third-party image library.  The only external helper is the repository's
``semantic_fusion_utils.finalize_vote_labels``, imported lazily so that the
data-structure code can also be reused without the fusion policy.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:  # allow ``import keyframe_submap_store``
    sys.path.insert(0, _SCRIPT_DIR)

try:  # pragma: no cover - the sibling module always exists in this package
    from semantic_fusion_utils import finalize_vote_labels as _finalize_vote_labels
except ImportError:  # pragma: no cover
    _finalize_vote_labels = None  # type: ignore[assignment]

import semantic_projection_filters as _proj_filters

try:  # pragma: no cover - optional compiled C++17 accelerator
    import cpp_low_alt_submap as _cpp_submap
except ImportError:  # pragma: no cover
    _cpp_submap = None  # type: ignore[assignment]

__all__ = [
    "interpolate_se3_trajectory",
    "transform_from_pq",
    "SubmapChunk",
    "KeyframeSubmapStore",
]

#: Structured dtype used for hash-free voxel-key sorting (3 x int64 = 24 B).
_VOXEL_KEY_DTYPE = np.dtype([("x", "<i8"), ("y", "<i8"), ("z", "<i8")])

#: Default tolerance when a pose is requested just outside the trajectory.
DEFAULT_MAX_EXTRAPOLATION_NS = 5_000_000_000

#: Weight falloff distance used by the live semantic engine (metres).
_WEIGHT_RANGE_M = 20.0


# ---------------------------------------------------------------------------
# Small SE(3) / quaternion helpers
# ---------------------------------------------------------------------------
def _normalise_quat(q_xyzw: np.ndarray) -> np.ndarray:
    """Return a unit quaternion; raise on a degenerate input."""
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("degenerate quaternion (zero or non-finite norm)")
    return q / norm


def transform_from_pq(p: np.ndarray, q_xyzw: np.ndarray) -> np.ndarray:
    """Build a float64 homogeneous transform from a position and xyzw quat."""
    p = np.asarray(p, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(p)):
        raise ValueError("position must be finite")
    x, y, z, w = _normalise_quat(q_xyzw)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )
    transform[:3, 3] = p
    return transform


def _invert_se3(transform: np.ndarray) -> np.ndarray:
    """Invert a rigid 4x4 transform without a general matrix inverse."""
    t = np.asarray(transform, dtype=np.float64)
    if t.shape != (4, 4) or not np.all(np.isfinite(t)):
        raise ValueError("transform must be a finite 4x4 matrix")
    rotation = t[:3, :3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ t[:3, 3]
    return inverse


def _slerp(q0_xyzw: np.ndarray, q1_xyzw: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-path spherical interpolation between two unit quaternions."""
    q0 = _normalise_quat(q0_xyzw)
    q1 = _normalise_quat(q1_xyzw)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:  # q and -q describe the same rotation: take the short arc.
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:  # nearly parallel: linear interpolation is stable.
        q = q0 + alpha * (q1 - q0)
        return _normalise_quat(q)
    theta0 = float(np.arccos(dot))
    sin_theta0 = float(np.sin(theta0))
    if abs(sin_theta0) < 1e-12:
        return q0
    theta = theta0 * float(alpha)
    return _normalise_quat(
        (np.sin(theta0 - theta) / sin_theta0) * q0
        + (np.sin(theta) / sin_theta0) * q1
    )


def interpolate_se3_trajectory(
    stamps_ns: np.ndarray,
    positions: np.ndarray,
    quats_xyzw: np.ndarray,
    target_stamp_ns: int,
    max_extrapolation_ns: int = DEFAULT_MAX_EXTRAPOLATION_NS,
) -> Optional[np.ndarray]:
    """Interpolate a corrected pose at ``target_stamp_ns``.

    Positions are linearly interpolated and orientations use shortest-path
    SLERP.  Requests slightly outside the trajectory are clamped to the nearest
    endpoint when within ``max_extrapolation_ns``; farther requests return
    ``None`` so that a caller can skip that chunk instead of inventing a pose.

    Parameters
    ----------
    stamps_ns : array-like, shape ``[M]``
        Sorted (non-decreasing) timestamps in nanoseconds.
    positions : array-like, shape ``[M, 3]``
        Positions in the target map frame.
    quats_xyzw : array-like, shape ``[M, 4]``
        Orientations as ``(x, y, z, w)`` quaternions.
    target_stamp_ns : int
        Timestamp to evaluate.
    max_extrapolation_ns : int, optional
        Maximum allowed distance outside the trajectory endpoints.

    Returns
    -------
    numpy.ndarray or None
        ``4x4`` float64 ``T_target``, or ``None`` when the target lies too far
        outside the trajectory (or the trajectory is empty).
    """
    stamps = np.asarray(stamps_ns).reshape(-1)
    pos = np.asarray(positions, dtype=np.float64)
    quats = np.asarray(quats_xyzw, dtype=np.float64)
    if stamps.size == 0:
        return None
    if stamps.dtype.kind not in "iu":
        raise ValueError("stamps_ns must be an integer array")
    if pos.ndim != 2 or pos.shape[1] != 3 or len(pos) != len(stamps):
        raise ValueError("positions must have shape [M, 3] matching stamps_ns")
    if quats.ndim != 2 or quats.shape[1] != 4 or len(quats) != len(stamps):
        raise ValueError("quats_xyzw must have shape [M, 4] matching stamps_ns")
    if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(quats)):
        raise ValueError("trajectory contains non-finite values")
    if len(stamps) > 1 and np.any(np.diff(stamps) < 0):
        raise ValueError("stamps_ns must be sorted in non-decreasing order")
    max_extrapolation_ns = int(max_extrapolation_ns)
    if max_extrapolation_ns < 0:
        raise ValueError("max_extrapolation_ns must be non-negative")

    target = int(target_stamp_ns)
    first_stamp = int(stamps[0])
    last_stamp = int(stamps[-1])
    if target <= first_stamp:
        if first_stamp - target <= max_extrapolation_ns:
            return transform_from_pq(pos[0], quats[0])
        return None
    if target >= last_stamp:
        if target - last_stamp <= max_extrapolation_ns:
            return transform_from_pq(pos[-1], quats[-1])
        return None

    upper = int(np.searchsorted(stamps, target, side="right"))
    upper = min(max(upper, 1), len(stamps) - 1)
    lower = upper - 1
    span = int(stamps[upper]) - int(stamps[lower])
    if span <= 0:  # duplicated timestamps: no meaningful interpolation
        return transform_from_pq(pos[lower], quats[lower])
    alpha = float(target - int(stamps[lower])) / float(span)
    position = pos[lower] + alpha * (pos[upper] - pos[lower])
    orientation = _slerp(quats[lower], quats[upper], alpha)
    return transform_from_pq(position, orientation)


# ---------------------------------------------------------------------------
# Vectorised voxel-key helpers
# ---------------------------------------------------------------------------
def _voxel_keys(xyz: np.ndarray, voxel_m: float) -> np.ndarray:
    """Return floor-divided ``int64 [N, 3]`` voxel indices."""
    scaled = np.floor(np.asarray(xyz, dtype=np.float64) / float(voxel_m))
    if not np.all(np.isfinite(scaled)):
        raise ValueError("cannot voxelise non-finite coordinates")
    limit = float(np.iinfo(np.int64).max) / 4.0
    if scaled.size and float(np.max(np.abs(scaled))) >= limit:
        raise ValueError("voxel coordinates exceed the int64 key range")
    return scaled.astype(np.int64)


def _keys_as_bytes(keys3: np.ndarray) -> List[bytes]:
    """Convert ``[N, 3]`` int64 keys to compact hashable byte strings."""
    raw = np.ascontiguousarray(keys3, dtype="<i8").tobytes()
    stride = 24
    return [raw[i * stride:(i + 1) * stride] for i in range(len(keys3))]


def _structured_keys(keys3: np.ndarray) -> np.ndarray:
    """View ``[N, 3]`` int64 keys as a sortable structured ``[N]`` array."""
    return np.ascontiguousarray(keys3, dtype="<i8").view(_VOXEL_KEY_DTYPE).reshape(-1)


def _grow(array: np.ndarray, capacity: int) -> np.ndarray:
    """Allocate a zero-filled, larger copy of ``array`` along axis 0."""
    grown = np.zeros((int(capacity),) + array.shape[1:], dtype=array.dtype)
    grown[: array.shape[0]] = array
    return grown


def _rotation_angle_deg(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    """Geodesic angle in degrees between two rotation matrices."""
    cosine = (float(np.trace(rotation_a.T @ rotation_b)) - 1.0) * 0.5
    return float(np.degrees(np.arccos(min(1.0, max(-1.0, cosine)))))


# ---------------------------------------------------------------------------
# Local keyframe submap
# ---------------------------------------------------------------------------
class SubmapChunk:
    """Voxels stored in the LiDAR frame of their anchor keyframe.

    While the chunk is active, rows are addressed through ``_index`` and the
    backing arrays grow geometrically.  :meth:`seal` copies them to their exact
    length and releases the index; the per-row semantic arrays stay writable so
    that :meth:`KeyframeSubmapStore.fuse_semantic_frame` can keep adding
    evidence to old chunks by row index.
    """

    def __init__(
        self,
        chunk_id: int,
        stamp_ns: int,
        t_lio_anchor: np.ndarray,
        n_classes: int,
        capacity: int = 1024,
    ) -> None:
        if int(n_classes) < 1:
            raise ValueError("n_classes must be positive")
        self.chunk_id = int(chunk_id)
        self.stamp_ns = int(stamp_ns)
        self.t_lio_anchor = np.array(t_lio_anchor, dtype=np.float64, copy=True)
        if self.t_lio_anchor.shape != (4, 4):
            raise ValueError("t_lio_anchor must be 4x4")
        if not np.all(np.isfinite(self.t_lio_anchor)):
            raise ValueError("t_lio_anchor must be finite")
        self.t_lio_anchor_inv = _invert_se3(self.t_lio_anchor)

        self.n_classes = int(n_classes)
        self._n = 0
        self._capacity = max(int(capacity), 1)
        self._index: Optional[Dict[bytes, int]] = {}
        self._sealed = False

        capacity_rows = self._capacity
        self.xyz = np.zeros((capacity_rows, 3), dtype=np.float64)
        self.counts = np.zeros(capacity_rows, dtype=np.uint32)
        self.scores = np.zeros((capacity_rows, self.n_classes), dtype=np.float32)
        self.votes = np.zeros((capacity_rows, self.n_classes), dtype=np.uint16)
        self.observations = np.zeros(capacity_rows, dtype=np.uint32)

    # -- basic state ------------------------------------------------------
    @property
    def n_voxels(self) -> int:
        """Number of voxel cells currently stored in this chunk."""
        return int(self._n)

    @property
    def is_sealed(self) -> bool:
        """True once the index has been dropped and arrays were shrunk."""
        return bool(self._sealed)

    def __len__(self) -> int:
        return int(self._n)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            "SubmapChunk(id=%d, stamp_ns=%d, n_voxels=%d, n_classes=%d, sealed=%s)"
            % (self.chunk_id, self.stamp_ns, self._n, self.n_classes, self._sealed)
        )

    # -- growth -----------------------------------------------------------
    def _ensure_capacity(self, needed: int) -> None:
        needed = int(needed)
        if needed <= self._capacity:
            return
        new_capacity = max(needed, 1024, self._capacity * 2)
        self.xyz = _grow(self.xyz, new_capacity)
        self.counts = _grow(self.counts, new_capacity)
        self.scores = _grow(self.scores, new_capacity)
        self.votes = _grow(self.votes, new_capacity)
        self.observations = _grow(self.observations, new_capacity)
        self._capacity = new_capacity

    # -- point insertion --------------------------------------------------
    def add_local_points(self, xyz_local: np.ndarray, voxel_m: float) -> int:
        """Merge finite LiDAR points into this chunk's local voxel grid.

        Points falling into the same cell are collapsed with ``np.unique`` and
        a count-weighted mean, so the stored representative is the centroid of
        every observation of that cell.  Existing cells keep a running mean and
        accumulate their point counts.

        Parameters
        ----------
        xyz_local : array-like, shape ``[N, 3]``
            Points already expressed in this chunk's anchor-LiDAR frame.
        voxel_m : float
            Voxel edge length in metres.

        Returns
        -------
        int
            Number of newly created voxel cells.
        """
        if self._sealed:
            raise RuntimeError("cannot add points to a sealed SubmapChunk")
        voxel_m = float(voxel_m)
        if not np.isfinite(voxel_m) or voxel_m <= 0.0:
            raise ValueError("voxel_m must be a positive finite value")
        points = np.asarray(xyz_local, dtype=np.float64)
        if points.size == 0:
            return 0
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("xyz_local must have shape [N, 3]")
        points = points[np.all(np.isfinite(points), axis=1)]
        if points.shape[0] == 0:
            return 0

        keys3 = _voxel_keys(points, voxel_m)
        structured = _structured_keys(keys3)
        unique_keys, inverse, point_counts = np.unique(
            structured, return_inverse=True, return_counts=True
        )
        n_unique = int(len(unique_keys))
        if n_unique == 0:
            return 0

        # Count-weighted mean position of every cell in this batch.
        sums = np.empty((n_unique, 3), dtype=np.float64)
        for axis in range(3):
            sums[:, axis] = np.bincount(
                inverse, weights=points[:, axis], minlength=n_unique
            )
        means = sums / point_counts[:, np.newaxis].astype(np.float64)

        unique_keys3 = np.ascontiguousarray(unique_keys).view(np.int64).reshape(-1, 3)
        unique_bytes = _keys_as_bytes(unique_keys3)

        existing_rows = np.empty(n_unique, dtype=np.int64)
        index = self._index
        if index is None:  # defensive: __init__ always provides a dict
            index = {}
            self._index = index
        for position, key in enumerate(unique_bytes):
            existing_rows[position] = index.get(key, -1)

        is_existing = existing_rows >= 0
        if np.any(is_existing):
            rows = existing_rows[is_existing]
            added = point_counts[is_existing].astype(np.uint64)
            old = self.counts[rows].astype(np.uint64)
            total = old + added
            denominator = total.astype(np.float64)
            self.xyz[rows] = (
                self.xyz[rows] * old[:, np.newaxis].astype(np.float64)
                + sums[is_existing]
            ) / denominator[:, np.newaxis]
            self.counts[rows] = np.minimum(
                total, np.uint64(np.iinfo(np.uint32).max)
            ).astype(np.uint32)

        new_positions = np.flatnonzero(~is_existing)
        n_new = int(len(new_positions))
        if n_new:
            start = self._n
            stop = start + n_new
            self._ensure_capacity(stop)
            self.xyz[start:stop] = means[new_positions]
            self.counts[start:stop] = np.minimum(
                point_counts[new_positions].astype(np.uint64),
                np.uint64(np.iinfo(np.uint32).max),
            ).astype(np.uint32)
            # _grow zero-fills, but an in-place seal may reuse memory: be explicit.
            self.scores[start:stop] = 0.0
            self.votes[start:stop] = 0
            self.observations[start:stop] = 0
            for offset, position in enumerate(new_positions):
                index[unique_bytes[position]] = start + offset
            self._n = stop
        return n_new

    # -- memory -----------------------------------------------------------
    def seal(self) -> None:
        """Drop the active index and shrink arrays to their exact length.

        Safe to call more than once.  Semantic fusion may still update
        ``scores``, ``votes`` and ``observations`` by row index afterwards.
        """
        if self._sealed:
            return
        n = int(self._n)
        if n < self._capacity:
            self.xyz = np.array(self.xyz[:n], dtype=np.float64, copy=True)
            self.counts = np.array(self.counts[:n], dtype=np.uint32, copy=True)
            self.scores = np.array(self.scores[:n], dtype=np.float32, copy=True)
            self.votes = np.array(self.votes[:n], dtype=np.uint16, copy=True)
            self.observations = np.array(self.observations[:n], dtype=np.uint32, copy=True)
        self._capacity = n
        self._index = None
        self._sealed = True


# ---------------------------------------------------------------------------
# Store / fusion / reassembly
# ---------------------------------------------------------------------------
class KeyframeSubmapStore:
    """Chunked semantic map that only becomes global at reassembly time."""

    def __init__(
        self,
        voxel_m: float,
        class_ids: Sequence[int],
        t_lidar_camera: np.ndarray,
        palette_256x3: np.ndarray,
        camera_max_depth_m: float = 30.0,
        z_buffer_tolerance_m: float = 0.25,
        min_depth_m: float = 0.25,
        min_views: int = 2,
        min_confidence: float = 0.35,
        single_view_min_confidence: float = 0.75,
        keyframe_dist_m: float = 3.0,
        keyframe_rot_deg: float = 15.0,
        max_semantic_chunk_radius_m: float = 60.0,
        zbuf_dilate_px: int = 0,
        boundary_erode_px: int = 0,
        weight_ref_range_m: float = _WEIGHT_RANGE_M,
        denoise_isolated: bool = False,
        height_prior: bool = False,
        scan_min_range_m: float = 0.0,
        scan_max_range_m: float = 0.0,
        min_voxel_points: int = 1,
        filter_isolated_geometry: bool = False,
        isolated_min_neighbors: int = 3,
        isolated_coarse_scale: int = 2,
        filter_underground_below_m: float = 0.0,
        smooth_semantic_passes: int = 0,
    ) -> None:
        self.voxel_m = float(voxel_m)
        if not np.isfinite(self.voxel_m) or self.voxel_m <= 0.0:
            raise ValueError("voxel_m must be a positive finite value")

        ids = [int(cid) for cid in class_ids]
        if not ids:
            raise ValueError("class_ids must not be empty")
        if len(set(ids)) != len(ids):
            raise ValueError("class_ids contain duplicates")
        if any(cid <= 0 or cid > 255 for cid in ids):
            raise ValueError("class_ids must be in 1..255 (0 is reserved for Unknown)")
        self.class_ids: Tuple[int, ...] = tuple(ids)

        transform = np.asarray(t_lidar_camera, dtype=np.float64)
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            raise ValueError("t_lidar_camera must be a finite 4x4 matrix")
        self.t_lidar_camera = np.array(transform, dtype=np.float64, copy=True)

        palette = np.asarray(palette_256x3)
        if palette.ndim != 2 or palette.shape[1] != 3:
            raise ValueError("palette_256x3 must have shape [256, 3]")
        colors = np.zeros((256, 3), dtype=np.uint8)
        n_colors = min(256, int(palette.shape[0]))
        colors[:n_colors] = np.clip(palette[:n_colors], 0, 255).astype(np.uint8)
        self.palette_256x3 = colors

        self.camera_max_depth_m = float(camera_max_depth_m)
        self.z_buffer_tolerance_m = float(z_buffer_tolerance_m)
        self.min_depth_m = float(min_depth_m)
        if not np.isfinite(self.min_depth_m) or self.min_depth_m < 0.0:
            raise ValueError("min_depth_m must be non-negative")
        if not np.isfinite(self.camera_max_depth_m) or self.camera_max_depth_m <= self.min_depth_m:
            raise ValueError("camera_max_depth_m must exceed min_depth_m")
        if not np.isfinite(self.z_buffer_tolerance_m) or self.z_buffer_tolerance_m < 0.0:
            raise ValueError("z_buffer_tolerance_m must be non-negative")

        self.min_views = int(min_views)
        if self.min_views < 1:
            raise ValueError("min_views must be positive")
        self.min_confidence = float(min_confidence)
        self.single_view_min_confidence = float(single_view_min_confidence)
        for name, value in (
            ("min_confidence", self.min_confidence),
            ("single_view_min_confidence", self.single_view_min_confidence),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError("%s must be within [0, 1]" % name)

        self.keyframe_dist_m = float(keyframe_dist_m)
        self.keyframe_rot_deg = float(keyframe_rot_deg)
        if not np.isfinite(self.keyframe_dist_m) or self.keyframe_dist_m <= 0.0:
            raise ValueError("keyframe_dist_m must be positive")
        if not 0.0 < self.keyframe_rot_deg <= 180.0:
            raise ValueError("keyframe_rot_deg must be in (0, 180]")
        self.max_semantic_chunk_radius_m = float(max_semantic_chunk_radius_m)
        if (
            not np.isfinite(self.max_semantic_chunk_radius_m)
            or self.max_semantic_chunk_radius_m <= 0.0
        ):
            raise ValueError("max_semantic_chunk_radius_m must be positive")

        self.zbuf_dilate_px = int(zbuf_dilate_px)
        self.boundary_erode_px = int(boundary_erode_px)
        self.weight_ref_range_m = float(weight_ref_range_m)
        self.denoise_isolated = bool(denoise_isolated)
        self.height_prior = bool(height_prior)
        self.scan_min_range_m = float(scan_min_range_m)
        self.scan_max_range_m = float(scan_max_range_m)
        self.min_voxel_points = int(min_voxel_points)
        self.filter_isolated_geometry = bool(filter_isolated_geometry)
        self.isolated_min_neighbors = int(isolated_min_neighbors)
        self.isolated_coarse_scale = max(1, int(isolated_coarse_scale))
        self.filter_underground_below_m = max(0.0, float(filter_underground_below_m))
        self.smooth_semantic_passes = max(0, int(smooth_semantic_passes))
        if self.zbuf_dilate_px < 0:
            raise ValueError("zbuf_dilate_px must be non-negative")
        if self.boundary_erode_px < 0:
            raise ValueError("boundary_erode_px must be non-negative")
        if not np.isfinite(self.weight_ref_range_m) or self.weight_ref_range_m <= 0.0:
            raise ValueError("weight_ref_range_m must be a positive finite value")
        if not np.isfinite(self.scan_min_range_m) or self.scan_min_range_m < 0.0:
            raise ValueError("scan_min_range_m must be non-negative")
        if not np.isfinite(self.scan_max_range_m) or self.scan_max_range_m < 0.0:
            raise ValueError("scan_max_range_m must be non-negative")
        if self.scan_max_range_m > 0.0 and self.scan_max_range_m <= self.scan_min_range_m:
            raise ValueError("scan_max_range_m must exceed scan_min_range_m")
        if self.min_voxel_points < 1:
            raise ValueError("min_voxel_points must be positive")

        # Stable semantic id -> score column (-1 means "not trainable").
        self._class_lut = np.full(256, -1, dtype=np.int16)
        for column, cid in enumerate(self.class_ids):
            self._class_lut[cid] = column

        self.chunks: List[SubmapChunk] = []
        self._next_chunk_id = 0

    # -- introspection ----------------------------------------------------
    @property
    def chunk_count(self) -> int:
        """Number of chunks currently held by the store."""
        return int(len(self.chunks))

    @property
    def total_local_voxels(self) -> int:
        """Sum of all chunks' voxel counts (before global re-voxelisation)."""
        return int(sum(chunk.n_voxels for chunk in self.chunks))

    def __len__(self) -> int:
        return int(len(self.chunks))

    # -- live ingestion ---------------------------------------------------
    def _needs_new_chunk(self, t_lio_lidar: np.ndarray) -> bool:
        anchor = self.chunks[-1]
        delta = t_lio_lidar[:3, 3] - anchor.t_lio_anchor[:3, 3]
        if float(np.linalg.norm(delta)) >= self.keyframe_dist_m:
            return True
        angle = _rotation_angle_deg(anchor.t_lio_anchor[:3, :3], t_lio_lidar[:3, :3])
        return angle >= self.keyframe_rot_deg

    def _open_chunk(self, stamp_ns: int, t_lio_lidar: np.ndarray) -> SubmapChunk:
        chunk = SubmapChunk(
            chunk_id=self._next_chunk_id,
            stamp_ns=stamp_ns,
            t_lio_anchor=t_lio_lidar,
            n_classes=len(self.class_ids),
        )
        self._next_chunk_id += 1
        self.chunks.append(chunk)
        return chunk

    def add_scan(
        self,
        stamp_ns: int,
        xyz_camera_init: np.ndarray,
        t_lio_lidar: np.ndarray,
    ) -> int:
        """Insert one raw LiDAR scan, opening a keyframe chunk when needed.

        Parameters
        ----------
        stamp_ns : int
            Scan timestamp in nanoseconds.
        xyz_camera_init : array-like, shape ``[N, 3]``
            Points in the FAST-LIO ``camera_init`` frame.
        t_lio_lidar : array-like, shape ``[4, 4]``
            Raw FAST-LIO pose of the LiDAR at this scan.

        Returns
        -------
        int
            ``chunk_id`` of the chunk that received the scan.
        """
        transform = np.asarray(t_lio_lidar, dtype=np.float64)
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            raise ValueError("t_lio_lidar must be a finite 4x4 matrix")
        points = np.asarray(xyz_camera_init, dtype=np.float64)
        if points.size and (points.ndim != 2 or points.shape[1] != 3):
            raise ValueError("xyz_camera_init must have shape [N, 3]")

        if not self.chunks or self._needs_new_chunk(transform):
            if self.chunks:
                self.chunks[-1].seal()
            self._open_chunk(int(stamp_ns), transform)

        chunk = self.chunks[-1]
        if points.size:
            points = points[np.all(np.isfinite(points), axis=1)]
            if points.shape[0] and (
                self.scan_min_range_m > 0.0 or self.scan_max_range_m > 0.0
            ):
                diff = points - transform[:3, 3]
                dist_sq = np.einsum("ij,ij->i", diff, diff)
                keep = np.ones(points.shape[0], dtype=bool)
                if self.scan_min_range_m > 0.0:
                    keep &= dist_sq >= (self.scan_min_range_m * self.scan_min_range_m)
                if self.scan_max_range_m > 0.0:
                    keep &= dist_sq <= (self.scan_max_range_m * self.scan_max_range_m)
                points = points[keep]
            if points.shape[0]:
                local = points @ chunk.t_lio_anchor_inv[:3, :3].T
                local += chunk.t_lio_anchor_inv[:3, 3]
                chunk.add_local_points(local, self.voxel_m)
        return int(chunk.chunk_id)

    # -- semantic fusion --------------------------------------------------
    def fuse_semantic_frame(
        self,
        stamp_ns: int,
        t_lio_lidar: np.ndarray,
        class_ids_hw: np.ndarray,
        confidence_u8_hw: np.ndarray,
        K_3x3: np.ndarray,
    ) -> Dict[str, int]:
        """Fuse one camera frame into every nearby chunk, in place.

        All selected chunks are projected with the same pinhole model into one
        shared image plane and resolved by a single z-buffer, so a surface in
        one chunk correctly occludes voxels in another.  Only the nearest
        surface within ``z_buffer_tolerance_m`` is voted on, and only where the
        pixel carries a trainable class at ``confidence >= min_confidence``.

        Each accepted observation adds ``confidence * weight`` to its class
        score and one vote/observation to its voxel, where
        ``weight = 1 / (1 + (z / 20)^2)``.

        Returns
        -------
        dict
            ``accepted`` (accepted voxel observations), ``chunks_touched``,
            ``visible_voxels`` (projected into the frustum) and
            ``voted_voxels`` (unique voxels that received a vote).
        """
        class_ids_hw = np.asarray(class_ids_hw)
        confidence_u8_hw = np.asarray(confidence_u8_hw)
        if class_ids_hw.ndim != 2:
            raise ValueError("class_ids_hw must have shape [H, W]")
        if confidence_u8_hw.shape != class_ids_hw.shape:
            raise ValueError("confidence_u8_hw must match class_ids_hw")
        height, width = class_ids_hw.shape
        if height == 0 or width == 0:
            raise ValueError("empty semantic image")

        intrinsic = np.asarray(K_3x3, dtype=np.float64)
        if intrinsic.shape != (3, 3) or not np.all(np.isfinite(intrinsic)):
            raise ValueError("K_3x3 must be a finite 3x3 matrix")
        if abs(float(intrinsic[0, 0])) < 1e-12 or abs(float(intrinsic[1, 1])) < 1e-12:
            raise ValueError("K_3x3 has a zero focal length")

        t_lio_lidar = np.asarray(t_lio_lidar, dtype=np.float64)
        if t_lio_lidar.shape != (4, 4) or not np.all(np.isfinite(t_lio_lidar)):
            raise ValueError("t_lio_lidar must be a finite 4x4 matrix")
        t_cam_camera = t_lio_lidar @ self.t_lidar_camera
        camera_position = t_cam_camera[:3, 3]
        t_camera_inv = _invert_se3(t_cam_camera)

        empty = {
            "accepted": 0,
            "chunks_touched": 0,
            "visible_voxels": 0,
            "voted_voxels": 0,
        }
        if not self.chunks:
            return empty

        # Chunks whose anchor is close enough, always plus the newest one.
        selected: List[SubmapChunk] = []
        for chunk in self.chunks:
            if chunk.n_voxels == 0:
                continue
            if (
                float(np.linalg.norm(chunk.t_lio_anchor[:3, 3] - camera_position))
                <= self.max_semantic_chunk_radius_m
            ):
                selected.append(chunk)
        latest = self.chunks[-1]
        if latest not in selected and latest.n_voxels > 0:
            selected.append(latest)
        if not selected:
            return empty

        confidence = (
            confidence_u8_hw.astype(np.float32, copy=False) * np.float32(1.0 / 255.0)
        )
        np.clip(confidence, 0.0, 1.0, out=confidence)
        if self.boundary_erode_px > 0:
            eroded = _proj_filters.erode_semantic_boundaries(
                class_ids_hw, radius_px=self.boundary_erode_px
            )
            ids = eroded.astype(np.int64, copy=False)
        else:
            ids = class_ids_hw.astype(np.int64, copy=False)

        # ---- project every selected chunk into the shared camera frame ----
        z_parts: List[np.ndarray] = []
        u_parts: List[np.ndarray] = []
        v_parts: List[np.ndarray] = []
        chunk_parts: List[np.ndarray] = []
        row_parts: List[np.ndarray] = []
        conf_parts: List[np.ndarray] = []
        col_parts: List[np.ndarray] = []

        for chunk_index, chunk in enumerate(selected):
            n = chunk.n_voxels
            relative = t_camera_inv @ chunk.t_lio_anchor
            rotation = relative[:3, :3]
            translation = relative[:3, 3]
            points = chunk.xyz[:n] @ rotation.T + translation
            depth = points[:, 2]
            depth_ok = np.isfinite(depth) & (depth >= self.min_depth_m)
            depth_ok &= depth <= self.camera_max_depth_m
            rows = np.flatnonzero(depth_ok)
            if rows.size == 0:
                continue
            points = points[rows]
            depth = depth[rows]

            projected = points @ intrinsic.T
            denominator = projected[:, 2]
            safe = np.abs(denominator) > 1e-12
            if not np.all(safe):
                keep = safe
                rows = rows[keep]
                points = points[keep]
                depth = depth[keep]
                projected = projected[keep]
                denominator = denominator[keep]
            u = projected[:, 0] / denominator
            v = projected[:, 1] / denominator
            inside = (
                np.isfinite(u)
                & np.isfinite(v)
                & (u >= 0.0)
                & (u < float(width))
                & (v >= 0.0)
                & (v < float(height))
            )
            if not np.any(inside):
                continue
            rows = rows[inside]
            u = u[inside]
            v = v[inside]
            depth = depth[inside]

            pixels_u = np.floor(u).astype(np.int64)
            pixels_v = np.floor(v).astype(np.int64)
            pixel_ids = ids[pixels_v, pixels_u]
            columns = np.where(
                (pixel_ids >= 0) & (pixel_ids < 256),
                self._class_lut[np.clip(pixel_ids, 0, 255)],
                -1,
            ).astype(np.int64)

            z_parts.append(depth.astype(np.float64, copy=False))
            u_parts.append(pixels_u)
            v_parts.append(pixels_v)
            chunk_parts.append(np.full(len(depth), chunk_index, dtype=np.int32))
            row_parts.append(rows.astype(np.int64, copy=False))
            conf_parts.append(confidence[pixels_v, pixels_u])
            col_parts.append(columns)

        if not z_parts:
            return empty

        depths = np.concatenate(z_parts)
        pixels_u = np.concatenate(u_parts)
        pixels_v = np.concatenate(v_parts)
        chunk_indices = np.concatenate(chunk_parts)
        local_rows = np.concatenate(row_parts)
        pixel_confidence = np.concatenate(conf_parts)
        class_columns = np.concatenate(col_parts)
        visible_voxels = int(depths.size)

        # ---- unified z-buffer (with optional foreground dilation) ----------
        depth_test = _proj_filters.dilated_zbuffer_visibility(
            pixels_u,
            pixels_v,
            depths,
            height,
            width,
            tolerance_m=self.z_buffer_tolerance_m,
            dilate_radius_px=self.zbuf_dilate_px,
        )

        semantic_ok = (class_columns >= 0) & (
            pixel_confidence >= np.float32(self.min_confidence)
        )
        accepted_mask = depth_test & semantic_ok
        accepted = int(np.count_nonzero(accepted_mask))
        if accepted == 0:
            return {
                "accepted": 0,
                "chunks_touched": 0,
                "visible_voxels": visible_voxels,
                "voted_voxels": 0,
            }

        chosen_chunks = chunk_indices[accepted_mask]
        chosen_rows = local_rows[accepted_mask]
        chosen_columns = class_columns[accepted_mask].astype(np.int64, copy=False)
        chosen_depths = depths[accepted_mask]
        chosen_confidence = pixel_confidence[accepted_mask]

        pair_keys = chosen_chunks.astype(np.int64) * np.int64(1 << 32) + chosen_rows
        voted_voxels = int(np.unique(pair_keys).size)

        weight = _proj_filters.distance_vote_weight(
            chosen_depths, ref_range_m=self.weight_ref_range_m
        )
        increments = (chosen_confidence * weight).astype(np.float32, copy=False)

        chunks_touched = 0
        for chunk_index in np.unique(chosen_chunks):
            selected_mask = chosen_chunks == chunk_index
            chunk = selected[chunk_index]
            rows = chosen_rows[selected_mask]
            columns = chosen_columns[selected_mask]
            np.add.at(chunk.scores, (rows, columns), increments[selected_mask])
            np.add.at(chunk.votes, (rows, columns), np.uint16(1))
            np.add.at(chunk.observations, rows, np.uint32(1))
            chunks_touched += 1

        return {
            "accepted": accepted,
            "chunks_touched": int(chunks_touched),
            "visible_voxels": visible_voxels,
            "voted_voxels": voted_voxels,
        }

    # -- global reassembly ------------------------------------------------
    def snapshot_chunks(self) -> List[Dict[str, Any]]:
        """Copy all non-empty chunks so :meth:`reassemble` can run lock-free."""
        snapshots: List[Dict[str, Any]] = []
        for chunk in self.chunks:
            n = chunk.n_voxels
            if n == 0:
                continue
            snapshots.append(
                {
                    "stamp_ns": int(chunk.stamp_ns),
                    "xyz": chunk.xyz[:n].copy(),
                    "counts": chunk.counts[:n].copy(),
                    "scores": chunk.scores[:n].copy(),
                    "votes": chunk.votes[:n].copy(),
                    "observations": chunk.observations[:n].copy(),
                }
            )
        return snapshots

    def _empty_result(
        self,
        chunk_count: Optional[int] = None,
        filtered_sparse_voxels: int = 0,
        filtered_isolated_voxels: int = 0,
        filtered_underground_voxels: int = 0,
    ) -> Dict[str, Any]:
        n_classes = len(self.class_ids)
        return {
            "xyz": np.empty((0, 3), dtype=np.float64),
            "voxel_keys": np.empty((0, 3), dtype=np.int64),
            "counts": np.empty((0,), dtype=np.uint32),
            "scores": np.empty((0, n_classes), dtype=np.float32),
            "votes": np.empty((0, n_classes), dtype=np.uint16),
            "observations": np.empty((0,), dtype=np.uint32),
            "labels": np.empty((0,), dtype=np.uint8),
            "confidence": np.empty((0,), dtype=np.float32),
            "colors": np.empty((0, 3), dtype=np.uint8),
            "chunk_count": int(self.chunk_count if chunk_count is None else chunk_count),
            "voxel_count": 0,
            "denoised_voxels": 0,
            "smoothed_voxels": 0,
            "height_prior_suppressed": 0,
            "filtered_sparse_voxels": int(filtered_sparse_voxels),
            "filtered_isolated_voxels": int(filtered_isolated_voxels),
            "filtered_underground_voxels": int(filtered_underground_voxels),
        }

    def reassemble(
        self,
        stamps_ns: np.ndarray,
        positions: np.ndarray,
        quats_xyzw: np.ndarray,
        chunks_snapshot: Optional[Sequence[Dict[str, Any]]] = None,
        min_voxel_points: Optional[int] = None,
        backend: str = "auto",
    ) -> Dict[str, Any]:
        """Rebuild the global semantic map from corrected map-frame poses.

        Every non-empty chunk is re-anchored with
        ``T_map_anchor = interpolate_se3_trajectory(..., chunk.stamp_ns)``.
        Chunks whose anchor timestamp lies too far outside the corrected
        trajectory are skipped; if no chunk can be interpolated a
        :class:`RuntimeError` is raised.  Map-frame voxels are then collapsed
        on ``self.voxel_m`` with count-weighted centroids and summed evidence,
        and labels come from the shared ``finalize_vote_labels`` policy.

        When ``chunks_snapshot`` (from :meth:`snapshot_chunks`) is passed, the
        entire reassembly operates on the detached copy with no access to
        ``self.chunks``, enabling lock-free background execution.

        Parameters
        ----------
        backend:
            ``"auto"`` (default, uses native C++17 ``libcallis_low_alt_submap_core.so``
            when available and falls back to NumPy), ``"cpp"`` (require C++17),
            or ``"python"`` (force pure NumPy reference path).
        """
        if backend not in ("auto", "cpp", "python"):
            raise ValueError("backend must be 'auto', 'cpp', or 'python'")
        if _finalize_vote_labels is None:  # pragma: no cover
            raise ImportError(
                "semantic_fusion_utils.finalize_vote_labels is required for reassemble"
            )
        total_chunk_count = (
            int(self.chunk_count)
            if chunks_snapshot is None
            else int(len(chunks_snapshot))
        )
        if total_chunk_count == 0:
            return self._empty_result(chunk_count=0)

        use_cpp = (
            backend != "python"
            and _cpp_submap is not None
            and len(self.class_ids) <= 16
            and _cpp_submap.is_cpp_submap_available()
        )
        if backend == "cpp" and not use_cpp:
            raise RuntimeError("C++17 submap reassembly backend is not available")

        pose_parts: List[np.ndarray] = []
        raw_xyz_parts: List[np.ndarray] = []
        xyz_parts: List[np.ndarray] = []
        count_parts: List[np.ndarray] = []
        score_parts: List[np.ndarray] = []
        vote_parts: List[np.ndarray] = []
        observation_parts: List[np.ndarray] = []
        matched_chunks = 0

        if chunks_snapshot is None:
            for chunk in self.chunks:
                n = chunk.n_voxels
                if n == 0:
                    continue
                pose = interpolate_se3_trajectory(
                    stamps_ns, positions, quats_xyzw, chunk.stamp_ns
                )
                if pose is None:
                    continue
                matched_chunks += 1
                if use_cpp:
                    pose_parts.append(pose)
                    raw_xyz_parts.append(chunk.xyz[:n])
                else:
                    points = chunk.xyz[:n] @ pose[:3, :3].T + pose[:3, 3]
                    xyz_parts.append(points)
                count_parts.append(chunk.counts[:n])
                score_parts.append(chunk.scores[:n])
                vote_parts.append(chunk.votes[:n])
                observation_parts.append(chunk.observations[:n])
        else:
            for snap in chunks_snapshot:
                chunk_xyz = snap["xyz"]
                if len(chunk_xyz) == 0:
                    continue
                pose = interpolate_se3_trajectory(
                    stamps_ns, positions, quats_xyzw, int(snap["stamp_ns"])
                )
                if pose is None:
                    continue
                matched_chunks += 1
                if use_cpp:
                    pose_parts.append(pose)
                    raw_xyz_parts.append(chunk_xyz)
                else:
                    points = chunk_xyz @ pose[:3, :3].T + pose[:3, 3]
                    xyz_parts.append(points)
                count_parts.append(snap["counts"])
                score_parts.append(snap["scores"])
                vote_parts.append(snap["votes"])
                observation_parts.append(snap["observations"])

        if matched_chunks == 0:
            raise RuntimeError(
                "reassemble: no chunk timestamp could be interpolated from the "
                "corrected trajectory"
            )

        min_pts = (
            self.min_voxel_points
            if min_voxel_points is None
            else int(min_voxel_points)
        )
        if use_cpp:
            return _cpp_submap.reassemble_chunks_cpp(
                pose_parts,
                raw_xyz_parts,
                count_parts,
                score_parts,
                vote_parts,
                observation_parts,
                voxel_m=self.voxel_m,
                class_ids=self.class_ids,
                palette_256x3=self.palette_256x3,
                total_chunk_count=total_chunk_count,
                min_voxel_points=min_pts,
                filter_underground_below_m=self.filter_underground_below_m,
                filter_isolated_geometry=self.filter_isolated_geometry,
                isolated_min_neighbors=self.isolated_min_neighbors,
                isolated_max_point_count=1,
                isolated_coarse_scale=self.isolated_coarse_scale,
                height_prior=self.height_prior,
                min_views=self.min_views,
                single_view_min_confidence=self.single_view_min_confidence,
                denoise_isolated=self.denoise_isolated,
                smooth_semantic_passes=self.smooth_semantic_passes,
            )

        xyz_map = np.concatenate(xyz_parts, axis=0)
        counts = np.concatenate(count_parts, axis=0)
        scores = np.concatenate(score_parts, axis=0)
        votes = np.concatenate(vote_parts, axis=0)
        observations = np.concatenate(observation_parts, axis=0)

        # ---- merge chunk-local voxels that land in the same map cell -----
        keys3 = _voxel_keys(xyz_map, self.voxel_m)
        structured = _structured_keys(keys3)
        unique_keys, inverse = np.unique(structured, return_inverse=True)
        n_voxels = int(len(unique_keys))
        n_classes = len(self.class_ids)

        weights = counts.astype(np.float64)
        total_counts = np.bincount(inverse, weights=weights, minlength=n_voxels)
        merged_counts = np.rint(total_counts).astype(np.uint64)
        np.clip(merged_counts, 0, np.iinfo(np.uint32).max, out=merged_counts)

        merged_xyz = np.empty((n_voxels, 3), dtype=np.float64)
        safe_counts = np.maximum(total_counts, 1.0)
        for axis in range(3):
            weighted = np.bincount(
                inverse, weights=xyz_map[:, axis] * weights, minlength=n_voxels
            )
            merged_xyz[:, axis] = weighted / safe_counts

        merged_scores = np.empty((n_voxels, n_classes), dtype=np.float32)
        for column in range(n_classes):
            merged_scores[:, column] = np.bincount(
                inverse,
                weights=scores[:, column].astype(np.float64),
                minlength=n_voxels,
            ).astype(np.float32)

        merged_votes = np.empty((n_voxels, n_classes), dtype=np.uint16)
        for column in range(n_classes):
            summed = np.bincount(
                inverse,
                weights=votes[:, column].astype(np.float64),
                minlength=n_voxels,
            )
            merged_votes[:, column] = np.clip(
                np.rint(summed), 0, np.iinfo(np.uint16).max
            ).astype(np.uint16)

        merged_observations = np.bincount(
            inverse, weights=observations.astype(np.float64), minlength=n_voxels
        )
        merged_observations = np.rint(merged_observations)
        np.clip(merged_observations, 0, np.iinfo(np.uint32).max, out=merged_observations)
        merged_observations = merged_observations.astype(np.uint32)

        min_pts = (
            self.min_voxel_points
            if min_voxel_points is None
            else int(min_voxel_points)
        )
        filtered_sparse_voxels = 0
        if min_pts > 1 and n_voxels > 0:
            keep = merged_counts >= np.uint64(min_pts)
            filtered_sparse_voxels = int(n_voxels - int(np.count_nonzero(keep)))
            if filtered_sparse_voxels == n_voxels:
                return self._empty_result(
                    chunk_count=total_chunk_count,
                    filtered_sparse_voxels=filtered_sparse_voxels,
                )
            if filtered_sparse_voxels > 0:
                unique_keys = unique_keys[keep]
                merged_counts = merged_counts[keep]
                merged_xyz = merged_xyz[keep]
                merged_scores = merged_scores[keep]
                merged_votes = merged_votes[keep]
                merged_observations = merged_observations[keep]
                n_voxels = int(len(unique_keys))

        filtered_underground_voxels = 0
        if self.filter_underground_below_m > 0.0 and n_voxels > 0:
            ug_keep, filtered_underground_voxels = (
                _proj_filters.filter_underground_voxels(
                    merged_xyz,
                    max_below_ground_m=self.filter_underground_below_m,
                )
            )
            if filtered_underground_voxels == n_voxels:
                return self._empty_result(
                    chunk_count=total_chunk_count,
                    filtered_sparse_voxels=filtered_sparse_voxels,
                )
            if filtered_underground_voxels > 0:
                unique_keys = unique_keys[ug_keep]
                merged_counts = merged_counts[ug_keep]
                merged_xyz = merged_xyz[ug_keep]
                merged_scores = merged_scores[ug_keep]
                merged_votes = merged_votes[ug_keep]
                merged_observations = merged_observations[ug_keep]
                n_voxels = int(len(unique_keys))

        filtered_isolated_voxels = 0
        if self.filter_isolated_geometry and n_voxels > 0:
            vk_for_iso = (
                np.ascontiguousarray(unique_keys).view(np.int64).reshape(-1, 3)
            )
            iso_keep, filtered_isolated_voxels = (
                _proj_filters.filter_isolated_geometry_voxels(
                    vk_for_iso,
                    merged_counts,
                    min_neighbors=self.isolated_min_neighbors,
                    max_point_count_to_filter=1,
                    coarse_scale=self.isolated_coarse_scale,
                )
            )
            if filtered_isolated_voxels == n_voxels:
                return self._empty_result(
                    chunk_count=total_chunk_count,
                    filtered_sparse_voxels=filtered_sparse_voxels,
                    filtered_isolated_voxels=filtered_isolated_voxels,
                )
            if filtered_isolated_voxels > 0:
                unique_keys = unique_keys[iso_keep]
                merged_counts = merged_counts[iso_keep]
                merged_xyz = merged_xyz[iso_keep]
                merged_scores = merged_scores[iso_keep]
                merged_votes = merged_votes[iso_keep]
                merged_observations = merged_observations[iso_keep]
                n_voxels = int(len(unique_keys))

        height_suppressed = 0
        final_votes = merged_votes
        final_scores = merged_scores
        final_observations = merged_observations
        if self.height_prior and n_voxels > 0:
            (
                final_votes,
                final_scores,
                final_observations,
                height_suppressed,
            ) = _proj_filters.apply_height_prior_to_votes(
                merged_xyz,
                merged_votes,
                merged_scores,
                self.class_ids,
            )

        labels, confidence, _stats = _finalize_vote_labels(
            final_votes,
            final_scores,
            final_observations,
            self.class_ids,
            self.min_views,
            single_view_min_confidence=self.single_view_min_confidence,
        )
        labels = np.asarray(labels, dtype=np.uint8)
        confidence = np.asarray(confidence, dtype=np.float32)
        voxel_keys_out = (
            np.ascontiguousarray(unique_keys).view(np.int64).reshape(-1, 3).copy()
        )
        denoised_voxels = 0
        if self.denoise_isolated and n_voxels > 0:
            labels, denoised_voxels = _proj_filters.denoise_isolated_voxel_labels(
                voxel_keys_out, labels
            )
        smoothed_voxels = 0
        if self.smooth_semantic_passes > 0 and n_voxels > 0:
            labels, smoothed_voxels = _proj_filters.smooth_semantic_voxel_labels(
                voxel_keys_out,
                labels,
                observations=final_observations,
                confidence=confidence,
                passes=self.smooth_semantic_passes,
            )
        colors = self.palette_256x3[labels]

        return {
            "xyz": merged_xyz,
            "voxel_keys": voxel_keys_out,
            "counts": merged_counts.astype(np.uint32),
            "scores": merged_scores,
            "votes": merged_votes,
            "observations": merged_observations,
            "labels": labels,
            "confidence": confidence,
            "colors": np.ascontiguousarray(colors, dtype=np.uint8),
            "chunk_count": total_chunk_count,
            "voxel_count": n_voxels,
            "denoised_voxels": int(denoised_voxels),
            "smoothed_voxels": int(smoothed_voxels),
            "height_prior_suppressed": int(height_suppressed),
            "filtered_sparse_voxels": int(filtered_sparse_voxels),
            "filtered_isolated_voxels": int(filtered_isolated_voxels),
            "filtered_underground_voxels": int(filtered_underground_voxels),
        }