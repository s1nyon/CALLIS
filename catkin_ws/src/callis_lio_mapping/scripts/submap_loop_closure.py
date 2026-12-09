#!/usr/bin/env python3
"""Lightweight keyframe-submap loop closure for the low-altitude LIO profile.

This module is intentionally free of ROS and catkin dependencies.  It operates
on NumPy arrays only and uses :mod:`scipy.spatial.cKDTree` when available,
falling back to a chunked brute-force nearest-neighbour search otherwise.

Coordinate conventions
----------------------
* A keyframe stores a local LiDAR cloud ``points_local_lidar`` and a map-frame
  planar pose ``(p_map, yaw_map)``.  A point in that local cloud is mapped with
  ``p_world = R_z(yaw_map) @ p_local + p_map`` (roll/pitch are assumed small).
* A relative displacement reported by this module follows the convention used
  by ``gnss_fusion_core``::

      p_j - p_i = R_z(yaw_i) @ rel_dp_in_i_frame
      yaw_j     = yaw_i + rel_dyaw_rad

  Therefore ``rel_dp_in_i_frame`` is expressed in the heading-aligned frame of
  keyframe *i*, not in the map frame.
* The 4-DoF ICP correction is applied as::

      R_z(dyaw) @ src_xyz + [dx, dy, dz]  ~=  tgt_xyz

  where ``src_xyz``/``tgt_xyz`` are already expressed in the same frame.

The public API is deliberately small: ``LoopClosureConfig``,
``LoopClosureCandidate``, ``LoopClosureResult``, ``voxel_downsample``,
``register_4dof_icp`` and ``SubmapLoopDetector``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import math

import numpy as np

try:  # optional acceleration; the module remains fully functional without it
    from scipy.spatial import cKDTree as _cKDTree
except Exception:  # pragma: no cover - exercised only on SciPy-less systems
    _cKDTree = None

# ``cKDTree`` is kept as a module-level name so tests can force the NumPy
# fallback by temporarily setting it to ``None``.
cKDTree = _cKDTree


# ---------------------------------------------------------------------------
# Configuration and result containers
# ---------------------------------------------------------------------------


@dataclass
class LoopClosureConfig:
    """Tunables for low-altitude (about 7 m AGL) submap loop closure."""

    voxel_m: float = 0.25
    max_points_per_kf: int = 1200
    # Aggregate ``kf_i +- target_window_kfs`` neighbours into one dense target
    # submap so an opposite-heading revisit still sees enough of the scene.
    # ``0`` keeps the legacy single-scan target.
    target_window_kfs: int = 3
    # Number of closest spatial pre-gate candidates to verify per query.
    max_candidates: int = 5
    min_kf_gap: int = 15
    min_time_gap_s: float = 20.0
    search_radius_xy_m: float = 8.0
    max_z_diff_m: float = 4.0
    icp_max_corresp_m: float = 1.2
    icp_max_iters: int = 15
    min_inlier_ratio: float = 0.55
    max_inlier_rmse_m: float = 0.35
    max_corr_xy_m: float = 2.5
    max_corr_z_m: float = 1.2
    max_corr_yaw_deg: float = 15.0
    min_xy_eigen_ratio: float = 0.08


@dataclass
class LoopClosureCandidate:
    """A loop-closure constraint candidate (accepted or rejected)."""

    kf_i: int
    kf_j: int
    rel_dp_in_i_frame: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    rel_dyaw_rad: float = 0.0
    fitness: float = 0.0
    rmse_m: float = float("inf")
    accepted: bool = False
    reject_reason: str = ""

    def __post_init__(self) -> None:
        self.rel_dp_in_i_frame = np.asarray(
            self.rel_dp_in_i_frame, dtype=np.float64
        ).reshape(3).copy()
        self.rel_dyaw_rad = float(_wrap_angle(self.rel_dyaw_rad))
        self.fitness = float(self.fitness)
        self.rmse_m = float(self.rmse_m)


@dataclass
class LoopClosureResult(LoopClosureCandidate):
    """Final loop-closure edge returned by :class:`SubmapLoopDetector`."""


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------


def _wrap_angle(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""

    return float((float(angle) + math.pi) % (2.0 * math.pi) - math.pi)


def _rotate_z(points: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate an ``(N, 3)`` or ``(3,)`` array about +Z."""

    c = math.cos(yaw)
    s = math.sin(yaw)
    out = np.array(points, dtype=np.float64, copy=True)
    x = out[..., 0].copy()
    y = out[..., 1].copy()
    out[..., 0] = c * x - s * y
    out[..., 1] = s * x + c * y
    return out


def _as_points(points_xyz: Any, name: str = "points_xyz") -> np.ndarray:
    """Return a finite ``(N, 3)`` float64 array, dropping invalid rows."""

    arr = np.asarray(points_xyz, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != 3:
            raise ValueError(f"{name} must have shape (N, 3)")
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    return arr[np.all(np.isfinite(arr), axis=1)]


def _yaw_from_orientation(orientation: Any) -> float:
    """Extract planar yaw from a scalar, quaternion, rotation matrix or RPY.

    Quaternions are interpreted in ROS order ``(x, y, z, w)``.  A length-3
    sequence is interpreted as ``(roll, pitch, yaw)``.  A ``(3, 3)`` or
    ``(4, 4)`` matrix is interpreted as a rotation matrix.
    """

    if orientation is None:
        raise ValueError("orientation must not be None")
    arr = np.asarray(orientation, dtype=np.float64)
    if arr.ndim == 0:
        return _wrap_angle(float(arr))
    if arr.shape == (3, 3) or arr.shape == (4, 4):
        return _wrap_angle(math.atan2(float(arr[1, 0]), float(arr[0, 0])))
    flat = arr.reshape(-1)
    if flat.size == 4:
        x, y, z, w = flat
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        if norm < 1e-15:
            return 0.0
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
        return _wrap_angle(
            math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        )
    if flat.size == 3:
        return _wrap_angle(float(flat[2]))
    if flat.size == 1:
        return _wrap_angle(float(flat[0]))
    raise ValueError("unsupported orientation representation")


def _weighted_xy_kabsch(
    src_xy: np.ndarray, tgt_xy: np.ndarray, weights: np.ndarray
) -> Tuple[float, float, float]:
    """Closed-form weighted 2-D Kabsch/SVD.

    Returns ``(dx, dy, dyaw)`` such that ``R_z(dyaw) @ src_xy + [dx, dy]``
    best matches ``tgt_xy`` in the weighted least-squares sense.
    """

    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    total = float(w.sum())
    if total <= 0.0 or src_xy.shape[0] < 2:
        return 0.0, 0.0, 0.0
    w = w / total

    src_mean = np.sum(src_xy * w[:, None], axis=0)
    tgt_mean = np.sum(tgt_xy * w[:, None], axis=0)
    src_c = src_xy - src_mean
    tgt_c = tgt_xy - tgt_mean

    # H = sum_i w_i * s_i * t_i^T, then R = V U^T from H = U S V^T.
    h = src_c.T @ (tgt_c * w[:, None])
    try:
        u, _s, vt = np.linalg.svd(h)
    except np.linalg.LinAlgError:
        return 0.0, 0.0, 0.0
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0.0:
        vt = vt.copy()
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T

    dyaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    translation = tgt_mean - rot @ src_mean
    return float(translation[0]), float(translation[1]), _wrap_angle(dyaw)


def _xy_eigen_ratio(points_xy: np.ndarray) -> float:
    """Return ``lambda_min / lambda_max`` of the horizontal covariance."""

    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
        return 0.0
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(pts.shape[0])
    try:
        eigvals = np.linalg.eigvalsh(cov)
    except np.linalg.LinAlgError:
        return 0.0
    lam_min = float(max(eigvals[0], 0.0))
    lam_max = float(max(eigvals[-1], 0.0))
    if lam_max <= 1e-12:
        return 0.0
    return float(np.clip(lam_min / lam_max, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Nearest-neighbour backends
# ---------------------------------------------------------------------------


def _nearest_neighbours_numpy(
    target_xyz: np.ndarray, query_xyz: np.ndarray, chunk_size: int = 256
) -> Tuple[np.ndarray, np.ndarray]:
    """Chunked brute-force nearest neighbour fallback.

    Returns ``(distances, target_indices)`` with Euclidean distances.
    """

    target = np.asarray(target_xyz, dtype=np.float64)
    query = np.asarray(query_xyz, dtype=np.float64)
    if query.shape[0] == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    if target.shape[0] == 0:
        return np.full(query.shape[0], np.inf), np.full(query.shape[0], -1, dtype=np.int64)

    target_sq = np.einsum("ij,ij->i", target, target)
    out_d = np.empty(query.shape[0], dtype=np.float64)
    out_i = np.empty(query.shape[0], dtype=np.int64)
    for start in range(0, query.shape[0], max(1, int(chunk_size))):
        stop = min(query.shape[0], start + max(1, int(chunk_size)))
        block = query[start:stop]
        # ||q||^2 + ||t||^2 - 2 q.t, clipped to protect against round-off.
        dist_sq = (
            np.einsum("ij,ij->i", block, block)[:, None]
            + target_sq[None, :]
            - 2.0 * (block @ target.T)
        )
        np.maximum(dist_sq, 0.0, out=dist_sq)
        idx = np.argmin(dist_sq, axis=1)
        out_i[start:stop] = idx
        out_d[start:stop] = np.sqrt(dist_sq[np.arange(stop - start), idx])
    return out_d, out_i


class _NearestNeighbourIndex:
    """Nearest-neighbour index with a SciPy fast path and NumPy fallback."""

    def __init__(self, points_xyz: np.ndarray) -> None:
        self.points = np.asarray(points_xyz, dtype=np.float64)
        self._tree = None
        if cKDTree is not None and self.points.shape[0] > 0:
            try:
                self._tree = cKDTree(self.points)
            except Exception:
                self._tree = None

    def query(self, query_xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        query = np.asarray(query_xyz, dtype=np.float64)
        if self._tree is not None:
            distances, indices = self._tree.query(query, k=1)
            return (
                np.asarray(distances, dtype=np.float64).reshape(-1),
                np.asarray(indices, dtype=np.int64).reshape(-1),
            )
        return _nearest_neighbours_numpy(self.points, query)


# ---------------------------------------------------------------------------
# Point-cloud preprocessing and 4-DoF ICP
# ---------------------------------------------------------------------------


def voxel_downsample(
    points_xyz: Any, voxel_m: float = 0.25, max_points: int = 1200
) -> np.ndarray:
    """Deterministic voxel-centroid downsampling followed by stride capping.

    Parameters
    ----------
    points_xyz:
        ``(N, 3)`` input cloud.  Non-finite rows are dropped.
    voxel_m:
        Edge length of the voxel grid.  Non-positive values skip voxelisation.
    max_points:
        Maximum output size.  A deterministic stride is used when the voxel
        cloud is still larger; values ``<= 0`` disable the cap.

    Returns
    -------
    np.ndarray
        ``(M, 3)`` float64 array ordered lexicographically by voxel key.
    """

    pts = _as_points(points_xyz)
    if pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)

    voxel = float(voxel_m)
    if voxel > 0.0:
        keys = np.floor(pts / voxel).astype(np.int64)
        # np.unique(axis=0) sorts lexicographically, making the result
        # independent of the input point order and fully deterministic.
        unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
        n_voxels = unique_keys.shape[0]
        counts = np.bincount(inverse, minlength=n_voxels).astype(np.float64)
        sums = np.column_stack(
            [
                np.bincount(inverse, weights=pts[:, axis], minlength=n_voxels)
                for axis in range(3)
            ]
        ).astype(np.float64, copy=False)
        pts = sums / counts[:, None]

    cap = int(max_points)
    if cap > 0 and pts.shape[0] > cap:
        idx = np.linspace(0, pts.shape[0] - 1, cap, dtype=np.int64)
        pts = pts[idx]
    return np.ascontiguousarray(pts, dtype=np.float64)


def register_4dof_icp(
    src_pts: Any,
    tgt_pts: Any,
    max_corresp_m: float = 1.2,
    max_iters: int = 15,
    init_dx: float = 0.0,
    init_dy: float = 0.0,
    init_dz: float = 0.0,
    init_dyaw: float = 0.0,
    convergence_tol: float = 1e-4,
    huber_k: float = 1.5,
) -> Dict[str, Any]:
    """Robust 4-DoF (x, y, z, yaw) point-to-point ICP.

    The horizontal transform is solved in closed form each iteration with a
    weighted 2-D Kabsch/SVD.  The vertical correction is the median of the
    matched ``tgt_z - src_z`` residuals, which prevents ground/outlier points
    from dragging the road surface up or down.

    Parameters
    ----------
    src_pts, tgt_pts:
        ``(N, 3)`` clouds already expressed in a common frame.  If the caller
        has a prior prediction, it should pre-align ``src_pts`` and leave the
        defaults at zero, or pass the prior through the ``init_*`` arguments.
    max_corresp_m:
        Nearest-neighbour correspondence gate in metres.
    max_iters:
        Maximum ICP iterations.
    init_dx, init_dy, init_dz, init_dyaw:
        Initial correction guess.
    convergence_tol:
        Stop when the parameter update norm (metres + radians) is below this.
    huber_k:
        Huber cutoff in units of the robust residual scale.

    Returns
    -------
    dict
        ``{dx, dy, dz, dyaw, fitness, rmse_m, inlier_count,
        xy_eigen_ratio, converged}``.  ``fitness`` is the fraction of source
        points with a target correspondence inside ``max_corresp_m``.
    """

    src = _as_points(src_pts, "src_pts")
    tgt = _as_points(tgt_pts, "tgt_pts")
    corr_gate = max(0.0, float(max_corresp_m))

    dx = float(init_dx)
    dy = float(init_dy)
    dz = float(init_dz)
    dyaw = _wrap_angle(init_dyaw)
    converged = False
    inlier_count = 0
    fitness = 0.0
    rmse = float("inf")
    eigen_ratio = 0.0

    failure = {
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "dyaw": dyaw,
        "fitness": 0.0,
        "rmse_m": float("inf"),
        "inlier_count": 0,
        "xy_eigen_ratio": 0.0,
        "converged": False,
    }
    if src.shape[0] < 3 or tgt.shape[0] < 3 or corr_gate <= 0.0:
        return failure

    index = _NearestNeighbourIndex(tgt)
    iterations = max(1, int(max_iters))
    last_rmse = float("inf")
    # Identify elevated vertical structure points (facades/walls/poles above the
    # flat ground plane) so horizontal Kabsch is not pinned to the prior by
    # featureless ground-to-ground nearest neighbours.
    z_ground = float(np.percentile(src[:, 2], 15))
    elev_src_mask = src[:, 2] > (z_ground + 0.45)
    fine_gate = min(corr_gate, 0.65) if iterations >= 6 else corr_gate
    coarse_iters = iterations // 2

    for _iteration in range(iterations):
        iter_gate = corr_gate if _iteration < coarse_iters else fine_gate
        transformed = _rotate_z(src, dyaw)
        transformed[:, 0] += dx
        transformed[:, 1] += dy
        transformed[:, 2] += dz

        distances, nn_idx = index.query(transformed)
        valid = np.isfinite(distances) & (distances <= iter_gate) & (nn_idx >= 0)
        if int(valid.sum()) < 3 and iter_gate < corr_gate:
            valid = np.isfinite(distances) & (distances <= corr_gate) & (nn_idx >= 0)
        inlier_count = int(valid.sum())
        fitness = float(inlier_count) / float(src.shape[0])
        if inlier_count < 3:
            return {
                "dx": dx,
                "dy": dy,
                "dz": dz,
                "dyaw": dyaw,
                "fitness": fitness,
                "rmse_m": float("inf"),
                "inlier_count": inlier_count,
                "xy_eigen_ratio": 0.0,
                "converged": False,
            }

        match_dist = distances[valid]
        rmse = float(np.sqrt(np.mean(match_dist * match_dist)))
        matched_src = src[valid]
        matched_tgt = tgt[nn_idx[valid]]

        # Solve Z from all matched points (ground constrains Z tightly), and
        # solve XY + yaw from elevated vertical structures whenever enough
        # elevated correspondences exist.
        dz_residual = matched_tgt[:, 2] - matched_src[:, 2]
        new_dz = float(np.median(dz_residual))

        elev_valid = valid & elev_src_mask
        if int(elev_valid.sum()) >= 20:
            xy_src = src[elev_valid]
            xy_tgt = tgt[nn_idx[elev_valid]]
            xy_dist = distances[elev_valid]
        else:
            xy_src = matched_src
            xy_tgt = matched_tgt
            xy_dist = match_dist

        # Huber weights from the current residual distribution.  The MAD
        # scale is guarded so exact/very clean synthetic clouds keep unit
        # weights instead of amplifying numerical noise.
        med = float(np.median(xy_dist))
        mad = float(np.median(np.abs(xy_dist - med)))
        scale = max(1.4826 * mad, 1e-6)
        cutoff = max(float(huber_k) * scale, 1e-6)
        weights = np.ones_like(xy_dist, dtype=np.float64)
        heavy = xy_dist > cutoff
        weights[heavy] = cutoff / np.maximum(xy_dist[heavy], 1e-12)

        # Horizontal Kabsch uses the original source points and their matched
        # target points, yielding an absolute 4-DoF correction.
        new_dx, new_dy, new_dyaw = _weighted_xy_kabsch(
            xy_src[:, :2], xy_tgt[:, :2], weights
        )

        step = (
            abs(new_dx - dx)
            + abs(new_dy - dy)
            + abs(new_dz - dz)
            + abs(_wrap_angle(new_dyaw - dyaw))
        )
        rmse_change = abs(rmse - last_rmse)
        dx, dy, dz, dyaw = new_dx, new_dy, new_dz, _wrap_angle(new_dyaw)
        last_rmse = rmse

        if (
            _iteration >= coarse_iters
            and step <= float(convergence_tol)
            and rmse_change <= float(convergence_tol)
        ):
            converged = True
            break

    # Final evaluation at the returned parameters using the fine gate so
    # out-of-FOV boundary points beyond 0.65 m do not inflate converged RMSE.
    transformed = _rotate_z(src, dyaw)
    transformed[:, 0] += dx
    transformed[:, 1] += dy
    transformed[:, 2] += dz
    distances, nn_idx = index.query(transformed)
    valid = np.isfinite(distances) & (distances <= fine_gate) & (nn_idx >= 0)
    inlier_count = int(valid.sum())
    fitness = float(inlier_count) / float(src.shape[0])
    if inlier_count > 0:
        match_dist = distances[valid]
        rmse = float(np.sqrt(np.mean(match_dist * match_dist)))
        matched_src = src[valid]
        eigen_ratio = _xy_eigen_ratio(matched_src[:, :2])
    else:
        rmse = float("inf")
        eigen_ratio = 0.0

    return {
        "dx": float(dx),
        "dy": float(dy),
        "dz": float(dz),
        "dyaw": _wrap_angle(dyaw),
        "fitness": float(fitness),
        "rmse_m": float(rmse),
        "inlier_count": inlier_count,
        "xy_eigen_ratio": float(eigen_ratio),
        "converged": bool(converged),
    }


# ---------------------------------------------------------------------------
# Keyframe store and loop detector
# ---------------------------------------------------------------------------


@dataclass
class _Keyframe:
    kf_id: int
    stamp_ns: int
    points: np.ndarray
    p_map: np.ndarray
    yaw_map: float


class SubmapLoopDetector:
    """Spatial/temporal candidate search plus gated 4-DoF Voxel-ICP.

    Typical use::

        detector = SubmapLoopDetector()
        detector.add_keyframe_scan(kf_id, stamp_ns, local_xyz, p_map, yaw_map)
        edge = detector.detect_loop(current_kf_id, poses_dict)
        if edge is not None and edge.accepted:
            ...

    ``poses_dict`` is optional.  When supplied, entries override the poses
    stored by :meth:`add_keyframe_scan`, which lets an optimiser feed back
    updated keyframe poses without rebuilding the cloud store.  A pose entry
    may be ``(p_map, yaw_or_quaternion)``, a dict containing ``p_map``/``p`` and
    ``q_map``/``q``/``yaw``, or a homogeneous ``(4, 4)`` matrix.
    """

    def __init__(self, config: Optional[LoopClosureConfig] = None) -> None:
        self.config = config if config is not None else LoopClosureConfig()
        self._keyframes: Dict[int, _Keyframe] = {}
        self.last_result: Optional[LoopClosureResult] = None

    # -- keyframe management -------------------------------------------------

    def add_keyframe_scan(
        self,
        kf_id: int,
        stamp_ns: int,
        points_local_lidar: Any,
        p_map: Any,
        q_map: Any,
    ) -> None:
        """Store a downsampled local scan and its map-frame planar pose."""

        points = voxel_downsample(
            points_local_lidar,
            voxel_m=self.config.voxel_m,
            max_points=self.config.max_points_per_kf,
        )
        p = np.asarray(p_map, dtype=np.float64).reshape(-1)
        if p.size != 3:
            raise ValueError("p_map must contain exactly three values")
        if not np.all(np.isfinite(p)):
            raise ValueError("p_map must be finite")
        yaw = _yaw_from_orientation(q_map)
        self._keyframes[int(kf_id)] = _Keyframe(
            kf_id=int(kf_id),
            stamp_ns=int(stamp_ns),
            points=points,
            p_map=p.copy(),
            yaw_map=_wrap_angle(yaw),
        )

    def has_keyframe(self, kf_id: int) -> bool:
        return int(kf_id) in self._keyframes

    def keyframe_ids(self) -> Iterable[int]:
        return tuple(sorted(self._keyframes.keys()))

    # -- pose resolution -----------------------------------------------------

    @staticmethod
    def _pose_from_entry(
        entry: Any, fallback_p: np.ndarray, fallback_yaw: float
    ) -> Tuple[np.ndarray, float]:
        p = np.asarray(fallback_p, dtype=np.float64).copy()
        yaw = float(fallback_yaw)

        if entry is None:
            return p, yaw

        if isinstance(entry, Mapping):
            for key in ("p_map", "p", "position", "translation"):
                if key in entry and entry[key] is not None:
                    candidate = np.asarray(entry[key], dtype=np.float64).reshape(-1)
                    if candidate.size == 3:
                        p = candidate.copy()
                    break
            for key in ("q_map", "q", "yaw", "orientation", "quat"):
                if key in entry and entry[key] is not None:
                    yaw = _yaw_from_orientation(entry[key])
                    break
            return p, _wrap_angle(yaw)

        if isinstance(entry, (tuple, list)):
            if len(entry) >= 1 and entry[0] is not None:
                candidate = np.asarray(entry[0], dtype=np.float64).reshape(-1)
                if candidate.size == 3:
                    p = candidate.copy()
            if len(entry) >= 2 and entry[1] is not None:
                yaw = _yaw_from_orientation(entry[1])
            return p, _wrap_angle(yaw)

        arr = np.asarray(entry, dtype=np.float64)
        if arr.shape == (4, 4):
            p = arr[:3, 3].copy()
            yaw = _wrap_angle(math.atan2(float(arr[1, 0]), float(arr[0, 0])))
        elif arr.reshape(-1).size == 3:
            p = arr.reshape(3).copy()
        return p, _wrap_angle(yaw)

    def _resolve_pose(
        self,
        kf_id: int,
        poses: Optional[Mapping[int, Any]],
        fallback: _Keyframe,
    ) -> Tuple[np.ndarray, float]:
        if poses is not None and kf_id in poses:
            return self._pose_from_entry(poses[kf_id], fallback.p_map, fallback.yaw_map)
        return fallback.p_map.copy(), float(fallback.yaw_map)

    # -- target submap -------------------------------------------------------

    def _build_target_submap(
        self,
        kf_i: int,
        p_i: Any,
        yaw_i: float,
        keyframes_poses_dict: Optional[Mapping[int, Any]] = None,
    ) -> np.ndarray:
        """Aggregate ``kf_i +- target_window_kfs`` scans into kf_i's frame.

        Each neighbour's local cloud is mapped to the map frame with its
        resolved pose ``(p_n, yaw_n)`` and then re-expressed in kf_i's
        heading-aligned planar frame::

            p_in_i = R_z(-yaw_i) @ (R_z(yaw_n) @ p_local + p_n - p_i)

        The union is voxel-downsampled, which both merges overlapping surfaces
        and caps the result at ``2 * max_points_per_kf`` points.  With a zero
        window (or when no neighbour keyframe exists) the anchor keyframe's own
        cloud is returned unchanged, preserving the legacy single-scan target.
        """

        anchor = self._keyframes.get(int(kf_i))
        if anchor is None:
            return np.empty((0, 3), dtype=np.float64)

        cfg = self.config
        window = max(0, int(cfg.target_window_kfs))
        if window == 0:
            return anchor.points

        lo = int(kf_i) - window
        hi = int(kf_i) + window
        p_i_vec = np.asarray(p_i, dtype=np.float64).reshape(3).copy()
        yaw_i_f = float(yaw_i)

        chunks = []
        for kf_n in range(lo, hi + 1):
            kf = self._keyframes.get(kf_n)
            if kf is None or kf.points.shape[0] == 0:
                continue
            if kf_n == int(kf_i):
                p_n, yaw_n = p_i_vec, yaw_i_f
            else:
                p_n, yaw_n = self._resolve_pose(
                    kf_n, keyframes_poses_dict, kf
                )
            p_n = np.asarray(p_n, dtype=np.float64).reshape(3)
            # Compose local -> map -> kf_i heading-aligned frame in one rotation.
            delta = p_n - p_i_vec
            pts = _rotate_z(kf.points, float(yaw_n) - yaw_i_f)
            pts += _rotate_z(delta, -yaw_i_f)
            chunks.append(pts)

        if not chunks:
            return anchor.points
        if len(chunks) == 1:
            # Window contains only the anchor: identical to the legacy target.
            return anchor.points

        merged = np.vstack(chunks)
        cap = int(cfg.max_points_per_kf) * 4
        cap = max(1, cap) if int(cfg.max_points_per_kf) > 0 else 0
        return voxel_downsample(merged, voxel_m=cfg.voxel_m, max_points=cap)

    # -- detection -----------------------------------------------------------

    def detect_loop(
        self,
        kf_j: int,
        keyframes_poses_dict: Optional[Mapping[int, Any]] = None,
    ) -> Optional[LoopClosureResult]:
        """Search and verify one loop candidate for keyframe ``kf_j``.

        Returns ``None`` only when no historical keyframe passes the temporal,
        index, spatial-radius and vertical-difference pre-gates.  A candidate
        that reaches ICP but fails a quality/geometric gate is returned with
        ``accepted=False`` and a machine-readable ``reject_reason``.
        """

        kf_j = int(kf_j)
        current = self._keyframes.get(kf_j)
        if current is None:
            return None
        p_j, yaw_j = self._resolve_pose(kf_j, keyframes_poses_dict, current)

        cfg = self.config
        min_gap = max(0, int(cfg.min_kf_gap))
        min_time_ns = max(0.0, float(cfg.min_time_gap_s)) * 1e9
        radius = max(0.0, float(cfg.search_radius_xy_m))
        max_z = max(0.0, float(cfg.max_z_diff_m))

        candidates = []
        for kf_i, candidate in self._keyframes.items():
            if kf_i >= kf_j:
                continue
            if (kf_j - kf_i) < min_gap:
                continue
            if abs(float(current.stamp_ns) - float(candidate.stamp_ns)) < min_time_ns:
                continue

            p_i, yaw_i = self._resolve_pose(kf_i, keyframes_poses_dict, candidate)
            dz_prior = abs(float(p_j[2] - p_i[2]))
            if dz_prior > max_z:
                continue
            dist_xy = float(math.hypot(float(p_j[0] - p_i[0]), float(p_j[1] - p_i[1])))
            if dist_xy > radius:
                continue
            if candidate.points.shape[0] < 3 or current.points.shape[0] < 3:
                continue

            candidates.append((dist_xy, candidate, p_i, yaw_i))

        if not candidates:
            return None

        # Verify the closest spatial candidates first; a nearby opposite-heading
        # revisit usually wins on the first try, while the extra candidates
        # avoid a single unlucky ICP initialisation destroying the loop.
        candidates.sort(key=lambda item: item[0])
        max_candidates = max(1, int(cfg.max_candidates))
        best_rejected: Optional[LoopClosureResult] = None

        for _dist, candidate, p_i, yaw_i in candidates[:max_candidates]:
            dyaw_prior = _wrap_angle(yaw_j - yaw_i)
            dp_world_xy = np.array(
                [p_j[0] - p_i[0], p_j[1] - p_i[1], p_j[2] - p_i[2]],
                dtype=np.float64,
            )
            # Relative prior expressed in kf_i's heading-aligned frame.
            dp_in_i = _rotate_z(dp_world_xy, -yaw_i)
            src_in_i = _rotate_z(current.points, dyaw_prior)
            src_in_i += dp_in_i

            target = self._build_target_submap(
                candidate.kf_id, p_i, yaw_i, keyframes_poses_dict
            )
            if target.shape[0] < 3:
                continue

            icp = register_4dof_icp(
                src_in_i,
                target,
                max_corresp_m=cfg.icp_max_corresp_m,
                max_iters=cfg.icp_max_iters,
            )

            dx = float(icp["dx"])
            dy = float(icp["dy"])
            dz = float(icp["dz"])
            dyaw_corr = _wrap_angle(icp["dyaw"])
            # Undo the ICP correction in the relative-pose composition:
            # corrected p_j-p_i = R(dyaw_corr) @ prior + t_corr.
            rel_dp = _rotate_z(dp_in_i, dyaw_corr)
            rel_dp[0] += dx
            rel_dp[1] += dy
            rel_dp[2] += dz
            rel_dyaw = _wrap_angle(dyaw_prior + dyaw_corr)

            corr_xy = float(math.hypot(dx, dy))
            corr_z = abs(dz)
            corr_yaw = abs(dyaw_corr)
            fitness = float(icp["fitness"])
            rmse = float(icp["rmse_m"])
            eigen_ratio = float(icp["xy_eigen_ratio"])

            reject_reason = ""
            if fitness < float(cfg.min_inlier_ratio):
                reject_reason = "low_inlier_ratio"
            elif not math.isfinite(rmse) or rmse > float(cfg.max_inlier_rmse_m):
                reject_reason = "high_inlier_rmse"
            elif corr_xy > float(cfg.max_corr_xy_m):
                reject_reason = "xy_correction_too_large"
            elif corr_z > float(cfg.max_corr_z_m):
                reject_reason = "z_correction_too_large"
            elif corr_yaw > math.radians(float(cfg.max_corr_yaw_deg)):
                reject_reason = "yaw_correction_too_large"
            elif eigen_ratio < float(cfg.min_xy_eigen_ratio):
                reject_reason = "degenerate_xy_geometry"

            result = LoopClosureResult(
                kf_i=int(candidate.kf_id),
                kf_j=kf_j,
                rel_dp_in_i_frame=rel_dp,
                rel_dyaw_rad=rel_dyaw,
                fitness=fitness,
                rmse_m=rmse,
                accepted=(reject_reason == ""),
                reject_reason=reject_reason,
            )
            if result.accepted:
                self.last_result = result
                return result
            # Keep the strongest rejection so callers/diagnostics still get a
            # meaningful edge when every verified candidate fails a gate.
            if best_rejected is None or result.fitness > best_rejected.fitness:
                best_rejected = result

        self.last_result = best_rejected
        return best_rejected


__all__ = [
    "LoopClosureConfig",
    "LoopClosureCandidate",
    "LoopClosureResult",
    "voxel_downsample",
    "register_4dof_icp",
    "SubmapLoopDetector",
]