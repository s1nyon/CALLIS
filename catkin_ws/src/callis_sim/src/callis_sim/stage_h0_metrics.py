"""Independent ground-truth metrics for the Stage H0 high-altitude survey stack.

The functions in this module implement the acceptance calculations described by
procurement document ``doc/source.pdf`` sections 3.3.2.1--3.3.2.3, 3.3.3.2 and
4.2(1)(2).  They deliberately depend only on the Python standard library and
NumPy so that they can be used as an independent oracle outside ROS/Gazebo.

The implementation is intentionally conservative:

* trajectory ground truth is linearly interpolated at the estimate timestamps;
* a timestamp is only accepted when the bracketing truth samples are no farther
  apart than ``max_gap_s`` (exact truth samples are always accepted);
* corridor checkpoints are deterministic, independent ground-truth points, not
  samples copied from the map being evaluated;
* point-cloud residuals are measured against the local surface (a robust local
  plane fit), with nearest-point distance as fallback;
* missing map support produces an infinite residual and therefore fails the
  corresponding accuracy checks.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np


_EPS = 1e-12
_TRAJECTORY_XY_LIMIT_M = 0.3
_TRAJECTORY_Z_LIMIT_M = 0.5
_POINTCLOUD_FRAC_0P3 = 0.70
_POINTCLOUD_FRAC_0P5 = 0.95
_POINTCLOUD_MAX_SEGMENT_RMSE_M = 1.0

# One checkpoint is placed on the centreline for every five lateral samples.
_LATERAL_PATTERN = (-1.0, -0.5, 0.0, 0.5, 1.0)


# ---------------------------------------------------------------------------
# Small array / geometry helpers
# ---------------------------------------------------------------------------
def _as_xyz_array(values: Any, name: str) -> np.ndarray:
    """Return a finite ``(N, 3)`` float array, allowing empty input."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.empty((0, 3), dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite coordinates")
    return arr


def _as_stamp_array(values: Any, name: str) -> np.ndarray:
    """Return a finite one-dimensional float timestamp array."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite timestamps")
    return arr


def _safe_rmse(residuals: np.ndarray) -> float:
    """RMSE over residuals; one infinite residual makes the RMSE infinite."""
    if residuals.size == 0:
        return float("inf")
    if not np.all(np.isfinite(residuals)):
        return float("inf")
    return float(np.sqrt(np.mean(np.square(residuals))))


def _point_at_distance(
    points: np.ndarray, cumulative: np.ndarray, distance_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a polyline at an arc-length distance.

    Returns ``(point, unit_tangent)``.  ``points`` must contain at least two
    samples and ``cumulative`` must be strictly increasing.
    """
    if points.shape[0] < 2:
        raise ValueError("polyline needs at least two distinct points")
    total = float(cumulative[-1])
    s = min(max(float(distance_m), 0.0), total)
    idx = int(np.searchsorted(cumulative, s, side="right") - 1)
    idx = min(max(idx, 0), points.shape[0] - 2)
    span = float(cumulative[idx + 1] - cumulative[idx])
    if span <= _EPS:
        weight = 0.0
    else:
        weight = (s - float(cumulative[idx])) / span
        weight = min(max(weight, 0.0), 1.0)
    point = points[idx] * (1.0 - weight) + points[idx + 1] * weight
    tangent = points[idx + 1] - points[idx]
    norm = float(np.linalg.norm(tangent))
    if norm <= _EPS:
        tangent = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        tangent = tangent / norm
    return point, tangent


def _horizontal_lateral(tangent: np.ndarray) -> np.ndarray:
    """Horizontal unit vector perpendicular to the horizontal tangent."""
    horizontal = np.array([-tangent[1], tangent[0], 0.0], dtype=float)
    norm = float(np.linalg.norm(horizontal))
    if norm <= _EPS:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return horizontal / norm


def _surface_normal(tangent: np.ndarray, lateral: np.ndarray) -> np.ndarray:
    """Upward-ish normal of the road surface at a checkpoint."""
    normal = np.cross(tangent, lateral)
    norm = float(np.linalg.norm(normal))
    if norm <= _EPS:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    normal = normal / norm
    if normal[2] < 0.0:
        normal = -normal
    return normal


def _parse_roads(roads: Any) -> list[dict[str, Any]]:
    """Validate and normalise the ``gt_spec['roads']`` entries."""
    if not isinstance(roads, (list, tuple)) or len(roads) == 0:
        raise ValueError("gt_spec['roads'] must be a non-empty list")

    parsed: list[dict[str, Any]] = []
    for road_index, road in enumerate(roads):
        if not isinstance(road, Mapping):
            raise ValueError(f"road #{road_index} must be a mapping")
        if "points" not in road:
            raise ValueError(f"road #{road_index} is missing 'points'")
        points = _as_xyz_array(road["points"], f"roads[{road_index}].points")
        if points.shape[0] < 2:
            raise ValueError(f"road #{road_index} needs at least two points")

        # Remove consecutive duplicate vertices so that cumulative distances
        # are strictly increasing and tangents are well defined.
        keep = np.ones(points.shape[0], dtype=bool)
        if points.shape[0] > 1:
            steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
            keep[1:] = steps > _EPS
        points = points[keep]
        if points.shape[0] < 2:
            raise ValueError(f"road #{road_index} collapses to a single point")

        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(steps)))
        width_m = float(road.get("width_m", 0.0))
        if not math.isfinite(width_m) or width_m < 0.0:
            raise ValueError(f"road #{road_index} has invalid 'width_m'")
        parsed.append(
            {
                "index": road_index,
                "id": str(road.get("id", f"road_{road_index}")),
                "points": points,
                "cumulative": cumulative,
                "length_m": float(cumulative[-1]),
                "width_m": width_m,
            }
        )
    return parsed


def _build_segments(
    roads: list[dict[str, Any]], segment_length_m: float
) -> list[dict[str, Any]]:
    """Split every road into consecutive arc-length segments."""
    segments: list[dict[str, Any]] = []
    segment_id = 0
    for road in roads:
        total = float(road["length_m"])
        if total <= _EPS:
            continue
        count = max(1, int(math.ceil(total / segment_length_m - 1e-9)))
        for index in range(count):
            start = index * segment_length_m
            end = min(total, start + segment_length_m)
            if end <= start + _EPS and index > 0:
                continue
            segments.append(
                {
                    "segment_id": segment_id,
                    "road_index": road["index"],
                    "road_id": road["id"],
                    "start_m": float(start),
                    "end_m": float(end),
                    "length_m": float(end - start),
                }
            )
            segment_id += 1
    return segments


def _auto_checkpoints(
    roads: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    checkpoints_per_segment: int,
    corridor_half_width_m: float,
) -> list[dict[str, Any]]:
    """Create deterministic checkpoints on the centreline and across width."""
    road_by_index = {road["index"]: road for road in roads}
    checkpoints: list[dict[str, Any]] = []
    for segment in segments:
        road = road_by_index[segment["road_index"]]
        lateral_half_width = float(corridor_half_width_m)
        if road["width_m"] > 0.0:
            lateral_half_width = min(lateral_half_width, 0.5 * road["width_m"])
        for index in range(checkpoints_per_segment):
            fraction = (index + 0.5) / float(checkpoints_per_segment)
            distance = segment["start_m"] + fraction * segment["length_m"]
            centre, tangent = _point_at_distance(
                road["points"], road["cumulative"], distance
            )
            lateral = _horizontal_lateral(tangent)
            offset = (
                _LATERAL_PATTERN[index % len(_LATERAL_PATTERN)]
                * lateral_half_width
            )
            xyz = centre + lateral * offset
            normal = _surface_normal(tangent, lateral)
            checkpoints.append(
                {
                    "segment_id": segment["segment_id"],
                    "xyz": xyz,
                    "normal": normal,
                }
            )
    return checkpoints


def _explicit_checkpoints(entries: Any) -> list[dict[str, Any]]:
    """Validate explicitly supplied ground-truth checkpoints."""
    if not isinstance(entries, (list, tuple)):
        raise ValueError("gt_spec['checkpoints'] must be a list")
    checkpoints: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or "xyz" not in entry:
            raise ValueError(f"checkpoints[{index}] must contain 'xyz'")
        xyz = np.asarray(entry["xyz"], dtype=float).reshape(-1)
        if xyz.size != 3 or not np.all(np.isfinite(xyz)):
            raise ValueError(f"checkpoints[{index}]['xyz'] must be finite [x,y,z]")
        try:
            segment_id = int(entry.get("segment_id", -1))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"checkpoints[{index}]['segment_id'] must be an integer"
            ) from exc
        normal_value = entry.get("normal")
        if normal_value is None:
            normal = np.array([0.0, 0.0, 1.0], dtype=float)
        else:
            normal = np.asarray(normal_value, dtype=float).reshape(-1)
            if normal.size != 3 or not np.all(np.isfinite(normal)):
                raise ValueError(
                    f"checkpoints[{index}]['normal'] must be finite [nx,ny,nz]"
                )
            norm = float(np.linalg.norm(normal))
            normal = (
                normal / norm
                if norm > _EPS
                else np.array([0.0, 0.0, 1.0], dtype=float)
            )
        checkpoints.append(
            {"segment_id": segment_id, "xyz": xyz, "normal": normal}
        )
    return checkpoints


# ---------------------------------------------------------------------------
# Spatial index and local surface query
# ---------------------------------------------------------------------------
class _PointGrid:
    """Simple uniform-grid spatial index (standard library + NumPy only)."""

    def __init__(self, points: np.ndarray, cell_size: float):
        if cell_size <= 0.0:
            raise ValueError("cell_size must be positive")
        self.points = np.asarray(points, dtype=float)
        self.cell_size = float(cell_size)
        self._cells: dict[tuple[int, ...], np.ndarray] = {}
        if self.points.size == 0:
            return
        keys = np.floor(self.points / self.cell_size).astype(np.int64)
        buckets: dict[tuple[int, ...], list[int]] = {}
        for index, key in enumerate(keys):
            buckets.setdefault(tuple(int(v) for v in key), []).append(index)
        self._cells = {
            key: np.asarray(values, dtype=np.int64)
            for key, values in buckets.items()
        }

    def query_indices(self, point: np.ndarray, radius: float) -> np.ndarray:
        """Return candidate indices from grid cells overlapping the radius."""
        if not self._cells:
            return np.empty(0, dtype=np.int64)
        point = np.asarray(point, dtype=float).reshape(-1)
        radius = float(radius)
        if radius < 0.0:
            raise ValueError("radius must be non-negative")
        reach = int(math.ceil(radius / self.cell_size))
        base = np.floor(point / self.cell_size).astype(np.int64)
        chunks: list[np.ndarray] = []
        # D is 2 or 3 in this module; iterate the small cube explicitly.
        if base.size == 2:
            for dx in range(-reach, reach + 1):
                for dy in range(-reach, reach + 1):
                    found = self._cells.get(
                        (int(base[0] + dx), int(base[1] + dy))
                    )
                    if found is not None:
                        chunks.append(found)
        else:
            for dx in range(-reach, reach + 1):
                for dy in range(-reach, reach + 1):
                    for dz in range(-reach, reach + 1):
                        found = self._cells.get(
                            (
                                int(base[0] + dx),
                                int(base[1] + dy),
                                int(base[2] + dz),
                            )
                        )
                        if found is not None:
                            chunks.append(found)
        if not chunks:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(chunks)

    def nearest(
        self, point: np.ndarray, radius: float
    ) -> tuple[np.ndarray | None, float]:
        """Return the nearest indexed point inside ``radius`` and its distance."""
        point = np.asarray(point, dtype=float).reshape(-1)
        candidates = self.query_indices(point, radius)
        if candidates.size == 0:
            return None, float("inf")
        deltas = self.points[candidates] - point
        distances = np.linalg.norm(deltas, axis=1)
        inside = distances <= radius + 1e-12
        if not np.any(inside):
            return None, float("inf")
        candidates = candidates[inside]
        distances = distances[inside]
        best = int(np.argmin(distances))
        return self.points[candidates[best]], float(distances[best])


def _local_surface_residual(
    checkpoint_xyz: np.ndarray,
    map_points: np.ndarray,
    grid: _PointGrid | None,
    search_radius_m: float,
    max_neighbors: int = 400,
) -> tuple[float, int]:
    """Residual from a checkpoint to the local map surface.

    A local plane is fitted with an SVD/eigen-decomposition when at least three
    neighbours are available; the residual is the perpendicular distance to
    that plane.  For one or two neighbours, or for a degenerate (collinear)
    neighbourhood, the nearest-point distance is used instead.
    """
    if grid is None or map_points.size == 0:
        return float("inf"), 0
    candidates = grid.query_indices(checkpoint_xyz, search_radius_m)
    if candidates.size == 0:
        return float("inf"), 0

    deltas = map_points[candidates] - checkpoint_xyz
    squared = np.einsum("ij,ij->i", deltas, deltas)
    inside = squared <= (search_radius_m * search_radius_m) + 1e-12
    candidates = candidates[inside]
    squared = squared[inside]
    if candidates.size == 0:
        return float("inf"), 0

    if candidates.size > max_neighbors:
        keep = np.argpartition(squared, max_neighbors - 1)[:max_neighbors]
        candidates = candidates[keep]
        squared = squared[keep]

    neighbours = map_points[candidates]
    nearest_distance = float(np.sqrt(np.min(squared)))
    if neighbours.shape[0] < 3:
        return nearest_distance, int(neighbours.shape[0])

    centroid = np.mean(neighbours, axis=0)
    centred = neighbours - centroid
    covariance = (centred.T @ centred) / float(neighbours.shape[0])
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    except np.linalg.LinAlgError:
        return nearest_distance, int(neighbours.shape[0])

    # eigenvalues are ascending: index 0 is the surface-normal direction.
    # A nearly one-dimensional neighbourhood does not define a stable plane.
    if eigenvalues[1] <= 1e-10:
        return nearest_distance, int(neighbours.shape[0])
    normal = eigenvectors[:, 0]
    plane_distance = abs(float(np.dot(checkpoint_xyz - centroid, normal)))
    if not math.isfinite(plane_distance):
        return nearest_distance, int(neighbours.shape[0])
    return plane_distance, int(neighbours.shape[0])


# ---------------------------------------------------------------------------
# 3.3.2.3 / 4.2 trajectory accuracy
# ---------------------------------------------------------------------------
def evaluate_trajectory_accuracy(
    est_stamps_s: Any,
    est_xyz: Any,
    truth_stamps_s: Any,
    truth_xyz: Any,
    max_gap_s: float = 0.15,
) -> dict:
    """Evaluate an estimated trajectory against independent truth.

    Truth is linearly interpolated at each estimate timestamp.  A sample is
    matched only when its timestamp lies inside the truth time span and the
    truth samples bracketing it are at most ``max_gap_s`` apart.  Exact truth
    timestamps are accepted even when the neighbouring truth interval is
    sparse, because no interpolation is required in that case.

    Returns ``x_rmse_m, y_rmse_m, z_rmse_m, xy_rmse_m, max_xy_err_m,
    max_z_err_m, matched_samples`` and the strict procurement verdict
    ``pass_3_3_2_3``.  When no sample can be matched, the error fields are
    ``inf`` and the verdict is ``False``.
    """
    if max_gap_s <= 0.0:
        raise ValueError("max_gap_s must be positive")

    est_stamps = _as_stamp_array(est_stamps_s, "est_stamps_s")
    truth_stamps = _as_stamp_array(truth_stamps_s, "truth_stamps_s")
    est = _as_xyz_array(est_xyz, "est_xyz")
    truth = _as_xyz_array(truth_xyz, "truth_xyz")

    if est.shape[0] != est_stamps.shape[0]:
        raise ValueError("est_stamps_s and est_xyz must have the same length")
    if truth.shape[0] != truth_stamps.shape[0]:
        raise ValueError("truth_stamps_s and truth_xyz must have the same length")

    if est.shape[0] == 0 or truth.shape[0] < 2:
        return {
            "x_rmse_m": float("inf"),
            "y_rmse_m": float("inf"),
            "z_rmse_m": float("inf"),
            "xy_rmse_m": float("inf"),
            "max_xy_err_m": float("inf"),
            "max_z_err_m": float("inf"),
            "matched_samples": 0,
            "pass_3_3_2_3": False,
        }

    order = np.argsort(truth_stamps, kind="mergesort")
    truth_stamps = truth_stamps[order]
    truth = truth[order]

    # Keep the first sample for duplicated truth timestamps.
    unique_stamps, unique_indices = np.unique(truth_stamps, return_index=True)
    truth_stamps = unique_stamps
    truth = truth[unique_indices]
    if truth_stamps.shape[0] < 2:
        return {
            "x_rmse_m": float("inf"),
            "y_rmse_m": float("inf"),
            "z_rmse_m": float("inf"),
            "xy_rmse_m": float("inf"),
            "max_xy_err_m": float("inf"),
            "max_z_err_m": float("inf"),
            "matched_samples": 0,
            "pass_3_3_2_3": False,
        }

    first = float(truth_stamps[0])
    last = float(truth_stamps[-1])
    inside = (est_stamps >= first) & (est_stamps <= last)
    indices = np.searchsorted(truth_stamps, est_stamps, side="right") - 1
    indices = np.clip(indices, 0, truth_stamps.shape[0] - 2)
    gaps = truth_stamps[indices + 1] - truth_stamps[indices]
    weights = (est_stamps - truth_stamps[indices]) / gaps
    # Guard against tiny numerical excursions at the endpoints.
    weights = np.clip(weights, 0.0, 1.0)
    on_sample = (weights <= 1e-9) | (weights >= 1.0 - 1e-9)
    valid = inside & ((gaps <= max_gap_s) | on_sample)

    if not np.any(valid):
        return {
            "x_rmse_m": float("inf"),
            "y_rmse_m": float("inf"),
            "z_rmse_m": float("inf"),
            "xy_rmse_m": float("inf"),
            "max_xy_err_m": float("inf"),
            "max_z_err_m": float("inf"),
            "matched_samples": 0,
            "pass_3_3_2_3": False,
        }

    selected_est = est[valid]
    selected_indices = indices[valid]
    selected_weights = weights[valid]
    aligned_truth = (
        truth[selected_indices] * (1.0 - selected_weights)[:, None]
        + truth[selected_indices + 1] * selected_weights[:, None]
    )
    deltas = selected_est - aligned_truth
    dx = deltas[:, 0]
    dy = deltas[:, 1]
    dz = deltas[:, 2]
    xy_error = np.sqrt(dx * dx + dy * dy)

    x_rmse = float(np.sqrt(np.mean(dx * dx)))
    y_rmse = float(np.sqrt(np.mean(dy * dy)))
    z_rmse = float(np.sqrt(np.mean(dz * dz)))
    xy_rmse = float(np.sqrt(np.mean(dx * dx + dy * dy)))
    max_xy = float(np.max(xy_error))
    max_z = float(np.max(np.abs(dz)))

    passed = bool(
        (x_rmse < _TRAJECTORY_XY_LIMIT_M)
        and (y_rmse < _TRAJECTORY_XY_LIMIT_M)
        and (z_rmse < _TRAJECTORY_Z_LIMIT_M)
    )
    return {
        "x_rmse_m": x_rmse,
        "y_rmse_m": y_rmse,
        "z_rmse_m": z_rmse,
        "xy_rmse_m": xy_rmse,
        "max_xy_err_m": max_xy,
        "max_z_err_m": max_z,
        "matched_samples": int(np.count_nonzero(valid)),
        "pass_3_3_2_3": passed,
    }


# ---------------------------------------------------------------------------
# 3.3.2.1 / 3.3.2.2 / 4.2(1)(2) corridor point-cloud accuracy
# ---------------------------------------------------------------------------
def _resample_road_2d(
    roads: list[dict[str, Any]],
    corridor_half_width_m: float,
    step_m: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Dense 2-D centreline samples plus each sample's effective half-width.

    The effective half-width is capped by the road's own ``width_m`` so that
    ghosting statistics describe road cells rather than arbitrary cells in a
    wide evaluation corridor.
    """
    samples: list[np.ndarray] = []
    half_widths: list[float] = []
    for road in roads:
        total = float(road["length_m"])
        if total <= _EPS:
            continue
        half_width = float(corridor_half_width_m)
        if road["width_m"] > 0.0:
            half_width = min(half_width, 0.5 * road["width_m"])
        count = int(math.floor(total / step_m))
        distances = [index * step_m for index in range(count + 1)]
        if distances[-1] < total - 1e-9:
            distances.append(total)
        for distance in distances:
            point, _ = _point_at_distance(
                road["points"], road["cumulative"], distance
            )
            samples.append(point[:2])
            half_widths.append(half_width)
    if not samples:
        return np.empty((0, 2), dtype=float), np.empty(0, dtype=float)
    return np.asarray(samples, dtype=float), np.asarray(half_widths, dtype=float)


def _ghosting_statistics(
    map_points: np.ndarray,
    roads: list[dict[str, Any]],
    corridor_half_width_m: float,
) -> tuple[float, float, int]:
    """p50/p95 z-spread over occupied 1 m x 1 m road cells.

    Only cells whose centre is inside the evaluation corridor are considered;
    the corridor is capped by each road's own ``width_m``.  A cell contributes
    when it contains at least two map points; its spread is ``max(z) - min(z)``,
    i.e. the local apparent road/ghost thickness.
    """
    if map_points.shape[0] < 2 or not roads:
        return 0.0, 0.0, 0

    road_samples, road_half_widths = _resample_road_2d(
        roads, corridor_half_width_m, step_m=1.0
    )
    if road_samples.shape[0] == 0:
        return 0.0, 0.0, 0

    max_allowed_radius = float(np.max(road_half_widths)) + 0.75
    sample_grid = _PointGrid(road_samples, max(max_allowed_radius, 1.0))

    cell_xy = np.floor(map_points[:, :2]).astype(np.int64)
    unique_cells, inverse = np.unique(cell_xy, axis=0, return_inverse=True)
    centres = unique_cells.astype(float) + 0.5

    road_cell_mask = np.zeros(unique_cells.shape[0], dtype=bool)
    for index, centre in enumerate(centres):
        candidates = sample_grid.query_indices(centre, max_allowed_radius)
        if candidates.size == 0:
            continue
        deltas = road_samples[candidates] - centre
        distance_squared = np.einsum("ij,ij->i", deltas, deltas)
        allowed = road_half_widths[candidates] + 0.75
        if np.any(distance_squared <= allowed * allowed):
            road_cell_mask[index] = True

    counts = np.bincount(inverse, minlength=unique_cells.shape[0])
    z_min = np.full(unique_cells.shape[0], np.inf, dtype=float)
    z_max = np.full(unique_cells.shape[0], -np.inf, dtype=float)
    np.minimum.at(z_min, inverse, map_points[:, 2])
    np.maximum.at(z_max, inverse, map_points[:, 2])

    valid = road_cell_mask & (counts >= 2)
    if not np.any(valid):
        return 0.0, 0.0, 0
    spreads = z_max[valid] - z_min[valid]
    p50 = float(np.percentile(spreads, 50.0))
    p95 = float(np.percentile(spreads, 95.0))
    return p50, p95, int(spreads.size)


def _evaluate_scale_refs(
    scale_refs: Any,
    map_points: np.ndarray,
    grid: _PointGrid | None,
    search_radius_m: float,
) -> list[dict[str, Any]]:
    """Measure map distance between the nearest map points to scale endpoints."""
    if scale_refs is None:
        return []
    if not isinstance(scale_refs, (list, tuple)):
        raise ValueError("gt_spec['scale_refs'] must be a list")

    results: list[dict[str, Any]] = []
    for index, ref in enumerate(scale_refs):
        if not isinstance(ref, Mapping):
            raise ValueError(f"scale_refs[{index}] must be a mapping")
        name = str(ref.get("name", f"scale_ref_{index}"))
        p1 = np.asarray(ref.get("p1"), dtype=float).reshape(-1)
        p2 = np.asarray(ref.get("p2"), dtype=float).reshape(-1)
        if p1.size != 3 or p2.size != 3:
            raise ValueError(f"scale_refs[{index}] endpoints must be [x,y,z]")
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
            raise ValueError(f"scale_refs[{index}] endpoints must be finite")
        true_distance = float(ref.get("true_dist_m"))
        if not math.isfinite(true_distance) or true_distance <= 0.0:
            raise ValueError(
                f"scale_refs[{index}]['true_dist_m'] must be positive"
            )

        q1, d1 = (
            grid.nearest(p1, search_radius_m)
            if grid is not None
            else (None, float("inf"))
        )
        q2, d2 = (
            grid.nearest(p2, search_radius_m)
            if grid is not None
            else (None, float("inf"))
        )
        if q1 is None or q2 is None:
            map_distance = float("inf")
            relative_error = float("inf")
            matched = False
        else:
            map_distance = float(np.linalg.norm(q1 - q2))
            relative_error = abs(map_distance - true_distance) / true_distance
            matched = True
        results.append(
            {
                "name": name,
                "true_dist_m": true_distance,
                "map_dist_m": float(map_distance),
                "rel_error": float(relative_error),
                "nearest_p1_dist_m": float(d1),
                "nearest_p2_dist_m": float(d2),
                "matched": bool(matched),
            }
        )
    return results


def evaluate_corridor_pointcloud_accuracy(
    map_xyz: Any,
    gt_spec: dict,
    segment_length_m: float = 1000.0,
    corridor_half_width_m: float = 10.0,
    checkpoints_per_segment: int = 10,
    search_radius_m: float = 1.5,
) -> dict:
    """Evaluate corridor point-cloud geometry against independent truth.

    ``gt_spec`` must contain ``roads`` (centreline polylines with ``id``,
    ``points`` and ``width_m``).  It may also contain explicit ``checkpoints``
    entries ``{'segment_id', 'xyz', 'normal'}`` and ``scale_refs`` entries
    ``{'name', 'p1', 'p2', 'true_dist_m'}``.

    If explicit checkpoints are absent (or empty), ``checkpoints_per_segment``
    deterministic checkpoints are generated in every 1000 m-style segment.
    They are spread uniformly along the segment and across
    ``±corridor_half_width_m`` (capped by ``width_m / 2`` so that checkpoints
    stay on the road); every fifth point lies exactly on the centreline.

    For every checkpoint the local map surface within ``search_radius_m`` is
    estimated by a local plane fit (nearest point fallback), and the residual
    is that perpendicular distance.  Per-segment RMSE, the 0.3 m/0.5 m
    fractions, the worst segment RMSE and 1 m x 1 m road-cell z-spread
    (ghosting) statistics are returned alongside ``pass_3_3_2_2``.
    """
    if not isinstance(gt_spec, Mapping):
        raise ValueError("gt_spec must be a mapping")
    if segment_length_m <= 0.0:
        raise ValueError("segment_length_m must be positive")
    if corridor_half_width_m < 0.0:
        raise ValueError("corridor_half_width_m must be non-negative")
    if int(checkpoints_per_segment) < 1:
        raise ValueError("checkpoints_per_segment must be at least 1")
    if search_radius_m <= 0.0:
        raise ValueError("search_radius_m must be positive")
    if "roads" not in gt_spec:
        raise ValueError("gt_spec is missing 'roads'")

    roads = _parse_roads(gt_spec["roads"])
    segments = _build_segments(roads, float(segment_length_m))
    if not segments:
        raise ValueError("gt_spec roads have zero total length")

    raw_checkpoints = gt_spec.get("checkpoints")
    if raw_checkpoints is not None and len(raw_checkpoints) > 0:
        checkpoints = _explicit_checkpoints(raw_checkpoints)
    else:
        checkpoints = _auto_checkpoints(
            roads,
            segments,
            int(checkpoints_per_segment),
            float(corridor_half_width_m),
        )

    map_points = _as_xyz_array(map_xyz, "map_xyz")
    grid = (
        _PointGrid(map_points, float(search_radius_m))
        if map_points.shape[0] > 0
        else None
    )

    checkpoint_results: list[dict[str, Any]] = []
    residuals: list[float] = []
    for checkpoint in checkpoints:
        residual, neighbour_count = _local_surface_residual(
            checkpoint["xyz"], map_points, grid, float(search_radius_m)
        )
        residuals.append(residual)
        checkpoint_results.append(
            {
                "segment_id": int(checkpoint["segment_id"]),
                "xyz": checkpoint["xyz"].tolist(),
                "normal": checkpoint["normal"].tolist(),
                "residual_m": float(residual),
                "neighbour_count": int(neighbour_count),
            }
        )

    residual_array = np.asarray(residuals, dtype=float)
    total_checkpoints = int(residual_array.size)
    matched_checkpoints = (
        int(np.count_nonzero(np.isfinite(residual_array)))
        if total_checkpoints
        else 0
    )
    if total_checkpoints:
        frac_0p3 = float(np.mean(residual_array < 0.3))
        frac_0p5 = float(np.mean(residual_array < 0.5))
    else:
        frac_0p3 = 0.0
        frac_0p5 = 0.0
    overall_rmse = _safe_rmse(residual_array)

    groups: dict[int, list[float]] = {}
    for checkpoint, residual in zip(checkpoint_results, residuals):
        groups.setdefault(int(checkpoint["segment_id"]), []).append(residual)

    segment_infos: list[dict[str, Any]] = []
    segment_rmse_map: dict[int, float] = {}
    for segment in segments:
        values = groups.pop(int(segment["segment_id"]), [])
        rmse = _safe_rmse(np.asarray(values, dtype=float)) if values else None
        if rmse is not None:
            segment_rmse_map[int(segment["segment_id"])] = float(rmse)
        segment_infos.append(
            {
                "segment_id": int(segment["segment_id"]),
                "road_id": segment["road_id"],
                "start_m": float(segment["start_m"]),
                "end_m": float(segment["end_m"]),
                "length_m": float(segment["length_m"]),
                "checkpoint_count": int(len(values)),
                "matched_count": int(
                    np.count_nonzero(np.isfinite(np.asarray(values, dtype=float)))
                )
                if values
                else 0,
                "rmse_m": None if rmse is None else float(rmse),
            }
        )

    # Explicit checkpoints may use segment ids outside the auto-split range.
    for segment_id, values in sorted(groups.items()):
        rmse = _safe_rmse(np.asarray(values, dtype=float))
        segment_rmse_map[int(segment_id)] = float(rmse)
        segment_infos.append(
            {
                "segment_id": int(segment_id),
                "road_id": None,
                "start_m": None,
                "end_m": None,
                "length_m": None,
                "checkpoint_count": int(len(values)),
                "matched_count": int(
                    np.count_nonzero(np.isfinite(np.asarray(values, dtype=float)))
                ),
                "rmse_m": float(rmse),
            }
        )

    if segment_rmse_map:
        max_segment_rmse = float(max(segment_rmse_map.values()))
    else:
        max_segment_rmse = float("inf")

    p50, p95, ghost_cells = _ghosting_statistics(
        map_points, roads, float(corridor_half_width_m)
    )

    scale_results = _evaluate_scale_refs(
        gt_spec.get("scale_refs"), map_points, grid, float(search_radius_m)
    )
    if scale_results:
        max_scale_rel_error = float(
            max(item["rel_error"] for item in scale_results)
        )
    else:
        max_scale_rel_error = None

    passed = bool(
        (frac_0p3 >= _POINTCLOUD_FRAC_0P3)
        and (frac_0p5 >= _POINTCLOUD_FRAC_0P5)
        and (max_segment_rmse < _POINTCLOUD_MAX_SEGMENT_RMSE_M)
    )

    return {
        "frac_lt_0p3m": frac_0p3,
        "frac_lt_0p5m": frac_0p5,
        "max_segment_rmse_m": float(max_segment_rmse),
        "overall_rmse_m": float(overall_rmse),
        "ghosting_z_p50_m": float(p50),
        "ghosting_z_p95_m": float(p95),
        "ghosting_cell_count": int(ghost_cells),
        "pass_3_3_2_2": passed,
        "checkpoint_count": total_checkpoints,
        "matched_checkpoints": matched_checkpoints,
        "segments": segment_infos,
        "segment_rmse_m": {
            int(key): float(value) for key, value in segment_rmse_map.items()
        },
        "checkpoints": checkpoint_results,
        "scale_refs": scale_results,
        "max_scale_rel_error": max_scale_rel_error,
    }


# ---------------------------------------------------------------------------
# 3.3.3.2 sensor compliance
# ---------------------------------------------------------------------------
def _numeric_check(
    name: str,
    measured: Any,
    comparator: str,
    threshold: float,
    threshold_text: str,
) -> dict[str, Any]:
    """Build a single pass/fail record for a numeric sensor requirement."""
    valid = isinstance(measured, (int, float, np.integer, np.floating)) and not (
        isinstance(measured, bool)
    )
    numeric = float(measured) if valid else float("nan")
    if valid and math.isfinite(numeric):
        if comparator == ">=":
            passed = numeric >= threshold
        elif comparator == ">":
            passed = numeric > threshold
        elif comparator == "<=":
            passed = numeric <= threshold
        elif comparator == "<":
            passed = numeric < threshold
        else:  # pragma: no cover - defensive programming
            raise ValueError(f"unsupported comparator: {comparator}")
        measured_value: Any = numeric
    else:
        passed = False
        measured_value = None if measured is None else measured

    return {
        "name": name,
        "measured": measured_value,
        "threshold": threshold_text,
        "threshold_value": float(threshold),
        "comparator": comparator,
        "required": True,
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
    }


def evaluate_sensor_compliance_3_3_3_2(sensor_stats: dict) -> dict:
    """Check Stage H0 sensor statistics against procurement 3.3.3.2.

    Required checks (all are evaluated independently; missing/invalid values
    fail rather than raising):

    * LiDAR: rate >= 9.5 Hz, max range > 200 m, horizontal FOV >= 70 deg,
      multi-return fields present.
    * RGB: width and height >= 1024 px, rate >= 9.5 Hz, HFOV >= 70 deg,
      GSD < 0.15 m.
    * IMU rate >= 195 Hz.
    * GNSS position and heading rates > 1 Hz.
    * LiDAR/RGB sync p95 <= 25 ms.
    * Cruise altitude AGL >= 98 m and cruise speed >= 9.8 m/s.

    Returns ``all_passed``, a ``checks`` mapping with measured value,
    threshold, pass/fail and status for every item, plus convenience lists of
    failed checks and flat ``pass_<name>`` booleans.
    """
    if not isinstance(sensor_stats, Mapping):
        raise ValueError("sensor_stats must be a mapping")

    checks: dict[str, dict[str, Any]] = {}

    def add(item: dict[str, Any]) -> None:
        checks[item["name"]] = item

    add(
        _numeric_check(
            "lidar_rate_hz",
            sensor_stats.get("lidar_rate_hz"),
            ">=",
            9.5,
            ">= 9.5 Hz",
        )
    )
    add(
        _numeric_check(
            "lidar_max_range_m",
            sensor_stats.get("lidar_max_range_m"),
            ">",
            200.0,
            "> 200.0 m",
        )
    )
    add(
        _numeric_check(
            "lidar_hfov_deg",
            sensor_stats.get("lidar_hfov_deg"),
            ">=",
            70.0,
            ">= 70.0 deg",
        )
    )

    multi_return_measured = sensor_stats.get("lidar_has_multi_return_fields")
    if isinstance(multi_return_measured, (bool, np.bool_)):
        multi_return_passed = bool(multi_return_measured)
    elif isinstance(multi_return_measured, (int, np.integer)) and not isinstance(
        multi_return_measured, bool
    ):
        multi_return_passed = bool(multi_return_measured)
    else:
        multi_return_passed = False
    add(
        {
            "name": "lidar_has_multi_return_fields",
            "measured": multi_return_measured,
            "threshold": "True",
            "threshold_value": True,
            "comparator": "is true",
            "required": True,
            "passed": bool(multi_return_passed),
            "status": "pass" if multi_return_passed else "fail",
        }
    )

    add(
        _numeric_check(
            "rgb_width",
            sensor_stats.get("rgb_width"),
            ">=",
            1024.0,
            ">= 1024 px",
        )
    )
    add(
        _numeric_check(
            "rgb_height",
            sensor_stats.get("rgb_height"),
            ">=",
            1024.0,
            ">= 1024 px",
        )
    )
    add(
        _numeric_check(
            "rgb_rate_hz",
            sensor_stats.get("rgb_rate_hz"),
            ">=",
            9.5,
            ">= 9.5 Hz",
        )
    )
    add(
        _numeric_check(
            "rgb_hfov_deg",
            sensor_stats.get("rgb_hfov_deg"),
            ">=",
            70.0,
            ">= 70.0 deg",
        )
    )
    add(
        _numeric_check(
            "rgb_gsd_m",
            sensor_stats.get("rgb_gsd_m"),
            "<",
            0.15,
            "< 0.15 m",
        )
    )
    add(
        _numeric_check(
            "imu_rate_hz",
            sensor_stats.get("imu_rate_hz"),
            ">=",
            195.0,
            ">= 195.0 Hz",
        )
    )
    add(
        _numeric_check(
            "gnss_pos_rate_hz",
            sensor_stats.get("gnss_pos_rate_hz"),
            ">",
            1.0,
            "> 1.0 Hz",
        )
    )
    add(
        _numeric_check(
            "gnss_heading_rate_hz",
            sensor_stats.get("gnss_heading_rate_hz"),
            ">",
            1.0,
            "> 1.0 Hz",
        )
    )
    add(
        _numeric_check(
            "lidar_rgb_sync_p95_ms",
            sensor_stats.get("lidar_rgb_sync_p95_ms"),
            "<=",
            25.0,
            "<= 25.0 ms",
        )
    )
    add(
        _numeric_check(
            "cruise_alt_agl_m",
            sensor_stats.get("cruise_alt_agl_m"),
            ">=",
            98.0,
            ">= 98.0 m",
        )
    )
    add(
        _numeric_check(
            "cruise_speed_mps",
            sensor_stats.get("cruise_speed_mps"),
            ">=",
            9.8,
            ">= 9.8 m/s",
        )
    )

    failed_checks = [name for name, item in checks.items() if not item["passed"]]
    passed_checks = [name for name, item in checks.items() if item["passed"]]
    all_passed = bool(len(failed_checks) == 0)

    result: dict[str, Any] = {
        "all_passed": all_passed,
        "checks": checks,
        "failed_checks": failed_checks,
        "passed_checks": passed_checks,
        "check_count": len(checks),
        "failed_check_count": len(failed_checks),
    }
    for name, item in checks.items():
        result[f"pass_{name}"] = bool(item["passed"])
    return result


__all__ = [
    "evaluate_trajectory_accuracy",
    "evaluate_corridor_pointcloud_accuracy",
    "evaluate_sensor_compliance_3_3_3_2",
]