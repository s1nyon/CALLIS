#!/usr/bin/env python3
"""Viewpoint planning for active 3-D semantic reconstruction.

The module is deliberately self-contained: it depends only on NumPy and the
Python standard library.  It does not import ROS, SciPy, or the hole extractor.

Coordinate convention (callis_map, FLU world frame):
    +X forward/east, +Y left/north, +Z up.

The RGB camera is rigidly mounted below/forward of the UAV and pitched down by
30 degrees.  Candidate viewpoints are placed on horizontal stand-off circles
around a hole centroid, at a height that points the optical axis at the hole.
Visibility is estimated with a small vectorized z-buffer.
"""

import math
from dataclasses import dataclass, fields, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


_EPS = 1.0e-12


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _as_xyz(value: Any, name: str = "point") -> np.ndarray:
    """Return a finite float64 vector with at least three components."""

    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        raise ValueError("%s must contain at least three numbers" % name)
    arr = arr[:3]
    if not np.all(np.isfinite(arr)):
        raise ValueError("%s must be finite" % name)
    return arr


def _as_points(value: Any, name: str = "points") -> np.ndarray:
    """Coerce an array-like to a finite (N, 3) float64 array."""

    if value is None:
        return np.empty((0, 3), dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != 3:
            raise ValueError("%s must be shaped (N, 3)" % name)
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("%s must be shaped (N, 3)" % name)
    arr = arr[:, :3]
    finite = np.all(np.isfinite(arr), axis=1)
    return arr[finite]


def _coerce_roi_tuple(roi: Any) -> Optional[Tuple[float, float, float, float]]:
    """Normalize an ROI mapping/sequence to a four-float tuple.

    The canonical stored order follows the JSON field order:
    ``(x_min, x_max, y_min, y_max)``.  The point test below also accepts the
    common ``(x_min, y_min, x_max, y_max)`` spelling when it is unambiguous.
    """

    if roi is None:
        return None
    if isinstance(roi, Mapping):
        try:
            x_min = roi.get("x_min", roi.get("xmin"))
            x_max = roi.get("x_max", roi.get("xmax"))
            y_min = roi.get("y_min", roi.get("ymin"))
            y_max = roi.get("y_max", roi.get("ymax"))
        except AttributeError:
            raise ValueError("invalid ROI mapping")
        if None in (x_min, x_max, y_min, y_max):
            raise ValueError("ROI mapping needs x_min/x_max/y_min/y_max")
        return (float(x_min), float(x_max), float(y_min), float(y_max))
    arr = tuple(float(v) for v in np.asarray(roi, dtype=np.float64).reshape(-1))
    if len(arr) != 4:
        raise ValueError("roi_xy must contain four numbers")
    return arr  # type: ignore[return-value]


def _roi_bounds(roi: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    """Return ``(x_min, x_max, y_min, y_max)`` for a four-number ROI.

    The preferred stored order follows ``active_recon.json``:
    ``(x_min, x_max, y_min, y_max)``.  The common bounding-box spelling
    ``(x_min, y_min, x_max, y_max)`` is also accepted.  The interpretation
    with the larger valid area wins, which removes ambiguity for normal
    axis-aligned regions.
    """

    x0, x1, y0, y1 = (float(v) for v in roi)
    a_ok = x0 <= x1 and y0 <= y1
    if a_ok:
        return (x0, x1, y0, y1)

    b_xmin, b_ymin, b_xmax, b_ymax = x0, y0, x1, y1
    if b_xmin <= b_xmax and b_ymin <= b_ymax:
        return (b_xmin, b_xmax, b_ymin, b_ymax)
    return (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))


def _point_in_roi(x: float, y: float, roi: Tuple[float, float, float, float]) -> bool:
    x_min, x_max, y_min, y_max = _roi_bounds(roi)
    return x_min <= x <= x_max and y_min <= y <= y_max


def _round_value(value: float, digits: int) -> float:
    rounded = round(float(value), int(digits))
    return 0.0 if rounded == 0.0 else rounded


# ---------------------------------------------------------------------------
# Camera model
# ---------------------------------------------------------------------------


@dataclass
class CameraModel:
    """Pinhole RGB camera rigidly mounted on the UAV.

    The optical frame follows the usual computer-vision convention:
    +x image-right, +y image-down, +z optical axis forward.
    """

    width: int = 640
    height: int = 480
    horizontal_fov_rad: float = 1.047
    pitch_down_rad: float = 0.5235987755982988
    body_offset_xyz_m: Tuple[float, float, float] = (0.08, 0.0, -0.045)
    min_depth_m: float = 0.5
    max_depth_m: float = 30.0

    def __post_init__(self) -> None:
        self.width = int(self.width)
        self.height = int(self.height)
        self.horizontal_fov_rad = float(self.horizontal_fov_rad)
        self.pitch_down_rad = float(self.pitch_down_rad)
        self.body_offset_xyz_m = tuple(float(v) for v in self.body_offset_xyz_m)
        if len(self.body_offset_xyz_m) != 3:
            raise ValueError("body_offset_xyz_m must contain three numbers")
        self.min_depth_m = float(self.min_depth_m)
        self.max_depth_m = float(self.max_depth_m)

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> "CameraModel":
        """Build a camera model from a JSON-like mapping.

        A top-level ``camera`` mapping is accepted as a convenience.
        Unknown keys are ignored so the same file can contain node options.
        """

        if cfg is None:
            return cls()
        if not isinstance(cfg, Mapping):
            raise TypeError("camera configuration must be a mapping")
        raw = cfg.get("camera", cfg)
        if not isinstance(raw, Mapping):
            raise TypeError("camera configuration must be a mapping")
        allowed = {field.name for field in fields(cls)}
        kwargs = {key: value for key, value in raw.items() if key in allowed}
        return cls(**kwargs)

    def intrinsics(
        self,
        out_width: Optional[int] = None,
        out_height: Optional[int] = None,
    ) -> Tuple[float, float, float, float]:
        """Return ``(fx, fy, cx, cy)`` scaled to the requested image size."""

        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera width and height must be positive")
        if not (0.0 < self.horizontal_fov_rad < math.pi):
            raise ValueError("horizontal_fov_rad must be in (0, pi)")

        width = self.width if out_width is None else int(out_width)
        height = self.height if out_height is None else int(out_height)
        if width <= 0 or height <= 0:
            raise ValueError("output width and height must be positive")

        fx_full = (float(self.width) * 0.5) / math.tan(
            0.5 * float(self.horizontal_fov_rad)
        )
        fy_full = fx_full
        cx_full = float(self.width) * 0.5
        cy_full = float(self.height) * 0.5

        sx = float(width) / float(self.width)
        sy = float(height) / float(self.height)
        return (
            float(fx_full * sx),
            float(fy_full * sy),
            float(cx_full * sx),
            float(cy_full * sy),
        )

    def camera_pose_from_uav(
        self,
        uav_xyz: Sequence[float],
        yaw_rad: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(cam_pos_world, R_world_opt)`` for a UAV pose.

        ``R_world_opt`` maps optical-frame vectors into the FLU world frame.
        A world point is transformed to the optical frame with
        ``p_cam = (p_world - cam_pos_world) @ R_world_opt``.
        """

        uav = _as_xyz(uav_xyz, "uav_xyz")
        yaw = float(yaw_rad)
        if not math.isfinite(yaw):
            raise ValueError("yaw_rad must be finite")
        if not (
            math.isfinite(self.pitch_down_rad)
            and math.isfinite(self.horizontal_fov_rad)
        ):
            raise ValueError("camera angles must be finite")

        cp = math.cos(yaw)
        sp = math.sin(yaw)
        r_z = np.array(
            [
                [cp, -sp, 0.0],
                [sp, cp, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        pitch = float(self.pitch_down_rad)
        sin_p = math.sin(pitch)
        cos_p = math.cos(pitch)

        # Camera axes expressed in the UAV body frame (FLU).
        x_opt_body = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        y_opt_body = np.array([-sin_p, 0.0, -cos_p], dtype=np.float64)
        z_opt_body = np.array([cos_p, 0.0, -sin_p], dtype=np.float64)

        r_world_opt = r_z @ np.column_stack(
            (x_opt_body, y_opt_body, z_opt_body)
        )
        offset = np.asarray(self.body_offset_xyz_m, dtype=np.float64)
        cam_pos_world = uav + r_z @ offset
        return cam_pos_world, r_world_opt


# ---------------------------------------------------------------------------
# Planner configuration and candidate representation
# ---------------------------------------------------------------------------


@dataclass
class ViewpointPlannerConfig:
    """Tunable parameters for stand-off sampling and visibility scoring."""

    occ_res_m: float = 0.5
    zbuf_width: int = 80
    zbuf_height: int = 60
    zbuf_tolerance_m: float = 0.85
    safety_clearance_m: float = 2.5
    facade_clearance_bonus_m: float = 0.5
    overhead_clearance_m: float = 2.5
    yaw_samples: int = 8
    standoff_radii_m: Tuple[float, ...] = (8.0, 13.0, 18.0)
    min_z_m: float = 4.0
    max_z_m: float = 20.0
    roi_xy: Optional[Tuple[float, float, float, float]] = None
    altitude_penalty_weight: float = 1.5
    top_k: int = 10
    min_expected_gain: int = 20
    min_viewpoint_separation_m: float = 10.0
    global_gain_slots: int = 4
    min_cost_floor_m: float = 12.0
    visited_suppression_radius_m: float = 16.0
    visited_viewpoint_radius_m: float = 8.0
    visited_max_revisits: int = 2
    blacklist_radius_m: float = 10.0

    def __post_init__(self) -> None:
        self.occ_res_m = float(self.occ_res_m)
        self.zbuf_width = int(self.zbuf_width)
        self.zbuf_height = int(self.zbuf_height)
        self.zbuf_tolerance_m = float(self.zbuf_tolerance_m)
        self.safety_clearance_m = float(self.safety_clearance_m)
        self.facade_clearance_bonus_m = max(0.0, float(self.facade_clearance_bonus_m))
        self.overhead_clearance_m = max(0.0, float(self.overhead_clearance_m))
        self.yaw_samples = int(self.yaw_samples)
        self.standoff_radii_m = tuple(
            float(value) for value in self.standoff_radii_m
        )
        self.min_z_m = float(self.min_z_m)
        self.max_z_m = float(self.max_z_m)
        if self.roi_xy is not None:
            self.roi_xy = _coerce_roi_tuple(self.roi_xy)
        self.altitude_penalty_weight = float(self.altitude_penalty_weight)
        self.top_k = int(self.top_k)
        self.min_expected_gain = int(self.min_expected_gain)
        self.min_viewpoint_separation_m = float(self.min_viewpoint_separation_m)
        self.global_gain_slots = max(0, int(self.global_gain_slots))
        self.min_cost_floor_m = max(1.0, float(self.min_cost_floor_m))
        self.visited_suppression_radius_m = max(0.0, float(self.visited_suppression_radius_m))
        self.visited_viewpoint_radius_m = max(0.0, float(self.visited_viewpoint_radius_m))
        self.visited_max_revisits = max(1, int(self.visited_max_revisits))
        self.blacklist_radius_m = float(self.blacklist_radius_m)

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> "ViewpointPlannerConfig":
        """Build from the top-level ``active_recon.json`` layout.

        The planner keys live under ``viewpoint_planning`` while altitude and
        ROI limits live at the top level.  A flat planner dictionary is also
        accepted.
        """

        if cfg is None:
            return cls()
        if not isinstance(cfg, Mapping):
            raise TypeError("viewpoint configuration must be a mapping")

        nested = cfg.get("viewpoint_planning", cfg)
        if not isinstance(nested, Mapping):
            raise TypeError("viewpoint_planning must be a mapping")

        allowed = {field.name for field in fields(cls)}
        params: Dict[str, Any] = {
            key: value for key, value in nested.items() if key in allowed
        }

        altitude = cfg.get("altitude_bounds_m")
        if altitude is not None:
            if isinstance(altitude, Mapping):
                if "min_z" in altitude:
                    params["min_z_m"] = altitude["min_z"]
                if "max_z" in altitude:
                    params["max_z_m"] = altitude["max_z"]
            else:
                alt_values = np.asarray(altitude, dtype=np.float64).reshape(-1)
                if alt_values.size >= 2:
                    params["min_z_m"] = float(alt_values[0])
                    params["max_z_m"] = float(alt_values[1])

        roi = cfg.get("roi_bounds_xy_m")
        if roi is not None and "roi_xy" not in params:
            params["roi_xy"] = _coerce_roi_tuple(roi)

        return cls(**params)


@dataclass
class ViewpointCandidate:
    """A safe, scored camera viewpoint generated for one hole cluster."""

    candidate_id: str
    source_hole_id: str
    layer: str
    hole_centroid: Tuple[float, float, float]
    unknown_voxels: int
    context_classes: List[str]
    viewpoint: Tuple[float, float, float, float]  # (x, y, z, yaw_rad)
    expected_gain: int
    visible_hole_cells: int
    visible_total_unk_cells: int
    cost_m: float
    distance_3d_m: float
    utility: float
    clearance_m: float

    def to_prompt_dict(self) -> Dict[str, Any]:
        """Return a compact JSON-ready description for a language model."""

        yaw_deg = math.degrees(float(self.viewpoint[3])) % 360.0
        yaw_deg = _round_value(yaw_deg, 1) % 360.0
        return {
            "id": str(self.candidate_id),
            "layer": str(self.layer),
            "hole_xyz": [
                _round_value(value, 1) for value in self.hole_centroid[:3]
            ],
            "unk_vox": int(self.unknown_voxels),
            "context": [str(value) for value in self.context_classes],
            "view_xyz": [
                _round_value(value, 1) for value in self.viewpoint[:3]
            ],
            "yaw_deg": float(yaw_deg),
            "expected_gain": int(self.expected_gain),
            "cost_m": _round_value(self.cost_m, 2),
            "utility": _round_value(self.utility, 2),
        }


# ---------------------------------------------------------------------------
# Occupancy index
# ---------------------------------------------------------------------------


class OccupancyIndex:
    """Coarse occupancy storage with an XY bucket lookup table."""

    def __init__(
        self,
        xyz: np.ndarray,
        res_m: float = 0.5,
        bucket_size_m: float = 10.0,
    ) -> None:
        self.res_m = float(res_m)
        self.bucket_size_m = float(bucket_size_m)
        if self.res_m <= 0.0:
            raise ValueError("res_m must be positive")
        if self.bucket_size_m <= 0.0:
            raise ValueError("bucket_size_m must be positive")

        points = _as_points(xyz, "xyz")
        if points.shape[0] > 1:
            # Fast 1-D mixed-radix voxel deduplication (5x faster than axis=0 unique).
            cells = np.floor(points / self.res_m).astype(np.int64)
            mins = cells.min(axis=0)
            spans = cells.max(axis=0) - mins + 1
            if (
                int(spans[0]) > 0
                and int(spans[1]) > 0
                and int(spans[2]) > 0
                and int(spans[0]) * int(spans[1]) * int(spans[2]) < (1 << 62)
            ):
                rel = cells - mins
                keys_1d = (rel[:, 0] * int(spans[1]) + rel[:, 1]) * int(spans[2]) + rel[:, 2]
                _, first_indices = np.unique(keys_1d, return_index=True)
            else:
                _, first_indices = np.unique(cells, axis=0, return_index=True)
            points = points[first_indices]

        self.xyz = np.ascontiguousarray(points, dtype=np.float32)
        self.points = self.xyz
        self._bucket_indices: Dict[Tuple[int, int], np.ndarray] = {}
        self._build_buckets()

    def _build_buckets(self) -> None:
        if self.xyz.shape[0] == 0:
            return
        keys = np.floor(
            self.xyz[:, :2].astype(np.float64) / self.bucket_size_m
        ).astype(np.int64)
        mins = keys.min(axis=0)
        span_y = int(keys[:, 1].max() - mins[1] + 1)
        if span_y > 0 and int(keys[:, 0].max() - mins[0] + 1) * span_y < (1 << 60):
            rel = keys - mins
            flat_keys = rel[:, 0] * span_y + rel[:, 1]
            order = np.argsort(flat_keys, kind="quicksort")
            sorted_keys = flat_keys[order]
            split_at = np.flatnonzero(np.diff(sorted_keys)) + 1
            starts = np.concatenate(([0], split_at))
            ends = np.concatenate((split_at, [sorted_keys.size]))
            for s_idx, e_idx in zip(starts.tolist(), ends.tolist()):
                k_val = int(sorted_keys[s_idx])
                ix = (k_val // span_y) + int(mins[0])
                iy = (k_val % span_y) + int(mins[1])
                self._bucket_indices[(ix, iy)] = order[s_idx:e_idx]
        else:
            unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
            order = np.argsort(inverse, kind="stable")
            sorted_inverse = inverse[order]
            split_at = np.flatnonzero(np.diff(sorted_inverse)) + 1
            groups = np.split(order, split_at)
            for key, group in zip(unique_keys, groups):
                self._bucket_indices[(int(key[0]), int(key[1]))] = np.asarray(
                    group, dtype=np.int64
                )

    def query_radius(
        self,
        center_xyz: Sequence[float],
        radius_m: float,
        sort: bool = True,
    ) -> np.ndarray:
        """Return downsampled occupancy points inside a 3-D sphere.

        Set ``sort=False`` for hot inner loops (such as z-buffer splatting)
        where point order does not affect the result.
        """

        empty = np.empty((0, 3), dtype=np.float32)
        if self.xyz.shape[0] == 0:
            return empty
        try:
            center = _as_xyz(center_xyz, "center_xyz")
        except ValueError:
            return empty
        radius = float(radius_m)
        if math.isnan(radius) or radius < 0.0:
            return empty
        # An infinite radius is a convenient way to request the whole map.
        if math.isinf(radius):
            candidates = self.xyz
        else:
            inv_bucket = 1.0 / self.bucket_size_m
            ix0 = int(math.floor((center[0] - radius) * inv_bucket))
            ix1 = int(math.floor((center[0] + radius) * inv_bucket))
            iy0 = int(math.floor((center[1] - radius) * inv_bucket))
            iy1 = int(math.floor((center[1] + radius) * inv_bucket))
            nx = ix1 - ix0 + 1
            ny = iy1 - iy0 + 1
            if nx <= 0 or ny <= 0 or (nx * ny) > max(
                4096, 4 * len(self._bucket_indices)
            ):
                candidates = self.xyz
            else:
                chunks: List[np.ndarray] = []
                for ix in range(ix0, ix1 + 1):
                    for iy in range(iy0, iy1 + 1):
                        indices = self._bucket_indices.get((ix, iy))
                        if indices is not None and indices.size:
                            chunks.append(self.xyz[indices])
                if chunks:
                    candidates = (
                        chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
                    )
                else:
                    return empty

        center_f32 = center.astype(np.float32)
        dx = candidates[:, 0] - center_f32[0]
        dy = candidates[:, 1] - center_f32[1]
        dz = candidates[:, 2] - center_f32[2]
        dist_sq = dx * dx + dy * dy + dz * dz
        mask = dist_sq <= np.float32(radius * radius)
        result = candidates[mask]
        if result.shape[0] == 0:
            return empty
        if sort:
            order = np.lexsort((result[:, 2], result[:, 1], result[:, 0]))
            result = result[order]
        return np.ascontiguousarray(result, dtype=np.float32)

    def min_clearance(
        self,
        point_xyz: Sequence[float],
        search_radius_m: float,
    ) -> float:
        """Return distance to the nearest occupancy point.

        If the search sphere contains no occupancy point, the supplied search
        radius is returned.  This provides a conservative saturation value.
        """

        radius = float(search_radius_m)
        if math.isnan(radius) or radius < 0.0:
            return 0.0
        nearest = self.query_radius(point_xyz, radius, sort=False)
        if nearest.shape[0] == 0:
            return float(radius)
        point = _as_xyz(point_xyz, "point_xyz").astype(np.float32)
        dx = nearest[:, 0] - point[0]
        dy = nearest[:, 1] - point[1]
        dz = nearest[:, 2] - point[2]
        return float(math.sqrt(float(np.min(dx * dx + dy * dy + dz * dz))))

    def local_max_z(
        self,
        center_xy: Sequence[float],
        radius_m: float,
    ) -> Optional[float]:
        """Return max occupied Z inside a vertical cylinder around ``center_xy``.

        Returns ``None`` if no occupied voxels fall within ``radius_m`` horizontally.
        """

        if self.xyz.shape[0] == 0:
            return None
        radius = float(radius_m)
        if not math.isfinite(radius) or radius <= 0.0:
            return None
        cx = float(center_xy[0])
        cy = float(center_xy[1])
        if not (math.isfinite(cx) and math.isfinite(cy)):
            return None

        inv_bucket = 1.0 / self.bucket_size_m
        ix0 = int(math.floor((cx - radius) * inv_bucket))
        ix1 = int(math.floor((cx + radius) * inv_bucket))
        iy0 = int(math.floor((cy - radius) * inv_bucket))
        iy1 = int(math.floor((cy + radius) * inv_bucket))
        chunks: List[np.ndarray] = []
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                indices = self._bucket_indices.get((ix, iy))
                if indices is not None and indices.size:
                    chunks.append(self.xyz[indices])
        if not chunks:
            return None
        candidates = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
        dx = candidates[:, 0] - np.float32(cx)
        dy = candidates[:, 1] - np.float32(cy)
        mask = (dx * dx + dy * dy) <= np.float32(radius * radius)
        if not np.any(mask):
            return None
        return float(np.max(candidates[mask, 2]))

    def corridor_max_z(
        self,
        start_xyz: Sequence[float],
        end_xyz: Sequence[float],
        sample_step_m: float = 4.0,
        half_width_m: float = 3.0,
        endpoint_margin_m: float = 5.0,
    ) -> Optional[float]:
        """Estimate the tallest occupied structure along the interior XY segment."""

        if self.xyz.shape[0] == 0:
            return None
        sx, sy = float(start_xyz[0]), float(start_xyz[1])
        ex, ey = float(end_xyz[0]), float(end_xyz[1])
        dist_xy = math.hypot(ex - sx, ey - sy)
        if dist_xy <= 2.0 * float(endpoint_margin_m) + 1.0:
            return None
        usable = dist_xy - 2.0 * float(endpoint_margin_m)
        n_samples = max(1, int(math.ceil(usable / max(1.0, float(sample_step_m)))))
        peak: Optional[float] = None
        for idx in range(n_samples + 1):
            frac = (float(endpoint_margin_m) + usable * (float(idx) / float(n_samples))) / dist_xy
            mx = sx + frac * (ex - sx)
            my = sy + frac * (ey - sy)
            z_val = self.local_max_z((mx, my), half_width_m)
            if z_val is not None and (peak is None or z_val > peak):
                peak = z_val
        return peak


# ---------------------------------------------------------------------------
# Visibility / unknown gain estimation
# ---------------------------------------------------------------------------


def _project_points(
    points: np.ndarray,
    cam_pos_world: np.ndarray,
    r_world_opt: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project world points (float32 fast path) and return pixel indices + mask."""

    if points.shape[0] == 0:
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float32)
        return empty_i, empty_i, empty_f, np.empty(0, dtype=bool)

    pts_f32 = np.asarray(points, dtype=np.float32)
    cam_f32 = np.asarray(cam_pos_world, dtype=np.float32).reshape(1, 3)
    rot_f32 = np.asarray(r_world_opt, dtype=np.float32)
    rel = pts_f32 - cam_f32
    cam = rel @ rot_f32
    depth = cam[:, 2]
    positive = np.isfinite(depth) & (depth > np.float32(0.0))
    safe_depth = np.where(positive, depth, np.float32(1.0))

    u_f = np.float32(fx) * cam[:, 0] / safe_depth + np.float32(cx)
    v_f = np.float32(fy) * cam[:, 1] / safe_depth + np.float32(cy)
    inside = (
        positive
        & np.isfinite(u_f)
        & np.isfinite(v_f)
        & (u_f >= np.float32(0.0))
        & (u_f < np.float32(width))
        & (v_f >= np.float32(0.0))
        & (v_f < np.float32(height))
    )
    u = np.zeros(points.shape[0], dtype=np.int32)
    v = np.zeros(points.shape[0], dtype=np.int32)
    u[inside] = u_f[inside].astype(np.int32)
    v[inside] = v_f[inside].astype(np.int32)
    return u, v, depth, inside


def estimate_visible_gain(
    uav_xyz: Sequence[float],
    yaw_rad: float,
    occ_index: OccupancyIndex,
    unk_xyz: np.ndarray,
    unk_weights: np.ndarray,
    hole_mask: np.ndarray,
    camera: CameraModel,
    config: ViewpointPlannerConfig,
) -> Tuple[int, int, int]:
    """Estimate visible unknown voxels for one camera pose.

    Occupancy points within the camera's maximum range are splatted into a
    small depth buffer with ``np.minimum.at``.  Unknown points are then tested
    against that buffer with a depth tolerance to account for discretization.

    Returns:
        ``(expected_gain, visible_hole_cells, visible_total_unk_cells)``.
    """

    width = int(config.zbuf_width)
    height = int(config.zbuf_height)
    if width <= 0 or height <= 0:
        raise ValueError("z-buffer dimensions must be positive")

    points = np.asarray(unk_xyz, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3 or points.shape[0] == 0:
        return (0, 0, 0)
    points = points[:, :3]
    n_points = points.shape[0]

    weights = np.asarray(unk_weights, dtype=np.float64).reshape(-1)
    if weights.size != n_points:
        raise ValueError("unk_weights must have one value per unknown point")

    mask = np.asarray(hole_mask, dtype=bool).reshape(-1)
    if mask.size != n_points:
        raise ValueError("hole_mask must have one value per unknown point")

    cam_pos, r_world_opt = camera.camera_pose_from_uav(uav_xyz, yaw_rad)
    fx, fy, cx, cy = camera.intrinsics(width, height)

    # Build a minimum-depth image of all nearby occupied cells (unsorted fast path).
    max_depth = np.float32(camera.max_depth_m)
    min_depth = np.float32(camera.min_depth_m)
    near_occ = occ_index.query_radius(cam_pos, float(camera.max_depth_m), sort=False)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    if near_occ.shape[0] > 0:
        ou, ov, odepth, ovalid = _project_points(
            near_occ,
            cam_pos,
            r_world_opt,
            fx,
            fy,
            cx,
            cy,
            width,
            height,
        )
        ovalid &= (odepth >= np.float32(0.0)) & (odepth <= max_depth)
        if np.any(ovalid):
            np.minimum.at(zbuf, (ov[ovalid], ou[ovalid]), odepth[ovalid])

    # Test unknown cells against the visible depth surface.
    u, v, depth, valid = _project_points(
        points,
        cam_pos,
        r_world_opt,
        fx,
        fy,
        cx,
        cy,
        width,
        height,
    )
    valid &= (depth >= min_depth) & (depth <= max_depth)
    if not np.any(valid):
        return (0, 0, 0)

    valid_indices = np.flatnonzero(valid)
    visible = depth[valid_indices] <= (
        zbuf[v[valid_indices], u[valid_indices]]
        + np.float32(config.zbuf_tolerance_m)
    )
    if not np.any(visible):
        return (0, 0, 0)

    visible_indices = valid_indices[visible]
    total_gain = float(np.sum(weights[visible_indices], dtype=np.float64))
    expected_gain = int(round(total_gain))
    if expected_gain < 0:
        expected_gain = 0
    visible_hole_cells = int(np.count_nonzero(mask[visible_indices]))
    visible_total_unk_cells = int(visible_indices.size)
    return (expected_gain, visible_hole_cells, visible_total_unk_cells)


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------


def _hole_attr(hole: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if hasattr(hole, name):
            value = getattr(hole, name)
            if value is not None:
                return value
    return default


def _normalize_blacklist(
    blacklist: Optional[Sequence[Sequence[float]]],
) -> np.ndarray:
    if blacklist is None:
        return np.empty((0, 3), dtype=np.float64)
    points = _as_points(blacklist, "blacklist")
    return points


def _prepare_hole_samples(
    hole: Any,
    hole_index: int,
) -> Optional[Dict[str, Any]]:
    """Read duck-typed HoleCluster fields and normalize sample arrays."""

    raw_samples = _hole_attr(
        hole,
        "sample_xyz",
        "sample_points",
        "unknown_xyz",
        default=None,
    )
    if raw_samples is None:
        return None
    samples = _as_points(raw_samples, "hole.sample_xyz")
    if samples.shape[0] == 0:
        return None

    raw_weights = _hole_attr(
        hole,
        "sample_weights",
        "weights",
        "sample_weight",
        default=None,
    )
    if raw_weights is None:
        weights = np.ones(samples.shape[0], dtype=np.float64)
    else:
        weights = np.asarray(raw_weights, dtype=np.float64).reshape(-1)
        if weights.size == 1:
            weights = np.full(samples.shape[0], float(weights[0]), dtype=np.float64)
        elif weights.size < samples.shape[0]:
            weights = np.pad(
                weights,
                (0, samples.shape[0] - weights.size),
                mode="constant",
                constant_values=1.0,
            )
        elif weights.size > samples.shape[0]:
            weights = weights[: samples.shape[0]]
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

    finite = np.all(np.isfinite(samples), axis=1)
    if not np.all(finite):
        samples = samples[finite]
        weights = weights[finite]
        if samples.shape[0] == 0:
            return None

    centroid_raw = _hole_attr(
        hole,
        "centroid",
        "centroid_xyz",
        "center",
        default=None,
    )
    if centroid_raw is None:
        centroid = np.mean(samples, axis=0)
    else:
        centroid = _as_xyz(centroid_raw, "hole.centroid")

    bbox_max_raw = _hole_attr(
        hole,
        "bbox_max",
        "bbox_max_xyz",
        "bounds_max",
        default=None,
    )
    if bbox_max_raw is None:
        bbox_max = np.max(samples, axis=0)
    else:
        bbox_max = _as_xyz(bbox_max_raw, "hole.bbox_max")

    hole_id_raw = _hole_attr(
        hole,
        "hole_id",
        "cluster_id",
        "id",
        default="hole_%02d" % (hole_index + 1),
    )
    layer = str(_hole_attr(hole, "layer", "layer_name", default="unknown"))
    unknown_voxels_raw = _hole_attr(
        hole,
        "unknown_voxels",
        "voxel_count",
        "n_unknown_voxels",
        default=None,
    )
    if unknown_voxels_raw is None:
        unknown_voxels = int(round(float(np.sum(weights))))
    else:
        unknown_voxels = int(round(float(unknown_voxels_raw)))

    context_raw = _hole_attr(
        hole,
        "context_classes",
        "context",
        "classes",
        default=[],
    )
    if context_raw is None:
        context_classes: List[str] = []
    elif isinstance(context_raw, str):
        context_classes = [context_raw]
    else:
        context_classes = [str(value) for value in np.asarray(context_raw).reshape(-1)]

    return {
        "sample_xyz": samples.astype(np.float64, copy=False),
        "sample_weights": weights.astype(np.float64, copy=False),
        "centroid": centroid.astype(np.float64, copy=False),
        "bbox_max": bbox_max.astype(np.float64, copy=False),
        "hole_id": str(hole_id_raw),
        "layer": layer,
        "unknown_voxels": unknown_voxels,
        "context_classes": context_classes,
    }


def plan_viewpoint_candidates(
    xyz: np.ndarray,
    labels: np.ndarray,
    holes: Sequence[Any],
    uav_pose: Sequence[float],
    config: Optional[ViewpointPlannerConfig] = None,
    camera: Optional[CameraModel] = None,
    blacklist: Optional[Sequence[Sequence[float]]] = None,
    visited_regions: Optional[Sequence[Sequence[float]]] = None,
    visited_viewpoints: Optional[Sequence[Sequence[float]]] = None,
) -> List[ViewpointCandidate]:
    """Generate ranked, collision-free candidate viewpoints for hole clusters.

    ``labels`` is accepted for API compatibility with the map arrays; the
    semantic context comes from each hole's ``context_classes`` attribute.

    Candidate positions follow the requested stand-off parameterization::

        px = hx - r * cos(yaw)
        py = hy - r * sin(yaw)
        pz = clamp(hz + r * tan(pitch_down), min_z, max_z)
    """

    config = config or ViewpointPlannerConfig()
    camera = camera or CameraModel()
    del labels  # Intentionally unused; kept in the public signature.

    if config.top_k <= 0:
        return []

    uav = np.asarray(uav_pose, dtype=np.float64).reshape(-1)
    if uav.size < 3 or not np.all(np.isfinite(uav[:3])):
        raise ValueError("uav_pose must contain at least (x, y, z)")
    uav_xyz = uav[:3]
    uav_z = float(uav_xyz[2])

    occ_index = OccupancyIndex(xyz, res_m=config.occ_res_m)
    zbuf_occ_res = max(float(config.occ_res_m), 1.0)
    zbuf_occ_index = (
        occ_index
        if zbuf_occ_res <= float(config.occ_res_m) + 1e-9
        else OccupancyIndex(occ_index.xyz, res_m=zbuf_occ_res)
    )

    # Collect every hole's coarse unknown samples into one global evaluation
    # set.  Each hole keeps its slice so visibility can also be attributed to
    # the source cluster.
    records: List[Dict[str, Any]] = []
    sample_blocks: List[np.ndarray] = []
    weight_blocks: List[np.ndarray] = []
    for index, hole in enumerate(holes):
        prepared = _prepare_hole_samples(hole, index)
        if prepared is None:
            continue
        start = sum(block.shape[0] for block in sample_blocks)
        sample_blocks.append(prepared["sample_xyz"])
        weight_blocks.append(prepared["sample_weights"])
        prepared["sample_start"] = int(start)
        prepared["sample_end"] = int(start + prepared["sample_xyz"].shape[0])
        records.append(prepared)

    if not records:
        return []

    global_unk_xyz = np.ascontiguousarray(
        np.concatenate(sample_blocks, axis=0), dtype=np.float32
    )
    global_unk_weights = np.concatenate(weight_blocks, axis=0)
    total_unk = int(global_unk_xyz.shape[0])
    if total_unk == 0:
        return []

    blacklist_points = _normalize_blacklist(blacklist)
    blacklist_radius = max(0.0, float(config.blacklist_radius_m))
    visited_reg_pts = _normalize_blacklist(visited_regions)
    visited_vp_pts = _normalize_blacklist(visited_viewpoints)
    visited_reg_r = max(0.0, float(config.visited_suppression_radius_m))
    visited_vp_r = max(0.0, float(config.visited_viewpoint_radius_m))
    max_revisits = max(1, int(config.visited_max_revisits))
    min_cost_floor = max(1.0, float(config.min_cost_floor_m))

    tan_pitch = math.tan(float(camera.pitch_down_rad))
    yaw_samples = int(config.yaw_samples)
    radii = tuple(float(value) for value in config.standoff_radii_m)
    if yaw_samples <= 0 or not radii:
        return []
    max_standoff = max(radii)
    crop_radius = float(max_standoff + float(camera.max_depth_m) + 4.0)
    crop_radius_sq = np.float32(crop_radius * crop_radius)

    # A per-hole binary mask over the concatenated unknown array.
    full_hole_mask = np.zeros(total_unk, dtype=bool)

    best_per_hole: List[ViewpointCandidate] = []
    for record in records:
        centroid = record["centroid"]
        if blacklist_points.shape[0] > 0:
            deltas = blacklist_points - centroid.reshape(1, 3)
            distances = np.sqrt(np.einsum("ij,ij->i", deltas, deltas))
            if float(np.min(distances)) <= blacklist_radius:
                continue

        # Anti-backtracking: suppress regions already swept repeatedly.
        nearby_visits = 0
        if visited_reg_pts.shape[0] > 0 and visited_reg_r > 0.0:
            dxy = visited_reg_pts[:, :2] - centroid[:2].reshape(1, 2)
            dist_xy = np.sqrt(np.einsum("ij,ij->i", dxy, dxy))
            nearby_visits = int(np.count_nonzero(dist_xy <= visited_reg_r))
            if nearby_visits >= max_revisits:
                continue
        revisit_decay = 1.0 / (1.0 + 2.5 * float(nearby_visits))

        hx, hy, hz = (float(centroid[0]), float(centroid[1]), float(centroid[2]))
        if not all(math.isfinite(value) for value in (hx, hy, hz)):
            continue

        full_hole_mask[:] = False
        start = int(record["sample_start"])
        end = int(record["sample_end"])
        if end <= start:
            continue
        full_hole_mask[start:end] = True

        # Pre-crop unknown cells to the neighborhood of this hole once.
        udx = global_unk_xyz[:, 0] - np.float32(hx)
        udy = global_unk_xyz[:, 1] - np.float32(hy)
        local_sel = (udx * udx + udy * udy) <= crop_radius_sq
        local_sel[start:end] = True
        local_unk_xyz = global_unk_xyz[local_sel]
        local_unk_weights = global_unk_weights[local_sel]
        local_hole_mask = full_hole_mask[local_sel]

        layer_lower = record["layer"].strip().lower()
        roof_min_z = None
        if layer_lower == "roof":
            bbox_top = float(record["bbox_max"][2])
            roof_min_z = min(float(config.max_z_m), bbox_top + 2.5)
        required_clearance = float(config.safety_clearance_m)
        if layer_lower == "facade":
            required_clearance += min(
                float(config.facade_clearance_bonus_m),
                0.5 * max(0.0, float(config.safety_clearance_m)),
            )
        overhead_margin = float(config.overhead_clearance_m)

        best_candidate: Optional[ViewpointCandidate] = None
        best_key: Optional[Tuple[float, int, int, float]] = None

        for yaw_index in range(yaw_samples):
            yaw = (2.0 * math.pi * float(yaw_index)) / float(yaw_samples)
            cos_yaw = math.cos(yaw)
            sin_yaw = math.sin(yaw)

            for radius in radii:
                px = hx - radius * cos_yaw
                py = hy - radius * sin_yaw
                pz = hz + radius * tan_pitch

                if roof_min_z is not None:
                    pz = max(pz, roof_min_z)
                pz = min(max(pz, float(config.min_z_m)), float(config.max_z_m))

                if not all(math.isfinite(value) for value in (px, py, pz)):
                    continue
                if config.roi_xy is not None and not _point_in_roi(
                    px, py, config.roi_xy
                ):
                    continue

                # Avoid hovering beside or barely above tall building parapets/rooftops.
                local_top_z = occ_index.local_max_z((px, py), required_clearance)
                if local_top_z is not None and local_top_z >= 3.0:
                    min_safe_over_z = local_top_z + overhead_margin
                    if pz < min_safe_over_z:
                        if min_safe_over_z <= float(config.max_z_m):
                            pz = min_safe_over_z
                        else:
                            continue

                viewpoint_xyz = np.array([px, py, pz], dtype=np.float64)
                # Avoid hovering at the exact same previously visited viewpoint.
                if visited_vp_pts.shape[0] > 0 and visited_vp_r > 0.0:
                    dvp = visited_vp_pts - viewpoint_xyz.reshape(1, 3)
                    if float(np.min(np.einsum("ij,ij->i", dvp, dvp))) <= visited_vp_r * visited_vp_r:
                        continue

                clearance = float(
                    occ_index.min_clearance(
                        viewpoint_xyz, required_clearance
                    )
                )
                if clearance < required_clearance:
                    continue

                gain, visible_hole_cells, visible_total = estimate_visible_gain(
                    viewpoint_xyz,
                    yaw,
                    zbuf_occ_index,
                    local_unk_xyz,
                    local_unk_weights,
                    local_hole_mask,
                    camera,
                    config,
                )
                if visible_hole_cells <= 0:
                    continue

                dx = px - float(uav_xyz[0])
                dy = py - float(uav_xyz[1])
                dz = pz - uav_z
                cost = math.hypot(dx, dy) + float(
                    config.altitude_penalty_weight
                ) * abs(dz)
                # Penalize cross-building descent goals where a tall structure sits
                # between the current UAV position and a lower target altitude.
                corridor_peak = occ_index.corridor_max_z(uav_xyz, viewpoint_xyz)
                if corridor_peak is not None and corridor_peak > min(uav_z, pz) - 0.5:
                    if pz < corridor_peak + overhead_margin:
                        cost += 25.0 + 2.0 * max(0.0, corridor_peak + overhead_margin - pz)
                distance_3d = math.sqrt(dx * dx + dy * dy + dz * dz)
                utility = (float(gain) * revisit_decay) / max(float(cost), min_cost_floor)

                candidate = ViewpointCandidate(
                    candidate_id="tmp_%03d" % (len(best_per_hole) + 1),
                    source_hole_id=record["hole_id"],
                    layer=record["layer"],
                    hole_centroid=(hx, hy, hz),
                    unknown_voxels=int(record["unknown_voxels"]),
                    context_classes=list(record["context_classes"]),
                    viewpoint=(float(px), float(py), float(pz), float(yaw)),
                    expected_gain=int(gain),
                    visible_hole_cells=int(visible_hole_cells),
                    visible_total_unk_cells=int(visible_total),
                    cost_m=float(cost),
                    distance_3d_m=float(distance_3d),
                    utility=float(utility),
                    clearance_m=float(clearance),
                )

                key = (
                    float(utility),
                    int(gain),
                    int(visible_hole_cells),
                    -float(cost),
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best_candidate = candidate

        if best_candidate is None:
            continue
        if best_candidate.expected_gain < int(config.min_expected_gain):
            continue
        best_per_hole.append(best_candidate)

    if not best_per_hole:
        return []

    # Highest utility first; deterministic tie-breakers keep replans stable.
    best_per_hole.sort(
        key=lambda candidate: (
            -float(candidate.utility),
            -int(candidate.expected_gain),
            float(candidate.cost_m),
            str(candidate.source_hole_id),
        )
    )
    top_k = int(config.top_k)
    min_sep = max(0.0, float(config.min_viewpoint_separation_m))
    gain_slots = min(int(config.global_gain_slots), max(0, top_k // 2))
    utility_slots = max(1, top_k - gain_slots)

    def _is_well_separated(cand: ViewpointCandidate, chosen: Sequence[ViewpointCandidate]) -> bool:
        if min_sep <= 0.0:
            return True
        vp = cand.viewpoint
        hc = cand.hole_centroid
        for other in chosen:
            dv = math.sqrt(
                (vp[0] - other.viewpoint[0]) ** 2
                + (vp[1] - other.viewpoint[1]) ** 2
                + (vp[2] - other.viewpoint[2]) ** 2
            )
            dh = math.hypot(hc[0] - other.hole_centroid[0], hc[1] - other.hole_centroid[1])
            if dv < min_sep or (cand.layer == other.layer and dh < min_sep):
                return False
        return True

    selected: List[ViewpointCandidate] = []
    used_sources = set()
    # Pass 1: top utility candidates with spatial diversity.
    for cand in best_per_hole:
        if len(selected) >= utility_slots:
            break
        if _is_well_separated(cand, selected):
            selected.append(cand)
            used_sources.add(cand.source_hole_id)

    # Pass 2: reserve a few slots for highest-gain regions across the map
    # so the VLM/LLM sees major distant unknown clusters too.
    if len(selected) < top_k and gain_slots > 0:
        by_gain = sorted(
            best_per_hole,
            key=lambda c: (-int(c.expected_gain), -float(c.utility), str(c.source_hole_id)),
        )
        for cand in by_gain:
            if len(selected) >= top_k:
                break
            if cand.source_hole_id in used_sources:
                continue
            if _is_well_separated(cand, selected):
                selected.append(cand)
                used_sources.add(cand.source_hole_id)

    # Pass 3: fill any remaining slots by utility if space permits.
    for cand in best_per_hole:
        if len(selected) >= top_k:
            break
        if cand.source_hole_id in used_sources:
            continue
        selected.append(cand)
        used_sources.add(cand.source_hole_id)

    # Order final Top-K spatially (west-to-east strips, north-to-south) so
    # H01..H{K} reflect map layout without implicit utility-rank bias.
    selected.sort(
        key=lambda candidate: (
            int(math.floor(float(candidate.hole_centroid[0]) / 20.0)),
            -float(candidate.hole_centroid[1]),
            float(candidate.hole_centroid[0]),
            str(candidate.source_hole_id),
        )
    )
    return [
        replace(candidate, candidate_id="H%02d" % (index + 1))
        for index, candidate in enumerate(selected)
    ]


# ---------------------------------------------------------------------------
# Deterministic greedy fallback
# ---------------------------------------------------------------------------


def select_greedy_plan(
    candidates: Sequence[ViewpointCandidate],
    max_plan_length: int = 3,
) -> Dict[str, Any]:
    """Select a short plan with a deterministic utility/distance greedy rule.

    The first viewpoint has the highest utility.  Each subsequent viewpoint
    maximizes ``expected_gain / max(distance_from_previous, 5.0)``.  The plan
    contains candidate IDs and is directly JSON-serializable.
    """

    candidate_list = list(candidates)
    if not candidate_list:
        return {
            "plan": [],
            "skip": [],
            "done": True,
            "reason": "greedy_utility",
        }

    limit = max(0, int(max_plan_length))
    if limit == 0:
        return {
            "plan": [],
            "skip": [],
            "done": False,
            "reason": "greedy_utility",
        }

    remaining = list(candidate_list)
    first = min(
        remaining,
        key=lambda candidate: (
            -float(candidate.utility),
            -int(candidate.expected_gain),
            float(candidate.cost_m),
            str(candidate.candidate_id),
        ),
    )
    selected = [first]
    remaining.remove(first)

    while remaining and len(selected) < limit:
        previous = selected[-1]
        prev_xyz = np.asarray(previous.viewpoint[:3], dtype=np.float64)

        def next_key(candidate: ViewpointCandidate) -> Tuple[float, float, str]:
            current_xyz = np.asarray(candidate.viewpoint[:3], dtype=np.float64)
            distance = float(np.linalg.norm(current_xyz - prev_xyz))
            score = float(candidate.expected_gain) / max(distance, 5.0)
            return (
                -score,
                -float(candidate.utility),
                str(candidate.candidate_id),
            )

        chosen = min(remaining, key=next_key)
        selected.append(chosen)
        remaining.remove(chosen)

    return {
        "plan": [str(candidate.candidate_id) for candidate in selected],
        "skip": [],
        "done": False,
        "reason": "greedy_utility",
    }


__all__ = [
    "CameraModel",
    "ViewpointPlannerConfig",
    "ViewpointCandidate",
    "OccupancyIndex",
    "estimate_visible_gain",
    "plan_viewpoint_candidates",
    "select_greedy_plan",
]


if __name__ == "__main__":
    # Importable module: no side effects on import.
    pass