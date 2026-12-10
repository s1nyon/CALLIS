"""3D semantic voxels -> 2.5D traversability costmap for the low-alt UGV.

This module is deliberately dependency-light: Python, NumPy and Pillow only.
It has no ROS (``rospy``) or SciPy dependency and can be reused by offline
benchmarks as well as by the live ``callis_ugv_nav`` node.

Semantic class ids follow
``callis_road_segmentation/config/semantic_classes_v1.json``:

* 0 = Unknown
* 1 = Road
* 2 = Building
* 3 = Vegetation
* 4 = Grass
* 5 = Sidewalk
* 6 = Terrain
* 7 = Vehicle
* 8 = Other

Grid convention
---------------
``origin_x`` / ``origin_y`` are the world coordinates of the lower-left
corner of cell ``(0, 0)``.  A cell index is obtained with ``floor`` and the
world position returned by :meth:`TraversabilityGrid.grid_to_world` is the
cell centre.  This is the usual ROS costmap convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# Semantic / rendering constants
# ---------------------------------------------------------------------------

#: Default costs.  They intentionally mirror ``config/ugv_nav.yaml``.
DEFAULT_SEMANTIC_COSTS: Dict[int, int] = {
    0: 55,    # Unknown
    1: 1,     # Road
    2: 100,   # Building
    3: 100,   # Vegetation
    4: 38,    # Grass
    5: 14,    # Sidewalk
    6: 28,    # Terrain
    7: 100,   # Vehicle (static)
    8: 85,    # Other observed object
}

# Classes which count as non-drivable clutter in the robot clearance layer.
# Ground-like classes (1/4/5/6) are excluded; Unknown (0) geometry inside the
# clearance height band is still treated as a physical obstacle for safety.
_CLEARANCE_CLASSES = np.asarray((0, 2, 3, 7, 8), dtype=np.uint8)

# Ground classes are voted separately so an overhanging tree/building cannot
# become the "ground" class of the cell below it.
_GROUND_CLASS_PRIORITY = (1, 5, 6, 4, 8, 0)

# Any observed class beats Unknown on a tie; otherwise lower id wins a tie.
_ALL_CLASS_PRIORITY = (1, 2, 3, 4, 5, 6, 7, 8, 0)

_GROUND_QUANTILE = 0.20
_MAX_REPULSION_COST = 60.0
_SQRT2 = float(math.sqrt(2.0))

# Colours sampled from semantic_classes_v1.json; Unknown is slightly darkened
# by the renderer to separate unobserved space from a semantic "Other" label.
_SEMANTIC_COLORS = np.asarray(
    (
        (100, 116, 139),  # 0 Unknown
        (59, 130, 246),   # 1 Road
        (233, 162, 59),   # 2 Building
        (22, 134, 93),    # 3 Vegetation
        (139, 203, 119),  # 4 Grass
        (167, 139, 250),  # 5 Sidewalk
        (164, 131, 101),  # 6 Terrain
        (239, 100, 97),   # 7 Vehicle
        (203, 213, 225),  # 8 Other
    ),
    dtype=np.uint8,
)

__all__ = [
    "DEFAULT_SEMANTIC_COSTS",
    "TraversabilityConfig",
    "TraversabilityGrid",
    "chamfer_distance_m",
    "build_traversability_grid",
    "render_costmap_rgb",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class TraversabilityConfig:
    """Tunable parameters for the 2.5D semantic traversability layer."""

    resolution_m: float = 0.20
    padding_m: float = 4.0
    ground_min_z_m: float = -1.0
    ground_max_z_m: float = 0.65
    clearance_min_z_m: float = 0.25
    clearance_max_z_m: float = 1.80
    hard_class_min_rel_z_m: float = -0.35
    clearance_include_unknown: bool = True
    obstacle_min_voxels: int = 2
    max_slope_deg: float = 22.0
    max_step_m: float = 0.30
    robot_radius_m: float = 0.55
    inflation_radius_m: float = 1.10
    unknown_cost: int = 55
    allow_unknown: bool = True
    semantic_costs: Dict[int, int] = field(
        default_factory=lambda: dict(DEFAULT_SEMANTIC_COSTS)
    )
    lethal_classes: Tuple[int, ...] = (2, 3, 7)

    def __post_init__(self) -> None:
        self.resolution_m = float(self.resolution_m)
        self.padding_m = float(self.padding_m)
        self.ground_min_z_m = float(self.ground_min_z_m)
        self.ground_max_z_m = float(self.ground_max_z_m)
        self.clearance_min_z_m = float(self.clearance_min_z_m)
        self.clearance_max_z_m = float(self.clearance_max_z_m)
        self.obstacle_min_voxels = int(self.obstacle_min_voxels)
        self.max_slope_deg = float(self.max_slope_deg)
        self.max_step_m = float(self.max_step_m)
        self.robot_radius_m = float(self.robot_radius_m)
        self.inflation_radius_m = float(self.inflation_radius_m)
        self.unknown_cost = int(np.clip(int(self.unknown_cost), 0, 100))
        self.allow_unknown = bool(self.allow_unknown)
        self.semantic_costs = {
            int(key): int(value) for key, value in dict(self.semantic_costs).items()
        }
        self.lethal_classes = tuple(
            sorted({int(class_id) for class_id in self.lethal_classes})
        )

        if not np.isfinite(self.resolution_m) or self.resolution_m <= 0.0:
            raise ValueError("resolution_m must be finite and > 0")
        if not np.isfinite(self.padding_m) or self.padding_m < 0.0:
            raise ValueError("padding_m must be finite and >= 0")
        if self.ground_min_z_m > self.ground_max_z_m:
            raise ValueError("ground_min_z_m must be <= ground_max_z_m")
        if self.clearance_min_z_m > self.clearance_max_z_m:
            raise ValueError("clearance_min_z_m must be <= clearance_max_z_m")
        if self.obstacle_min_voxels < 1:
            raise ValueError("obstacle_min_voxels must be >= 1")
        if not (0.0 <= self.max_slope_deg <= 90.0):
            raise ValueError("max_slope_deg must be in [0, 90]")
        if self.max_step_m < 0.0:
            raise ValueError("max_step_m must be >= 0")
        if self.robot_radius_m < 0.0 or self.inflation_radius_m < 0.0:
            raise ValueError("robot_radius_m and inflation_radius_m must be >= 0")
        for class_id, cost in self.semantic_costs.items():
            if class_id < 0 or class_id > 8:
                raise ValueError("semantic_costs keys must be semantic ids in [0, 8]")
            if cost < 0 or cost > 100:
                raise ValueError("semantic_costs values must be in [0, 100]")
        for class_id in self.lethal_classes:
            if class_id < 0 or class_id > 8:
                raise ValueError("lethal_classes must contain ids in [0, 8]")

    def semantic_cost(self, class_id: int) -> int:
        """Return the configured cost for ``class_id`` with a safe fallback."""

        class_id = int(class_id)
        if class_id in self.semantic_costs:
            return int(self.semantic_costs[class_id])
        return int(DEFAULT_SEMANTIC_COSTS.get(class_id, 100))

    @classmethod
    def from_dict(cls, data: dict) -> "TraversabilityConfig":
        """Build a config from a YAML/JSON-style dictionary.

        Unknown keys are ignored, so the complete ``traversability`` section of
        ``ugv_nav.yaml`` (or a superset) can be passed directly.  String keys in
        ``semantic_costs`` are accepted as well.
        """

        if not isinstance(data, dict):
            raise TypeError("TraversabilityConfig.from_dict expects a dict")
        valid_names = {item.name for item in fields(cls)}
        kwargs = {}
        for key, value in data.items():
            if key not in valid_names:
                continue
            if key == "semantic_costs":
                if value is not None:
                    kwargs[key] = {
                        int(k): int(v) for k, v in dict(value).items()
                    }
            elif key == "lethal_classes":
                if value is not None:
                    kwargs[key] = tuple(int(v) for v in value)
            elif value is not None:
                kwargs[key] = value
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Grid container
# ---------------------------------------------------------------------------


@dataclass
class TraversabilityGrid:
    """A 2.5D costmap and its per-cell semantic/geometric diagnostics."""

    origin_x: float
    origin_y: float
    resolution_m: float
    width: int
    height: int

    #: int16 [H, W], 0..100.  100 is a hard obstacle; -1 means unobserved and
    #: is only produced when ``allow_unknown=False``.
    cost: np.ndarray
    #: uint8 [H, W], semantic class in [0, 8].
    semantic_id: np.ndarray
    #: float32 [H, W], local ground elevation; NaN where no ground was seen.
    ground_z: np.ndarray
    #: float32 [H, W], maximum neighbour gradient in degrees.
    slope_deg: np.ndarray
    #: bool [H, W], hard/collision and robot-radius inflated cells.
    lethal_mask: np.ndarray
    #: bool [H, W], hard cells before robot-radius inflation.
    raw_obstacle_mask: np.ndarray
    #: bool [H, W], semantic Unknown or no ground observation.
    unknown_mask: np.ndarray
    #: float32 [H, W], chamfer distance to the nearest raw obstacle in metres.
    dist_to_obstacle_m: np.ndarray

    # Optional metadata used by the renderer to reproduce the inflation fade.
    robot_radius_m: float = 0.55
    inflation_radius_m: float = 1.10

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert a world XY position to integer cell indices (floor)."""

        gx = int(math.floor((float(x) - float(self.origin_x)) / self.resolution_m))
        gy = int(math.floor((float(y) - float(self.origin_y)) / self.resolution_m))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Return the world XY centre of cell ``(gx, gy)``."""

        x = self.origin_x + (float(gx) + 0.5) * self.resolution_m
        y = self.origin_y + (float(gy) + 0.5) * self.resolution_m
        return x, y

    def in_bounds(self, gx: int, gy: int) -> bool:
        """Whether integer cell indices lie inside the grid."""

        return bool(0 <= gx < self.width and 0 <= gy < self.height)

    @property
    def origin_xy(self) -> Tuple[float, float]:
        """Canonical ``(origin_x, origin_y)`` world origin tuple."""

        return (float(self.origin_x), float(self.origin_y))

    @property
    def labels(self) -> np.ndarray:
        """Read-only alias for ``semantic_id`` (canonical uint8 [H, W])."""

        return self.semantic_id

    @property
    def semantic_labels(self) -> np.ndarray:
        """Read-only alias for ``semantic_id`` (canonical uint8 [H, W])."""

        return self.semantic_id

    @property
    def traversable(self) -> np.ndarray:
        """Boolean [H, W] mask of non-lethal cells."""

        return np.ascontiguousarray(~np.asarray(self.lethal_mask, dtype=bool))

    @property
    def unknown(self) -> np.ndarray:
        """Read-only alias for ``unknown_mask`` (canonical bool [H, W])."""

        return self.unknown_mask

    @classmethod
    def from_semantic_points(
        cls,
        xyz: np.ndarray,
        labels: np.ndarray,
        config: Optional["TraversabilityConfig"] = None,
        **kwargs,
    ) -> "TraversabilityGrid":
        """Build a ``TraversabilityGrid`` directly from semantic 3-D points."""

        cfg = TraversabilityConfig() if config is None else config
        return build_traversability_grid(xyz, labels, cfg, **kwargs)


# ---------------------------------------------------------------------------
# Chamfer distance transform
# ---------------------------------------------------------------------------


def chamfer_distance_m(
    obstacle_mask: np.ndarray, resolution_m: float
) -> np.ndarray:
    """Two-pass 3x3 chamfer distance transform in metres.

    Orthogonal neighbours cost ``1 * resolution_m`` and diagonal neighbours
    cost ``sqrt(2) * resolution_m``.  The implementation is pure NumPy: the
    vertical scan uses one loop over rows, but every row operation (including
    the 1-D left/right distance transform) is vectorised.  No SciPy is used.

    Parameters
    ----------
    obstacle_mask:
        Boolean array of shape ``[H, W]``.  ``True`` marks a zero-distance
        obstacle cell.
    resolution_m:
        Metric size of one cell.

    Returns
    -------
    numpy.ndarray
        ``float32 [H, W]`` distances.  If the mask contains no obstacle the
        result is ``inf`` everywhere (there is no finite nearest obstacle).
    """

    mask = np.asarray(obstacle_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("obstacle_mask must be a 2-D array")
    res = float(resolution_m)
    if not np.isfinite(res) or res <= 0.0:
        raise ValueError("resolution_m must be finite and > 0")

    height, width = mask.shape
    if height == 0 or width == 0:
        return np.zeros((height, width), dtype=np.float32)

    # float32 keeps a multi-million-cell map compact; the accumulated error of
    # a 3x3 chamfer pass is far below the semantic costmap's resolution.
    dist = np.where(mask, 0.0, np.inf).astype(np.float32)
    cols = np.arange(width, dtype=np.float32)
    sqrt2 = np.float32(_SQRT2)

    # Forward pass: top-left, top, top-right, then a left-to-right 1-D scan.
    for y in range(height):
        row = dist[y]
        if y > 0:
            prev = dist[y - 1]
            np.minimum(row[1:], prev[:-1] + sqrt2, out=row[1:])
            np.minimum(row, prev + np.float32(1.0), out=row)
            np.minimum(row[:-1], prev[1:] + sqrt2, out=row[:-1])
        # d[j] = min(seed[j], d[j-1] + 1)
        #      = j + min_{k <= j}(seed[k] - k)
        row[:] = cols + np.minimum.accumulate(row - cols)

    # Backward pass: bottom-left, bottom, bottom-right, then right-to-left scan.
    for y in range(height - 1, -1, -1):
        row = dist[y]
        if y + 1 < height:
            nxt = dist[y + 1]
            np.minimum(row[1:], nxt[:-1] + sqrt2, out=row[1:])
            np.minimum(row, nxt + np.float32(1.0), out=row)
            np.minimum(row[:-1], nxt[1:] + sqrt2, out=row[:-1])
        # d[j] = min(seed[j], d[j+1] + 1)
        #      = -j + min_{k >= j}(seed[k] + k)
        row[:] = np.minimum.accumulate((row + cols)[::-1])[::-1] - cols

    return (dist * np.float32(res)).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Build helpers
# ---------------------------------------------------------------------------


def _extract_bounds(bounds) -> Optional[Tuple[float, float, float, float]]:
    """Normalise bounds to ``(min_x, min_y, max_x, max_y)``."""

    if bounds is None:
        return None
    if isinstance(bounds, dict):
        try:
            min_x = bounds.get("min_x", bounds.get("x_min"))
            min_y = bounds.get("min_y", bounds.get("y_min"))
            max_x = bounds.get("max_x", bounds.get("x_max"))
            max_y = bounds.get("max_y", bounds.get("y_max"))
        except AttributeError as exc:  # pragma: no cover - defensive
            raise ValueError("invalid bounds dictionary") from exc
        if None in (min_x, min_y, max_x, max_y):
            raise ValueError("bounds dict needs min_x/min_y/max_x/max_y")
        result = (float(min_x), float(min_y), float(max_x), float(max_y))
    else:
        arr = np.asarray(bounds, dtype=np.float64)
        if arr.shape == (2, 2):
            result = (
                float(arr[0, 0]),
                float(arr[0, 1]),
                float(arr[1, 0]),
                float(arr[1, 1]),
            )
        elif arr.size == 4:
            flat = arr.reshape(-1)
            result = (
                float(flat[0]),
                float(flat[1]),
                float(flat[2]),
                float(flat[3]),
            )
        else:
            raise ValueError(
                "bounds must be (min_x, min_y, max_x, max_y) or "
                "((min_x, min_y), (max_x, max_y))"
            )

    if not np.all(np.isfinite(result)):
        raise ValueError("bounds must be finite")
    if result[2] < result[0] or result[3] < result[1]:
        raise ValueError("bounds max values must be >= min values")
    return result


def _dominant_semantic(
    cell_ids: np.ndarray,
    labels: np.ndarray,
    n_cells: int,
    priority: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorised per-cell majority vote.

    ``priority`` also defines tie-breaking: earlier classes win equal counts.
    Returns ``(class_id, winning_count)`` arrays of length ``n_cells``.
    """

    best = np.zeros(n_cells, dtype=np.uint8)
    best_count = np.zeros(n_cells, dtype=np.int32)
    for class_id in priority:
        selected = labels == class_id
        if not np.any(selected):
            continue
        counts = np.bincount(cell_ids[selected], minlength=n_cells)
        take = counts > best_count
        if np.any(take):
            best[take] = np.uint8(class_id)
            best_count[take] = counts[take].astype(np.int32)
    return best, best_count


def _ground_quantile(
    cell_ids: np.ndarray,
    z_values: np.ndarray,
    n_cells: int,
    quantile: float,
) -> np.ndarray:
    """Per-cell lower quantile of ``z_values`` without a point-wise loop."""

    result = np.full(n_cells, np.nan, dtype=np.float32)
    if cell_ids.size == 0:
        return result

    counts = np.bincount(cell_ids, minlength=n_cells).astype(np.int64)
    nonempty = np.flatnonzero(counts)
    if nonempty.size == 0:
        return result

    # Primary key is the cell id; secondary key is z, giving sorted z runs.
    order = np.lexsort((z_values, cell_ids))
    sorted_z = z_values[order].astype(np.float32, copy=False)
    ends = np.cumsum(counts)
    starts = ends - counts
    ranks = ((counts[nonempty] - 1) * float(quantile)).astype(np.int64)
    values = sorted_z[starts[nonempty] + ranks]
    result[nonempty] = values
    return result


def _smooth_ground_z(ground_z: np.ndarray) -> np.ndarray:
    """3x3 NaN-aware box filter matching the ~0.6 m UGV wheelbase scale."""

    height, width = ground_z.shape
    valid = np.isfinite(ground_z)
    vals = np.where(valid, ground_z, np.float32(0.0)).astype(np.float32)
    counts = valid.astype(np.float32)

    acc_val = np.zeros_like(vals)
    acc_cnt = np.zeros_like(counts)
    for dy in (-1, 0, 1):
        ya = slice(max(0, -dy), height - max(0, dy))
        yb = slice(max(0, dy), height - max(0, -dy))
        for dx in (-1, 0, 1):
            xa = slice(max(0, -dx), width - max(0, dx))
            xb = slice(max(0, dx), width - max(0, -dx))
            acc_val[yb, xb] += vals[ya, xa]
            acc_cnt[yb, xb] += counts[ya, xa]

    out = np.full_like(vals, np.nan, dtype=np.float32)
    ok = valid & (acc_cnt > 0.0)
    out[ok] = acc_val[ok] / acc_cnt[ok]
    return out


def _slope_and_step(
    ground_z: np.ndarray,
    resolution_m: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute max 8-neighbour step (1-cell) and robot-scale slope (degrees).

    A 1-cell finite difference on a 0.20 m grid turns a single 0.08 m voxel
    quantization step into atan(0.08/0.20) = 21.8 deg (falsely triggering a
    22 deg slope gate across flat roads).  Measuring slope over a robot-scale
    baseline (~0.60 m, matching Husky's 0.67 m wheelbase) suppresses voxel
    quantization while still catching genuine >22 deg ramps and embankments,
    and 1-cell ``step_m`` continues to catch abrupt curbs (>0.30 m).
    """

    smooth_z = _smooth_ground_z(ground_z)
    height, width = smooth_z.shape
    step_m = np.zeros((height, width), dtype=np.float32)

    # Four unique neighbour offsets cover all eight 1-cell neighbours for step check.
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        if dx >= 0:
            xa, xb = slice(0, width - dx), slice(dx, width)
        else:
            xa, xb = slice(-dx, width), slice(0, width + dx)
        if dy >= 0:
            ya, yb = slice(0, height - dy), slice(dy, height)
        else:
            ya, yb = slice(-dy, height), slice(0, height + dy)

        za = smooth_z[ya, xa]
        zb = smooth_z[yb, xb]
        diff = np.abs(za - zb)
        finite = np.isfinite(diff)
        diff = np.where(finite, diff, np.float32(0.0)).astype(
            np.float32, copy=False
        )
        step_m[ya, xa] = np.maximum(step_m[ya, xa], diff)
        step_m[yb, xb] = np.maximum(step_m[yb, xb], diff)

    # Robot-scale slope over baseline ~0.60 m (3 cells @ 0.20 m), falling back
    # gracefully to 1 cell on tiny synthetic test grids.
    k = max(1, int(round(0.60 / max(float(resolution_m), 1e-3))))
    if k >= min(height, width):
        k = 1
    slope_z = _smooth_ground_z(smooth_z) if k > 1 else smooth_z
    max_gradient = np.zeros((height, width), dtype=np.float32)
    for dx, dy in ((k, 0), (0, k), (k, k), (k, -k)):
        if abs(dx) >= width or abs(dy) >= height:
            continue
        if dx >= 0:
            xa, xb = slice(0, width - dx), slice(dx, width)
        else:
            xa, xb = slice(-dx, width), slice(0, width + dx)
        if dy >= 0:
            ya, yb = slice(0, height - dy), slice(dy, height)
        else:
            ya, yb = slice(-dy, height), slice(0, height + dy)

        za = slope_z[ya, xa]
        zb = slope_z[yb, xb]
        diff = np.abs(za - zb)
        finite = np.isfinite(diff)
        diff = np.where(finite, diff, np.float32(0.0)).astype(
            np.float32, copy=False
        )
        horizontal = np.float32(resolution_m * math.hypot(dx, dy))
        gradient = diff / horizontal
        max_gradient[ya, xa] = np.maximum(max_gradient[ya, xa], gradient)
        max_gradient[yb, xb] = np.maximum(max_gradient[yb, xb], gradient)

    slope_deg = np.degrees(np.arctan(max_gradient)).astype(
        np.float32, copy=False
    )
    return slope_deg, step_m.astype(np.float32, copy=False)


def _pose_xy_yaw(pose) -> Optional[Tuple[float, float, float]]:
    """Best-effort conversion of a pose-like object to ``(x, y, yaw)``."""

    if pose is None:
        return None

    x = y = yaw = None
    if isinstance(pose, dict):
        x, y = pose.get("x"), pose.get("y")
        yaw = pose.get("yaw", pose.get("theta", pose.get("heading", 0.0)))
        if x is None or y is None:
            position = pose.get("position")
            if position is not None:
                arr = np.asarray(position, dtype=np.float64).reshape(-1)
                if arr.size >= 2:
                    x, y = float(arr[0]), float(arr[1])
                    if arr.size >= 3:
                        yaw = float(arr[2])
    elif hasattr(pose, "x") and hasattr(pose, "y"):
        x, y = pose.x, pose.y
        yaw = getattr(pose, "yaw", getattr(pose, "theta", 0.0))
    elif hasattr(pose, "position"):
        position = np.asarray(pose.position, dtype=np.float64).reshape(-1)
        if position.size >= 2:
            x, y = float(position[0]), float(position[1])
            if position.size >= 3:
                yaw = float(position[2])
    else:
        arr = np.asarray(pose, dtype=np.float64).reshape(-1)
        if arr.size >= 2:
            x, y = float(arr[0]), float(arr[1])
            if arr.size >= 3:
                yaw = float(arr[2])

    if x is None or y is None:
        return None
    try:
        x, y = float(x), float(y)
        yaw = 0.0 if yaw is None else float(yaw)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(yaw)):
        return None
    return x, y, yaw


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def build_traversability_grid(
    xyz: np.ndarray,
    labels: np.ndarray,
    config: TraversabilityConfig,
    bounds=None,
    dynamic_obstacles_xy=None,
) -> TraversabilityGrid:
    """Project labelled 3D semantic points into a 2.5D traversability grid.

    Parameters
    ----------
    xyz:
        ``float [N, 3]`` points in the map/world frame.
    labels:
        ``int [N]`` semantic ids in ``[0, 8]``.  Values outside the range are
        treated as Unknown.
    config:
        :class:`TraversabilityConfig`.
    bounds:
        Optional explicit ``(min_x, min_y, max_x, max_y)`` or
        ``((min_x, min_y), (max_x, max_y))``.  ``padding_m`` is added to the
        requested extents.  If omitted, extents are inferred from ``xyz`` and
        the dynamic obstacle points.
    dynamic_obstacles_xy:
        Optional ``[M, 2]`` local 2D LiDAR obstacle points.  They are merged
        into the raw obstacle mask (and therefore into chamfer inflation).

    Notes
    -----
    The projection is vectorised with ``bincount``/``minimum.at``/
    ``maximum.at``; no Python loop iterates over individual points.

    Ground elevation per cell is a low (20th percentile) quantile of the
    points in the configured ground z band.  A cell's semantic label is the
    majority of its ground classes (1/5/6/4/8/0); if it has no usable ground
    class, the overall majority is used as a visual fallback.
    """

    if not isinstance(config, TraversabilityConfig):
        raise TypeError("config must be a TraversabilityConfig")

    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("xyz must have shape [N, 3]")

    label_array = np.asarray(labels)
    if label_array.ndim > 1:
        label_array = label_array.reshape(-1)
    if label_array.size != points.shape[0]:
        raise ValueError("labels length must match xyz length")

    finite_points = np.isfinite(points[:, :3]).all(axis=1)
    points = points[finite_points, :3]
    label_array = label_array[finite_points]
    if np.issubdtype(label_array.dtype, np.integer):
        integer_labels = label_array.astype(np.int64, copy=False)
    else:
        integer_labels = np.nan_to_num(
            label_array.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.int64)
    integer_labels = np.where(
        (integer_labels >= 0) & (integer_labels <= 8), integer_labels, 0
    ).astype(np.uint8)

    if dynamic_obstacles_xy is None:
        dynamic_xy = np.empty((0, 2), dtype=np.float64)
    else:
        dynamic_xy = np.asarray(dynamic_obstacles_xy, dtype=np.float64)
        if dynamic_xy.size == 0:
            dynamic_xy = np.empty((0, 2), dtype=np.float64)
        else:
            if dynamic_xy.ndim != 2 or dynamic_xy.shape[1] < 2:
                raise ValueError("dynamic_obstacles_xy must have shape [M, 2]")
            dynamic_xy = dynamic_xy[:, :2]
            dynamic_xy = dynamic_xy[np.isfinite(dynamic_xy).all(axis=1)]

    explicit_bounds = _extract_bounds(bounds)
    if explicit_bounds is not None:
        min_x, min_y, max_x, max_y = explicit_bounds
    else:
        xs = []
        ys = []
        if points.shape[0]:
            xs.append(points[:, 0])
            ys.append(points[:, 1])
        if dynamic_xy.shape[0]:
            xs.append(dynamic_xy[:, 0])
            ys.append(dynamic_xy[:, 1])
        if not xs:
            raise ValueError(
                "cannot infer map bounds from empty input; pass bounds explicitly"
            )
        all_x = np.concatenate(xs)
        all_y = np.concatenate(ys)
        min_x, max_x = float(np.min(all_x)), float(np.max(all_x))
        min_y, max_y = float(np.min(all_y)), float(np.max(all_y))

    pad = float(config.padding_m)
    min_x -= pad
    min_y -= pad
    max_x += pad
    max_y += pad

    span_x = max(0.0, max_x - min_x)
    span_y = max(0.0, max_y - min_y)
    width = max(1, int(math.floor(span_x / config.resolution_m)) + 1)
    height = max(1, int(math.floor(span_y / config.resolution_m)) + 1)
    n_cells = width * height
    resolution = float(config.resolution_m)

    def _project(x_values: np.ndarray, y_values: np.ndarray):
        gx = np.floor((x_values - min_x) / resolution).astype(np.int64)
        gy = np.floor((y_values - min_y) / resolution).astype(np.int64)
        inside = (gx >= 0) & (gx < width) & (gy >= 0) & (gy < height)
        return gx[inside], gy[inside], inside

    gx, gy, inside = _project(points[:, 0], points[:, 1])
    cells = gy * width + gx
    point_labels = integer_labels[inside]
    point_z = points[inside, 2].astype(np.float32, copy=False)

    if dynamic_xy.shape[0]:
        dgx, dgy, dyn_inside = _project(dynamic_xy[:, 0], dynamic_xy[:, 1])
        dynamic_cells = dgy[dyn_inside] * width + dgx[dyn_inside]
        dynamic_mask = np.zeros(n_cells, dtype=bool)
        dynamic_mask[dynamic_cells] = True
    else:
        dynamic_mask = np.zeros(n_cells, dtype=bool)

    # --- Ground layer ------------------------------------------------------
    ground_layer = (point_z >= config.ground_min_z_m) & (
        point_z <= config.ground_max_z_m
    )
    ground_cells = cells[ground_layer]
    ground_z_values = point_z[ground_layer]

    ground_count = np.bincount(ground_cells, minlength=n_cells).astype(np.int64)
    ground_valid = ground_count > 0
    ground_z_min = np.full(n_cells, np.inf, dtype=np.float32)
    ground_z_max = np.full(n_cells, -np.inf, dtype=np.float32)
    if ground_cells.size:
        np.minimum.at(ground_z_min, ground_cells, ground_z_values)
        np.maximum.at(ground_z_max, ground_cells, ground_z_values)
    ground_z = _ground_quantile(
        ground_cells, ground_z_values, n_cells, _GROUND_QUANTILE
    )

    # --- Semantic voting ---------------------------------------------------
    all_semantic, _ = _dominant_semantic(
        cells, point_labels, n_cells, _ALL_CLASS_PRIORITY
    )
    ground_priority_labels = np.isin(
        point_labels, np.asarray(_GROUND_CLASS_PRIORITY, dtype=np.uint8)
    )
    ground_priority = ground_layer & ground_priority_labels
    if np.any(ground_priority):
        ground_semantic, ground_semantic_count = _dominant_semantic(
            cells[ground_priority],
            point_labels[ground_priority],
            n_cells,
            _GROUND_CLASS_PRIORITY,
        )
    else:
        ground_semantic = np.zeros(n_cells, dtype=np.uint8)
        ground_semantic_count = np.zeros(n_cells, dtype=np.int32)

    semantic = np.where(
        ground_semantic_count > 0, ground_semantic, all_semantic
    ).astype(np.uint8, copy=False)

    # --- Hard classes / clearance layer -----------------------------------
    # Compute height relative to local ground elevation when available so
    # slight map Z offset/drift does not trigger false clearance obstacles.
    cell_gz = ground_z[cells]
    rel_z = np.where(np.isfinite(cell_gz), point_z - cell_gz, point_z)
    min_obs = int(config.obstacle_min_voxels)

    lethal_classes = np.asarray(config.lethal_classes, dtype=np.uint8)
    if lethal_classes.size:
        hard_label = np.isin(point_labels, lethal_classes)
    else:
        hard_label = np.zeros(point_labels.shape, dtype=bool)
    # Require >= obstacle_min_voxels in the robot height envelope so single
    # isolated segmentation noise voxels (or flat z=0 shadows when
    # hard_class_min_rel_z_m > 0) do not seal off a drivable road.
    hard_band = hard_label & (rel_z >= float(config.hard_class_min_rel_z_m)) & (
        rel_z <= config.clearance_max_z_m
    )
    hard_counts = (
        np.bincount(cells[hard_band], minlength=n_cells)
        if np.any(hard_band)
        else np.zeros(n_cells, dtype=np.int64)
    )
    hard_semantic_mask = hard_counts >= min_obs

    in_clearance_band = (
        (rel_z >= config.clearance_min_z_m)
        & (rel_z <= config.clearance_max_z_m)
    )
    # Semantic obstacle classes (Building/Vegetation/Vehicle/Other) trigger at
    # the standard obstacle_min_voxels threshold everywhere.
    sem_clearance_classes = np.asarray((2, 3, 7, 8), dtype=np.uint8)
    sem_clearance_layer = in_clearance_band & np.isin(point_labels, sem_clearance_classes)
    sem_clearance_counts = (
        np.bincount(cells[sem_clearance_layer], minlength=n_cells)
        if np.any(sem_clearance_layer)
        else np.zeros(n_cells, dtype=np.int64)
    )
    # Unknown (0) points in the clearance band: keep strict min_obs on non-road
    # cells, but on confirmed Road/Sidewalk ground require dense Unknown voxels
    # outnumbering drifted Road voxels so transient takeoff/re-entry Z sheets
    # do not seal off a drivable highway while real solid unlabeled obstacles
    # remain blocked.
    unk_clearance_layer = in_clearance_band & (point_labels == 0)
    unk_clearance_counts = (
        np.bincount(cells[unk_clearance_layer], minlength=n_cells)
        if (bool(config.clearance_include_unknown) and np.any(unk_clearance_layer))
        else np.zeros(n_cells, dtype=np.int64)
    )
    road_clearance_layer = in_clearance_band & np.isin(
        point_labels, np.asarray((1, 5), dtype=np.uint8)
    )
    road_clearance_counts = (
        np.bincount(cells[road_clearance_layer], minlength=n_cells)
        if np.any(road_clearance_layer)
        else np.zeros(n_cells, dtype=np.int64)
    )
    is_paved_ground = np.isin(semantic, np.asarray((1, 5), dtype=np.uint8))
    unk_clearance_bad = np.where(
        is_paved_ground,
        (unk_clearance_counts >= max(min_obs * 4, 8))
        & (unk_clearance_counts > road_clearance_counts),
        unk_clearance_counts >= min_obs,
    )
    clearance_bad = (sem_clearance_counts >= min_obs) | unk_clearance_bad

    # --- Slope / step ------------------------------------------------------
    slope_deg, step_m = _slope_and_step(
        ground_z.reshape(height, width), resolution
    )
    step_m = step_m.reshape(-1).astype(np.float32, copy=False)
    slope_deg = slope_deg.reshape(-1)
    slope_bad = ground_valid & (slope_deg > config.max_slope_deg)
    step_bad = ground_valid & (step_m > config.max_step_m)

    # --- Raw obstacle mask -------------------------------------------------
    raw_obstacle = hard_semantic_mask.copy()
    raw_obstacle |= clearance_bad
    raw_obstacle |= slope_bad | step_bad
    raw_obstacle |= dynamic_mask

    # If a custom cost table makes another observed class lethal, keep the
    # masks and costs consistent.
    cost_hard_classes = tuple(
        class_id
        for class_id in range(1, 9)
        if config.semantic_cost(class_id) >= 100
    )
    if cost_hard_classes:
        raw_obstacle |= np.isin(semantic, np.asarray(cost_hard_classes, np.uint8))

    if np.any(dynamic_mask):
        semantic[dynamic_mask & (semantic == 0)] = 8

    # --- Unknown / cost ----------------------------------------------------
    unknown_mask = ((semantic == 0) | (~ground_valid)) & (~dynamic_mask)
    cost_lut = np.asarray(
        [config.semantic_cost(class_id) for class_id in range(9)],
        dtype=np.int32,
    )
    cost = cost_lut[semantic].astype(np.int32, copy=True)
    if config.allow_unknown:
        cost[unknown_mask] = int(config.unknown_cost)
    else:
        cost[unknown_mask] = -1

    dist_flat = chamfer_distance_m(
        raw_obstacle.reshape(height, width), resolution
    ).reshape(-1)
    lethal_flat = raw_obstacle | (dist_flat <= config.robot_radius_m + 1e-6)

    inflation = float(config.inflation_radius_m)
    robot = float(config.robot_radius_m)
    if inflation > robot:
        inflation_zone = (
            (~lethal_flat)
            & (~unknown_mask)
            & np.isfinite(dist_flat)
            & (dist_flat > robot)
            & (dist_flat <= inflation)
        )
        if np.any(inflation_zone):
            ratio = (inflation - dist_flat[inflation_zone]) / (inflation - robot)
            ratio = np.clip(ratio, 0.0, 1.0)
            penalty = (_MAX_REPULSION_COST * ratio * ratio).astype(np.int32)
            cost[inflation_zone] = np.minimum(
                cost[inflation_zone] + penalty, 99
            )

    cost[lethal_flat] = 100
    cost = np.clip(cost, -1, 100).astype(np.int16, copy=False)

    return TraversabilityGrid(
        origin_x=float(min_x),
        origin_y=float(min_y),
        resolution_m=resolution,
        width=int(width),
        height=int(height),
        cost=cost.reshape(height, width),
        semantic_id=semantic.reshape(height, width),
        ground_z=ground_z.astype(np.float32, copy=False).reshape(height, width),
        slope_deg=slope_deg.astype(np.float32, copy=False).reshape(height, width),
        lethal_mask=lethal_flat.astype(bool, copy=False).reshape(height, width),
        raw_obstacle_mask=raw_obstacle.astype(bool, copy=False).reshape(
            height, width
        ),
        unknown_mask=unknown_mask.astype(bool, copy=False).reshape(height, width),
        dist_to_obstacle_m=dist_flat.astype(np.float32, copy=False).reshape(
            height, width
        ),
        robot_radius_m=float(config.robot_radius_m),
        inflation_radius_m=float(config.inflation_radius_m),
    )


# ---------------------------------------------------------------------------
# RGB rendering
# ---------------------------------------------------------------------------


def render_costmap_rgb(
    grid: TraversabilityGrid,
    path_xy=None,
    ugv_pose=None,
    goal_xy=None,
    uav_pose=None,
    scale: int = 2,
) -> np.ndarray:
    """Render a semantic top-down costmap as a ``uint8 [H', W', 3]`` image.

    The base colour comes from the semantic class (matching
    ``semantic_classes_v1.json``).  Raw obstacles and the robot-radius lethal
    band are overlaid in deep red, the partial inflation band gets a smooth
    red-orange haze, the planned path is green, the UGV is an orange arrow and
    the goal is a red ring.  An optional UAV pose is drawn as a cyan diamond.

    All positions except ``scale`` are in world metres.  ``ugv_pose`` accepts
    ``(x, y)`` or ``(x, y, yaw)``; ``uav_pose`` accepts ``(x, y)`` or
    ``(x, y, z)`` (z is ignored for this 2-D view).
    """

    scale = int(scale)
    if scale < 1:
        raise ValueError("scale must be >= 1")
    if not isinstance(grid, TraversabilityGrid):
        raise TypeError("grid must be a TraversabilityGrid")

    h, w = grid.height, grid.width
    semantic = np.asarray(grid.semantic_id, dtype=np.int64)
    semantic = np.clip(semantic, 0, 8)
    rgb = _SEMANTIC_COLORS[semantic].astype(np.float32)

    unknown = np.asarray(grid.unknown_mask, dtype=bool)
    if np.any(unknown):
        rgb[unknown] = (
            rgb[unknown] * 0.62 + np.asarray((28, 32, 40), dtype=np.float32) * 0.38
        )

    lethal = np.asarray(grid.lethal_mask, dtype=bool)
    if np.any(lethal):
        rgb[lethal] = (
            rgb[lethal] * 0.18
            + np.asarray((142, 18, 18), dtype=np.float32) * 0.82
        )

    raw = np.asarray(grid.raw_obstacle_mask, dtype=bool)
    if np.any(raw):
        rgb[raw] = (
            rgb[raw] * 0.10
            + np.asarray((92, 6, 6), dtype=np.float32) * 0.90
        )

    dist = np.asarray(grid.dist_to_obstacle_m, dtype=np.float32)
    inflation = float(grid.inflation_radius_m)
    robot = float(grid.robot_radius_m)
    if inflation > robot:
        zone = (
            (~lethal)
            & np.isfinite(dist)
            & (dist > robot)
            & (dist <= inflation)
        )
        if np.any(zone):
            ratio = np.clip((inflation - dist[zone]) / (inflation - robot), 0.0, 1.0)
            alpha = (0.55 * ratio * ratio)[:, None]
            color = np.asarray((206, 62, 42), dtype=np.float32)
            rgb[zone] = rgb[zone] * (1.0 - alpha) + color * alpha

    # Flip Y so north (+Y) is at the top of the image, matching to_pixel().
    rgb = np.clip(rgb[::-1], 0, 255).astype(np.uint8)
    if scale > 1:
        rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    image = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(image)
    image_w, image_h = image.size

    def to_pixel(x: float, y: float) -> Tuple[float, float]:
        px = (float(x) - grid.origin_x) / grid.resolution_m * scale
        py = (grid.height - (float(y) - grid.origin_y) / grid.resolution_m) * scale
        return px, py

    # --- Planned path ------------------------------------------------------
    if path_xy is not None:
        path = np.asarray(path_xy, dtype=np.float64)
        if path.ndim == 1:
            path = path.reshape(1, -1)
        if path.ndim == 2 and path.shape[1] >= 2 and path.shape[0] > 0:
            path = path[np.isfinite(path[:, 0]) & np.isfinite(path[:, 1])]
            if path.shape[0] > 0:
                pixels = [to_pixel(row[0], row[1]) for row in path]
                width_px = max(2, int(round(1.5 * scale)))
                if len(pixels) == 1:
                    px, py = pixels[0]
                    radius = max(2, int(round(1.2 * scale)))
                    draw.ellipse(
                        (px - radius, py - radius, px + radius, py + radius),
                        fill=(28, 214, 104),
                        outline=(5, 55, 25),
                    )
                else:
                    draw.line(
                        pixels,
                        fill=(6, 54, 25),
                        width=width_px + 2,
                        joint="curve",
                    )
                    draw.line(
                        pixels,
                        fill=(36, 226, 112),
                        width=width_px,
                        joint="curve",
                    )

    # --- Goal ring ---------------------------------------------------------
    if goal_xy is not None:
        try:
            goal = np.asarray(goal_xy, dtype=np.float64).reshape(-1)
            if goal.size >= 2 and np.isfinite(goal[:2]).all():
                gx_px, gy_px = to_pixel(goal[0], goal[1])
                radius = max(4, int(round(3.5 * scale)))
                ring_width = max(2, int(round(1.0 * scale)))
                draw.ellipse(
                    (
                        gx_px - radius - 1,
                        gy_px - radius - 1,
                        gx_px + radius + 1,
                        gy_px + radius + 1,
                    ),
                    outline=(55, 0, 0),
                    width=ring_width + 2,
                )
                draw.ellipse(
                    (
                        gx_px - radius,
                        gy_px - radius,
                        gx_px + radius,
                        gy_px + radius,
                    ),
                    outline=(255, 52, 52),
                    width=ring_width,
                )
                dot = max(1, int(round(0.7 * scale)))
                draw.ellipse(
                    (gx_px - dot, gy_px - dot, gx_px + dot, gy_px + dot),
                    fill=(255, 52, 52),
                )
        except (TypeError, ValueError):
            pass

    # --- UGV arrow ---------------------------------------------------------
    ugv = _pose_xy_yaw(ugv_pose)
    if ugv is not None:
        ux, uy, yaw = ugv
        px, py = to_pixel(ux, uy)
        size = max(7.0, 5.0 * scale)
        fx, fy = math.cos(yaw), -math.sin(yaw)  # screen y points down
        rx, ry = -fy, fx
        tip = (px + fx * size, py + fy * size)
        left = (
            px - fx * size * 0.55 + rx * size * 0.55,
            py - fy * size * 0.55 + ry * size * 0.55,
        )
        right = (
            px - fx * size * 0.55 - rx * size * 0.55,
            py - fy * size * 0.55 - ry * size * 0.55,
        )
        tail = (px - fx * size * 0.35, py - fy * size * 0.35)
        polygon = [tip, left, tail, right]
        draw.polygon(polygon, fill=(255, 143, 24))
        draw.line(
            polygon + [polygon[0]],
            fill=(92, 43, 0),
            width=max(1, scale // 2),
        )

    # --- UAV marker --------------------------------------------------------
    uav = _pose_xy_yaw(uav_pose)
    if uav is not None:
        ux, uy, _ = uav
        px, py = to_pixel(ux, uy)
        radius = max(4.0, 3.5 * scale)
        diamond = [
            (px, py - radius),
            (px + radius, py),
            (px, py + radius),
            (px - radius, py),
        ]
        draw.polygon(diamond, fill=(0, 216, 244))
        draw.line(
            diamond + [diamond[0]],
            fill=(0, 55, 70),
            width=max(1, scale // 2),
        )
        draw.ellipse(
            (px - 1, py - 1, px + 1, py + 1),
            fill=(230, 255, 255),
        )

    # A thin frame makes the rendered map read cleanly when embedded in a
    # dashboard video (skip for tiny unit-test grids so cell pixels stay intact).
    if image_w >= 16 and image_h >= 16:
        draw.rectangle(
            (0, 0, max(0, image_w - 1), max(0, image_h - 1)),
            outline=(35, 38, 46),
            width=1,
        )
    return np.asarray(image, dtype=np.uint8)