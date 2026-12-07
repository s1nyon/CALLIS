#!/usr/bin/env python3
"""Semantic-weighted global path planner for the low-altitude UGV stack.

This module is intentionally free of ROS dependencies.  It consumes a
``TraversabilityGrid``-like object and only requires NumPy plus the Python
standard library.

The grid object is expected to expose the following information (common
aliases such as ``cost_grid``/``semantic_grid``/``origin`` are accepted):

* ``resolution`` (metres per cell)
* ``origin_x``, ``origin_y`` (world coordinate of the lower-left cell corner)
* a 2-D cost array in the range 0..100
* optional ``lethal_mask``, ``unknown_mask`` and ``semantic`` arrays
* optional ``world_to_grid`` / ``grid_to_world`` conversion helpers

The A* implementation uses flat, padded indices and NumPy score/parent arrays
so that no per-node Python objects are created in the inner expansion loop.
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Iterator, List, Optional, Sequence, Tuple

import numpy as np


_SQRT2 = math.sqrt(2.0)
_HARD_COST = 100.0
_LOS_MAX_CELL_COST = 90.0
_DIAGONAL_WEIGHT = _SQRT2 - 1.0

# Ordered NW, N, NE, W, E, SW, S, SE.
_DX = (-1, 0, 1, -1, 1, -1, 0, 1)
_DY = (-1, -1, -1, 0, 0, 1, 1, 1)
_STEP = (_SQRT2, 1.0, _SQRT2, 1.0, 1.0, _SQRT2, 1.0, _SQRT2)

_COST_ATTRS = (
    "cost_grid",
    "cost",
    "costs",
    "traversability_cost",
    "traversability",
)
_SEMANTIC_ATTRS = (
    "semantic_id",
    "semantic_grid",
    "semantic",
    "semantics",
    "semantic_labels",
    "label_grid",
    "labels",
)
_LETHAL_ATTRS = (
    "lethal_mask",
    "lethal",
    "hard_obstacle_mask",
    "obstacle_mask",
    "occupied_mask",
    "occupied",
)
_UNKNOWN_ATTRS = (
    "unknown_mask",
    "unknown",
    "unmapped_mask",
    "unknown_cells",
)
_RES_ATTRS = ("resolution", "res", "cell_size", "resolution_m")
_W2G_METHODS = ("world_to_grid", "world_to_cell", "world_to_index")
_G2W_METHODS = ("grid_to_world", "cell_to_world", "index_to_world", "to_world")


@dataclass
class PlannerConfig:
    """Tunable planner parameters."""

    semantic_cost_weight: float = 0.08
    turn_penalty: float = 0.15
    snap_radius_m: float = 3.0
    allow_unknown: bool = True
    smooth_iterations: int = 2
    line_of_sight_prune: bool = True
    max_expansions: int = 250000
    unknown_cluster_radius_m: float = 4.0

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]] = None) -> "PlannerConfig":
        """Build a config from a dictionary, ignoring unknown keys.

        Values coming from ROS params are often strings, so booleans and
        numeric fields are coerced explicitly.
        """

        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError("PlannerConfig.from_dict expects a mapping")

        def _as_bool(value: Any) -> bool:
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)

        kwargs: dict[str, Any] = {}
        float_fields = (
            "semantic_cost_weight",
            "turn_penalty",
            "snap_radius_m",
            "unknown_cluster_radius_m",
        )
        for name in float_fields:
            if name in data and data[name] is not None:
                kwargs[name] = float(data[name])

        if "allow_unknown" in data and data["allow_unknown"] is not None:
            kwargs["allow_unknown"] = _as_bool(data["allow_unknown"])
        if "line_of_sight_prune" in data and data["line_of_sight_prune"] is not None:
            kwargs["line_of_sight_prune"] = _as_bool(data["line_of_sight_prune"])
        if "smooth_iterations" in data and data["smooth_iterations"] is not None:
            kwargs["smooth_iterations"] = int(data["smooth_iterations"])
        if "max_expansions" in data and data["max_expansions"] is not None:
            kwargs["max_expansions"] = int(data["max_expansions"])

        cfg = cls(**kwargs)
        cfg.semantic_cost_weight = max(0.0, float(cfg.semantic_cost_weight))
        cfg.turn_penalty = max(0.0, float(cfg.turn_penalty))
        cfg.snap_radius_m = max(0.0, float(cfg.snap_radius_m))
        cfg.smooth_iterations = max(0, int(cfg.smooth_iterations))
        cfg.max_expansions = max(1, int(cfg.max_expansions))
        cfg.unknown_cluster_radius_m = max(0.0, float(cfg.unknown_cluster_radius_m))
        return cfg


@dataclass
class PlanResult:
    """Result returned by :func:`plan_semantic_path`."""

    success: bool = False
    reason: str = ""
    raw_path_xy: np.ndarray = field(
        default_factory=lambda: np.empty((0, 2), dtype=np.float32)
    )
    smooth_path_xy: np.ndarray = field(
        default_factory=lambda: np.empty((0, 2), dtype=np.float32)
    )
    length_m: float = 0.0
    road_ratio: float = 0.0
    unknown_ratio: float = 0.0
    mean_cost: float = 0.0
    unknown_centroids_xy: List[Tuple[float, float]] = field(default_factory=list)
    snapped_start_xy: Optional[Tuple[float, float]] = None
    snapped_goal_xy: Optional[Tuple[float, float]] = None
    expansions: int = 0
    elapsed_ms: float = 0.0


class _GridData:
    """Resolved, locally cached arrays and metadata for one planning call."""

    __slots__ = (
        "cost",
        "semantic",
        "lethal",
        "unknown",
        "resolution",
        "origin_x",
        "origin_y",
        "width",
        "height",
    )

    def __init__(
        self,
        cost: np.ndarray,
        semantic: np.ndarray,
        lethal: np.ndarray,
        unknown: np.ndarray,
        resolution: float,
        origin_x: float,
        origin_y: float,
    ) -> None:
        self.cost = cost
        self.semantic = semantic
        self.lethal = lethal
        self.unknown = unknown
        self.resolution = resolution
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.height = int(cost.shape[0])
        self.width = int(cost.shape[1])


def _get_2d_attr(obj: Any, names: Sequence[str]) -> Optional[np.ndarray]:
    for name in names:
        try:
            value = getattr(obj, name)
        except Exception:
            continue
        if value is None or callable(value):
            continue
        try:
            arr = np.asarray(value)
        except Exception:
            continue
        if arr.ndim == 2:
            return arr
    return None


def _get_float_attr(obj: Any, names: Sequence[str]) -> Optional[float]:
    for name in names:
        try:
            value = getattr(obj, name)
        except Exception:
            continue
        if value is None or callable(value):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _get_origin(obj: Any) -> Tuple[float, float]:
    ox = _get_float_attr(obj, ("origin_x", "x_origin"))
    oy = _get_float_attr(obj, ("origin_y", "y_origin"))
    if ox is not None and oy is not None:
        return ox, oy

    origin = None
    try:
        origin = getattr(obj, "origin")
    except Exception:
        pass
    if origin is not None:
        if isinstance(origin, Mapping):
            try:
                return float(origin.get("x", origin.get("origin_x", 0.0))), float(
                    origin.get("y", origin.get("origin_y", 0.0))
                )
            except (TypeError, ValueError):
                pass
        else:
            try:
                if len(origin) >= 2:
                    return float(origin[0]), float(origin[1])
            except (TypeError, ValueError):
                pass
    return 0.0, 0.0


def _read_grid(grid: Any) -> _GridData:
    """Resolve the grid interface once and validate array shapes."""

    cost_raw = _get_2d_attr(grid, _COST_ATTRS)
    if cost_raw is None:
        raise ValueError("grid does not expose a 2-D cost array")

    cost = np.asarray(cost_raw, dtype=np.float32)
    if not np.all(np.isfinite(cost)):
        cost = np.nan_to_num(cost, nan=_HARD_COST, posinf=_HARD_COST, neginf=0.0)
    if cost.size == 0:
        raise ValueError("grid cost array is empty")

    shape = cost.shape
    semantic_raw = _get_2d_attr(grid, _SEMANTIC_ATTRS)
    if semantic_raw is None:
        semantic = np.zeros(shape, dtype=np.uint8)
    else:
        semantic = np.asarray(semantic_raw)
        if semantic.shape != shape:
            raise ValueError("grid semantic array shape does not match cost array")

    lethal_raw = _get_2d_attr(grid, _LETHAL_ATTRS)
    if lethal_raw is None:
        lethal = cost >= _HARD_COST
    else:
        lethal = np.asarray(lethal_raw, dtype=bool)
        if lethal.shape != shape:
            raise ValueError("grid lethal mask shape does not match cost array")
        lethal = lethal | (cost >= _HARD_COST)

    unknown_raw = _get_2d_attr(grid, _UNKNOWN_ATTRS)
    if unknown_raw is None:
        unknown = np.zeros(shape, dtype=bool)
    else:
        unknown = np.asarray(unknown_raw, dtype=bool)
        if unknown.shape != shape:
            raise ValueError("grid unknown mask shape does not match cost array")

    resolution = _get_float_attr(grid, _RES_ATTRS)
    if resolution is None or not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("grid resolution must be a positive finite number")
    origin_x, origin_y = _get_origin(grid)

    return _GridData(
        cost=np.ascontiguousarray(cost),
        semantic=np.ascontiguousarray(semantic),
        lethal=np.ascontiguousarray(lethal),
        unknown=np.ascontiguousarray(unknown),
        resolution=resolution,
        origin_x=origin_x,
        origin_y=origin_y,
    )


def _world_to_cell(grid: Any, gd: _GridData, x: float, y: float) -> Tuple[int, int]:
    """Convert world coordinates to an integer grid cell."""

    for name in _W2G_METHODS:
        try:
            method = getattr(grid, name)
        except Exception:
            continue
        if not callable(method):
            continue
        try:
            out = method(float(x), float(y))
            if out is not None and len(out) >= 2:
                return int(out[0]), int(out[1])
        except Exception:
            continue
    gx = int(math.floor((float(x) - gd.origin_x) / gd.resolution))
    gy = int(math.floor((float(y) - gd.origin_y) / gd.resolution))
    return gx, gy


def _cell_to_world(
    grid: Any, gd: _GridData, gx: int, gy: int
) -> Tuple[float, float]:
    """Return the world coordinate of a grid cell (preferably its centre)."""

    for name in _G2W_METHODS:
        try:
            method = getattr(grid, name)
        except Exception:
            continue
        if not callable(method):
            continue
        try:
            out = method(int(gx), int(gy))
            if out is not None and len(out) >= 2:
                return float(out[0]), float(out[1])
        except Exception:
            continue
    # Standard convention: origin is the outer corner of cell (0, 0).
    return (
        gd.origin_x + (float(gx) + 0.5) * gd.resolution,
        gd.origin_y + (float(gy) + 0.5) * gd.resolution,
    )


def _in_bounds(gd: _GridData, gx: int, gy: int) -> bool:
    return 0 <= gx < gd.width and 0 <= gy < gd.height


def _cell_is_traversable(
    gd: _GridData, gx: int, gy: int, allow_unknown: bool
) -> bool:
    if not _in_bounds(gd, gx, gy):
        return False
    if gd.lethal[gy, gx]:
        return False
    if float(gd.cost[gy, gx]) >= _HARD_COST:
        return False
    if not allow_unknown and gd.unknown[gy, gx]:
        return False
    return True


def _find_nearest_traversable_gd(
    gd: _GridData,
    x: float,
    y: float,
    max_radius_m: float,
    allow_unknown: bool,
) -> Optional[Tuple[int, int]]:
    cx, cy = _world_to_cell(None, gd, x, y)
    if not math.isfinite(max_radius_m):
        radius_cells = max(gd.width, gd.height)
    else:
        radius_cells = int(math.ceil(max(0.0, max_radius_m) / gd.resolution))

    x0 = max(0, cx - radius_cells)
    x1 = min(gd.width, cx + radius_cells + 1)
    y0 = max(0, cy - radius_cells)
    y1 = min(gd.height, cy + radius_cells + 1)
    if x0 >= x1 or y0 >= y1:
        return None

    valid = ~gd.lethal[y0:y1, x0:x1]
    valid &= gd.cost[y0:y1, x0:x1] < _HARD_COST
    if not allow_unknown:
        valid &= ~gd.unknown[y0:y1, x0:x1]
    if not np.any(valid):
        return None

    xs = np.arange(x0, x1, dtype=np.float32)
    ys = np.arange(y0, y1, dtype=np.float32)
    cell_x = gd.origin_x + (xs + 0.5) * gd.resolution
    cell_y = gd.origin_y + (ys + 0.5) * gd.resolution
    dx = cell_x[None, :] - float(x)
    dy = cell_y[:, None] - float(y)
    dist2 = dx * dx + dy * dy
    dist2[~valid] = np.inf

    flat = int(np.argmin(dist2))
    if not math.isfinite(float(dist2.ravel()[flat])):
        return None

    radius2 = float(max(0.0, max_radius_m)) ** 2
    if float(dist2.ravel()[flat]) > radius2 + 1e-9:
        return None

    iy, ix = divmod(flat, x1 - x0)
    return int(x0 + ix), int(y0 + iy)


def find_nearest_traversable(
    grid: Any,
    x: float,
    y: float,
    max_radius_m: float,
    allow_unknown: bool = True,
) -> Optional[Tuple[int, int]]:
    """Find the nearest non-lethal grid cell within ``max_radius_m``.

    Unknown cells are eligible only when ``allow_unknown`` is true.  The
    return value is ``(gx, gy)`` or ``None``.
    """

    try:
        gd = _read_grid(grid)
    except Exception:
        return None
    if not (math.isfinite(float(x)) and math.isfinite(float(y))):
        return None
    return _find_nearest_traversable_gd(
        gd, float(x), float(y), float(max_radius_m), bool(allow_unknown)
    )


def _iter_supercover_cells(
    x0: int, y0: int, x1: int, y1: int
) -> Iterator[Tuple[int, int]]:
    """Yield a conservative Bresenham line.

    On a diagonal step the two orthogonally adjacent cells are yielded as
    well.  This prevents a line from slipping between two lethal corners.
    """

    yield x0, y0
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x1 > x0 else -1
    sy = 1 if y1 > y0 else -1
    err = dx - dy
    x, y = x0, y0

    while x != x1 or y != y1:
        e2 = 2 * err
        old_x, old_y = x, y
        moved_x = False
        moved_y = False
        if e2 > -dy:
            err -= dy
            x += sx
            moved_x = True
        if e2 < dx:
            err += dx
            y += sy
            moved_y = True

        if moved_x and moved_y:
            yield x, old_y
            yield old_x, y
        yield x, y


def _line_profile_gd(
    gd: _GridData,
    grid: Any,
    p0_xy: Sequence[float],
    p1_xy: Sequence[float],
    allow_unknown: bool,
    max_cell_cost: float,
) -> Tuple[bool, float, float]:
    """Return ``(clear, max_cell_cost, mean_cell_cost)`` for a line."""

    try:
        x0, y0 = float(p0_xy[0]), float(p0_xy[1])
        x1, y1 = float(p1_xy[0]), float(p1_xy[1])
    except (TypeError, ValueError, IndexError):
        return False, math.inf, math.inf
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return False, math.inf, math.inf

    gx0, gy0 = _world_to_cell(grid, gd, x0, y0)
    gx1, gy1 = _world_to_cell(grid, gd, x1, y1)
    if not (_in_bounds(gd, gx0, gy0) and _in_bounds(gd, gx1, gy1)):
        return False, math.inf, math.inf

    limit = float(max_cell_cost)
    max_cost = -math.inf
    total_cost = 0.0
    count = 0
    lethal = gd.lethal
    unknown = gd.unknown
    cost = gd.cost

    for gx, gy in _iter_supercover_cells(gx0, gy0, gx1, gy1):
        if not _in_bounds(gd, gx, gy):
            return False, math.inf, math.inf
        if lethal[gy, gx]:
            return False, math.inf, math.inf
        if not allow_unknown and unknown[gy, gx]:
            return False, math.inf, math.inf
        c = float(cost[gy, gx])
        if c > limit:
            return False, math.inf, math.inf
        if c > max_cost:
            max_cost = c
        total_cost += c
        count += 1

    if count == 0:
        return False, math.inf, math.inf
    return True, max_cost, total_cost / float(count)


def line_is_traversable(
    grid: Any,
    p0_xy: Sequence[float],
    p1_xy: Sequence[float],
    allow_unknown: bool = True,
    max_cell_cost: float = _LOS_MAX_CELL_COST,
) -> bool:
    """Check that a straight line only crosses traversable cells.

    The check is a conservative supercover Bresenham traversal, so diagonal
    corner cutting between two lethal cells is rejected.
    """

    try:
        gd = _read_grid(grid)
    except Exception:
        return False
    clear, _, _ = _line_profile_gd(
        gd, grid, p0_xy, p1_xy, bool(allow_unknown), float(max_cell_cost)
    )
    return bool(clear)


def _astar(
    gd: _GridData,
    start_cell: Tuple[int, int],
    goal_cell: Tuple[int, int],
    config: PlannerConfig,
) -> Tuple[Optional[List[Tuple[int, int]]], int, str]:
    """8-connected weighted A* over a one-cell lethal/unknown border."""

    width = gd.width
    height = gd.height
    wpad = width + 2
    hpad = height + 2
    total = wpad * hpad

    blocked_np = np.ones((hpad, wpad), dtype=np.uint8)
    interior_ok = ~gd.lethal
    interior_ok &= gd.cost < _HARD_COST
    if not config.allow_unknown:
        interior_ok &= ~gd.unknown
    blocked_np[1:-1, 1:-1] = (~interior_ok).astype(np.uint8)
    blocked = bytearray(blocked_np.ravel().tobytes())

    cost_clipped = np.clip(gd.cost, 0.0, _HARD_COST).astype(np.float32, copy=False)
    cost_pad = np.full((hpad, wpad), _HARD_COST, dtype=np.float32)
    cost_pad[1:-1, 1:-1] = cost_clipped
    multiplier = (1.0 + float(config.semantic_cost_weight) * cost_pad).ravel()

    min_cost = float(np.min(cost_clipped)) if cost_clipped.size else 0.0
    min_multiplier = 1.0 + float(config.semantic_cost_weight) * max(0.0, min_cost)

    sx, sy = start_cell
    gx_goal, gy_goal = goal_cell
    start_idx = (sy + 1) * wpad + (sx + 1)
    goal_idx = (gy_goal + 1) * wpad + (gx_goal + 1)

    # Heuristic precomputed per cell: octile distance * resolution * min cost.
    xs = np.arange(wpad, dtype=np.float32) - float(gx_goal + 1)
    ys = np.arange(hpad, dtype=np.float32) - float(gy_goal + 1)
    dx = np.abs(xs)[None, :]
    dy = np.abs(ys)[:, None]
    heuristic = (
        (np.maximum(dx, dy) + _DIAGONAL_WEIGHT * np.minimum(dx, dy))
        * (gd.resolution * min_multiplier)
    ).astype(np.float32, copy=False)
    h_flat = heuristic.ravel()

    g_score = np.full(total, np.inf, dtype=np.float32)
    parent = np.full(total, -1, dtype=np.int32)
    parent_dir = np.full(total, -1, dtype=np.int8)
    closed = bytearray(total)

    offsets = (
        -wpad - 1,
        -wpad,
        -wpad + 1,
        -1,
        1,
        wpad - 1,
        wpad,
        wpad + 1,
    )
    orth = _DX
    orth_b = (
        -wpad,
        0,
        -wpad,
        0,
        0,
        wpad,
        0,
        wpad,
    )
    step_distance = tuple(step * gd.resolution for step in _STEP)

    g_score[start_idx] = 0.0
    heap = [(float(h_flat[start_idx]), start_idx)]
    heappush = heapq.heappush
    heappop = heapq.heappop
    expansions = 0
    turn_penalty = float(config.turn_penalty)
    max_expansions = int(config.max_expansions)
    found = False

    while heap:
        _, idx = heappop(heap)
        if closed[idx]:
            continue
        closed[idx] = 1
        expansions += 1

        if idx == goal_idx:
            found = True
            break
        if expansions >= max_expansions:
            break

        g0 = float(g_score[idx])
        prev_dir = int(parent_dir[idx])
        for k in range(8):
            nidx = idx + offsets[k]
            if blocked[nidx]:
                continue
            if _DX[k] and _DY[k]:
                if blocked[idx + orth[k]] or blocked[idx + orth_b[k]]:
                    continue
            if closed[nidx]:
                continue

            turn = 0.0
            if prev_dir >= 0 and prev_dir != k:
                turn = turn_penalty
            candidate = (
                g0 + step_distance[k] * float(multiplier[nidx]) + turn
            )
            if candidate < float(g_score[nidx]):
                g_score[nidx] = candidate
                parent[nidx] = idx
                parent_dir[nidx] = k
                h = float(h_flat[nidx])
                # Tiny heuristic tie-break reduces expansion of equal-f rings.
                heappush(heap, (candidate + h + h * 1e-6, nidx))

    if not found:
        if expansions >= max_expansions:
            return None, expansions, "max expansions exceeded"
        return None, expansions, "no path found"

    chain: List[int] = []
    cursor = goal_idx
    while cursor != -1:
        chain.append(cursor)
        if cursor == start_idx:
            break
        cursor = int(parent[cursor])

    if not chain or chain[-1] != start_idx:
        return None, expansions, "path reconstruction failed"

    chain.reverse()
    cells = [
        (int(idx % wpad) - 1, int(idx // wpad) - 1)
        for idx in chain
    ]
    return cells, expansions, "path found"


def _sample_polyline(path_xy: np.ndarray, resolution: float) -> np.ndarray:
    if path_xy.shape[0] == 0:
        return path_xy
    if path_xy.shape[0] == 1:
        return path_xy.copy()

    step = max(0.25, 0.5 * float(resolution))
    samples: List[np.ndarray] = [path_xy[0]]
    for i in range(path_xy.shape[0] - 1):
        p0 = path_xy[i]
        p1 = path_xy[i + 1]
        delta = p1 - p0
        segment_length = float(np.linalg.norm(delta))
        if segment_length <= 1e-9:
            continue
        count = max(1, int(math.ceil(segment_length / step)))
        for j in range(1, count + 1):
            t = float(j) / float(count)
            samples.append(p0 + delta * t)
    return np.asarray(samples, dtype=np.float32)


def _unknown_centroids(
    points: np.ndarray,
    unknown_flags: np.ndarray,
    cluster_radius_m: float,
) -> List[Tuple[float, float]]:
    """Cluster unknown path samples by contiguous runs and deduplicate."""

    if points.shape[0] == 0 or not np.any(unknown_flags):
        return []

    runs: List[np.ndarray] = []
    current: List[np.ndarray] = []
    for point, is_unknown in zip(points, unknown_flags):
        if bool(is_unknown):
            current.append(point)
        elif current:
            runs.append(np.asarray(current, dtype=np.float32))
            current = []
    if current:
        runs.append(np.asarray(current, dtype=np.float32))

    radius = max(1e-3, float(cluster_radius_m))
    centroids: List[np.ndarray] = []
    for run in runs:
        centroid = np.mean(run, axis=0)
        duplicate = False
        for existing in centroids:
            if float(np.linalg.norm(centroid - existing)) <= radius:
                duplicate = True
                break
        if not duplicate:
            centroids.append(centroid)
    return [(float(c[0]), float(c[1])) for c in centroids]


def _path_metrics(
    grid: Any,
    gd: _GridData,
    path_xy: np.ndarray,
    config: PlannerConfig,
) -> Tuple[float, float, float, float, List[Tuple[float, float]]]:
    """Compute length and semantic statistics for a path."""

    if path_xy.shape[0] >= 2:
        length_m = float(
            np.linalg.norm(np.diff(path_xy, axis=0).astype(np.float64), axis=1).sum()
        )
    else:
        length_m = 0.0

    samples = _sample_polyline(path_xy, gd.resolution)
    if samples.shape[0] == 0:
        return length_m, 0.0, 0.0, 0.0, []

    cell_x = np.empty(samples.shape[0], dtype=np.int64)
    cell_y = np.empty(samples.shape[0], dtype=np.int64)
    in_bounds = np.empty(samples.shape[0], dtype=bool)
    for i in range(samples.shape[0]):
        gx, gy = _world_to_cell(grid, gd, float(samples[i, 0]), float(samples[i, 1]))
        cell_x[i] = gx
        cell_y[i] = gy
        in_bounds[i] = _in_bounds(gd, gx, gy)

    road_flags = np.zeros(samples.shape[0], dtype=bool)
    unknown_flags = np.zeros(samples.shape[0], dtype=bool)
    costs = np.zeros(samples.shape[0], dtype=np.float32)
    if np.any(in_bounds):
        ys = cell_y[in_bounds]
        xs = cell_x[in_bounds]
        labels = gd.semantic[ys, xs]
        road_flags[in_bounds] = (labels == 1) | (labels == 5)
        unknown_flags[in_bounds] = gd.unknown[ys, xs]
        costs[in_bounds] = gd.cost[ys, xs]

    valid_count = int(np.count_nonzero(in_bounds))
    if valid_count == 0:
        return length_m, 0.0, 0.0, 0.0, []

    road_ratio = float(np.count_nonzero(road_flags)) / float(valid_count)
    unknown_ratio = float(np.count_nonzero(unknown_flags)) / float(valid_count)
    mean_cost = float(np.mean(costs[in_bounds]))
    centroids = _unknown_centroids(
        samples, unknown_flags, config.unknown_cluster_radius_m
    )
    return length_m, road_ratio, unknown_ratio, mean_cost, centroids


def _los_prune(
    grid: Any,
    gd: _GridData,
    path_xy: np.ndarray,
    point_costs: np.ndarray,
    allow_unknown: bool,
) -> np.ndarray:
    """Greedy line-of-sight pruning that preserves semantic cost level."""

    n = int(path_xy.shape[0])
    if n <= 2:
        return path_xy.copy()

    keep: List[int] = [0]
    anchor = 0
    while anchor < n - 1:
        best = anchor + 1
        # Prefer the farthest visible point, but never accept a shortcut that
        # enters a higher semantic-cost area than the original sub-path.
        for candidate in range(n - 1, anchor, -1):
            if candidate <= best:
                break
            segment_costs = point_costs[anchor : candidate + 1]
            seg_max = float(np.max(segment_costs))
            seg_mean = float(np.mean(segment_costs))
            clear, line_max, line_mean = _line_profile_gd(
                gd,
                grid,
                path_xy[anchor],
                path_xy[candidate],
                allow_unknown,
                _LOS_MAX_CELL_COST,
            )
            if not clear:
                continue
            if (
                line_max <= seg_max + 1e-3
                and line_mean <= seg_mean * 1.05 + 0.05
            ):
                best = candidate
                break
        keep.append(best)
        anchor = best

    if len(keep) == n:
        return path_xy.copy()
    return path_xy[np.asarray(keep, dtype=np.int64)].copy()


def _polyline_is_clear(
    grid: Any, gd: _GridData, path_xy: np.ndarray, allow_unknown: bool = True
) -> bool:
    if path_xy.shape[0] == 0:
        return False
    if path_xy.shape[0] == 1:
        gx, gy = _world_to_cell(
            grid, gd, float(path_xy[0, 0]), float(path_xy[0, 1])
        )
        return _cell_is_traversable(gd, gx, gy, allow_unknown)

    for i in range(path_xy.shape[0] - 1):
        clear, _, _ = _line_profile_gd(
            gd,
            grid,
            path_xy[i],
            path_xy[i + 1],
            allow_unknown,
            _HARD_COST - 1e-3,
        )
        if not clear:
            return False
    return True


def _chaikin_smooth(
    grid: Any,
    gd: _GridData,
    path_xy: np.ndarray,
    iterations: int,
    allow_unknown: bool = True,
) -> np.ndarray:
    """Chaikin corner cutting with rollback on lethal collision."""

    current = path_xy.astype(np.float32, copy=True)
    if iterations <= 0 or current.shape[0] < 3:
        return current

    for _ in range(int(iterations)):
        p0 = current[:-1]
        p1 = current[1:]
        q = 0.75 * p0 + 0.25 * p1
        r = 0.25 * p0 + 0.75 * p1
        candidate = np.empty((2 * (current.shape[0] - 1), 2), dtype=np.float32)
        candidate[0::2] = q
        candidate[1::2] = r
        candidate[0] = current[0]
        candidate[-1] = current[-1]

        if _polyline_is_clear(grid, gd, candidate, allow_unknown=allow_unknown):
            current = candidate
        else:
            break
    return current


def _failure_result(
    reason: str,
    expansions: int,
    started_at: float,
    snapped_start: Optional[Tuple[float, float]] = None,
    snapped_goal: Optional[Tuple[float, float]] = None,
) -> PlanResult:
    return PlanResult(
        success=False,
        reason=reason,
        raw_path_xy=np.empty((0, 2), dtype=np.float32),
        smooth_path_xy=np.empty((0, 2), dtype=np.float32),
        snapped_start_xy=snapped_start,
        snapped_goal_xy=snapped_goal,
        expansions=int(expansions),
        elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
    )


def plan_semantic_path(
    grid: Any,
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    config: Optional[PlannerConfig] = None,
) -> PlanResult:
    """Plan a semantic-weighted global path on a traversability grid."""

    started_at = time.perf_counter()
    if config is None:
        cfg = PlannerConfig()
    elif isinstance(config, Mapping):
        cfg = PlannerConfig.from_dict(config)
    elif isinstance(config, PlannerConfig):
        cfg = config
    else:
        raise TypeError("config must be PlannerConfig, a mapping, or None")

    try:
        gd = _read_grid(grid)
    except Exception as exc:
        return _failure_result("invalid grid: %s" % exc, 0, started_at)

    try:
        start_x, start_y = float(start_xy[0]), float(start_xy[1])
        goal_x, goal_y = float(goal_xy[0]), float(goal_xy[1])
    except (TypeError, ValueError, IndexError):
        return _failure_result("invalid start or goal coordinate", 0, started_at)
    if not all(math.isfinite(v) for v in (start_x, start_y, goal_x, goal_y)):
        return _failure_result("start or goal coordinate is not finite", 0, started_at)

    start_raw = _world_to_cell(grid, gd, start_x, start_y)
    if _cell_is_traversable(gd, start_raw[0], start_raw[1], cfg.allow_unknown):
        start_cell = start_raw
        snapped_start = None
        start_point = (start_x, start_y)
    else:
        start_cell = _find_nearest_traversable_gd(
            gd, start_x, start_y, cfg.snap_radius_m, cfg.allow_unknown
        )
        if start_cell is None:
            return _failure_result(
                "start is not traversable within %.2f m" % cfg.snap_radius_m,
                0,
                started_at,
            )
        snapped_start = _cell_to_world(grid, gd, start_cell[0], start_cell[1])
        start_point = snapped_start

    goal_raw = _world_to_cell(grid, gd, goal_x, goal_y)
    if _cell_is_traversable(gd, goal_raw[0], goal_raw[1], cfg.allow_unknown):
        goal_cell = goal_raw
        snapped_goal = None
        goal_point = (goal_x, goal_y)
    else:
        goal_cell = _find_nearest_traversable_gd(
            gd, goal_x, goal_y, cfg.snap_radius_m, cfg.allow_unknown
        )
        if goal_cell is None:
            return _failure_result(
                "goal is not traversable within %.2f m" % cfg.snap_radius_m,
                0,
                started_at,
                snapped_start,
            )
        snapped_goal = _cell_to_world(grid, gd, goal_cell[0], goal_cell[1])
        goal_point = snapped_goal

    # Same cell: a direct segment is sufficient and avoids a one-node A* path.
    if start_cell == goal_cell:
        clear, _, _ = _line_profile_gd(
            gd, grid, start_point, goal_point, cfg.allow_unknown, _HARD_COST
        )
        if clear:
            raw = np.asarray([start_point, goal_point], dtype=np.float32)
            length, road_ratio, unknown_ratio, mean_cost, centroids = _path_metrics(
                grid, gd, raw, cfg
            )
            return PlanResult(
                success=True,
                reason="path found",
                raw_path_xy=raw,
                smooth_path_xy=raw.copy(),
                length_m=length,
                road_ratio=road_ratio,
                unknown_ratio=unknown_ratio,
                mean_cost=mean_cost,
                unknown_centroids_xy=centroids,
                snapped_start_xy=snapped_start,
                snapped_goal_xy=snapped_goal,
                expansions=0,
                elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            )

    cells, expansions, reason = _astar(gd, start_cell, goal_cell, cfg)
    if cells is None:
        return _failure_result(
            reason,
            expansions,
            started_at,
            snapped_start,
            snapped_goal,
        )

    raw_points = [
        _cell_to_world(grid, gd, gx, gy) for gx, gy in cells
    ]
    raw = np.asarray(raw_points, dtype=np.float32)
    if raw.shape[0] == 0:
        return _failure_result(
            "empty path", expansions, started_at, snapped_start, snapped_goal
        )

    if snapped_start is None:
        raw[0] = (start_x, start_y)
    if snapped_goal is None:
        raw[-1] = (goal_x, goal_y)

    point_costs = np.asarray(
        [float(gd.cost[gy, gx]) for gx, gy in cells], dtype=np.float32
    )

    if cfg.line_of_sight_prune:
        pruned = _los_prune(
            grid, gd, raw, point_costs, cfg.allow_unknown
        )
    else:
        pruned = raw.copy()

    smooth = _chaikin_smooth(
        grid, gd, pruned, int(cfg.smooth_iterations), allow_unknown=cfg.allow_unknown
    )
    if smooth.shape[0] == 0:
        smooth = raw.copy()

    length, road_ratio, unknown_ratio, mean_cost, centroids = _path_metrics(
        grid, gd, smooth, cfg
    )

    return PlanResult(
        success=True,
        reason=reason,
        raw_path_xy=raw,
        smooth_path_xy=smooth.astype(np.float32, copy=False),
        length_m=length,
        road_ratio=road_ratio,
        unknown_ratio=unknown_ratio,
        mean_cost=mean_cost,
        unknown_centroids_xy=centroids,
        snapped_start_xy=snapped_start,
        snapped_goal_xy=snapped_goal,
        expansions=int(expansions),
        elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
    )


def is_path_valid(
    grid: Any,
    path_xy: Sequence[Sequence[float]],
    start_index: int = 0,
    lookahead_m: float = 15.0,
    allow_unknown: bool = True,
) -> Tuple[bool, str]:
    """Check the next ``lookahead_m`` of an existing path.

    The function is intended for fast re-validation after new hard obstacles
    have been inserted into the map.  It returns ``(valid, reason)``.
    """

    try:
        gd = _read_grid(grid)
    except Exception as exc:
        return False, "invalid grid: %s" % exc

    try:
        path = np.asarray(path_xy, dtype=np.float32)
    except Exception:
        return False, "invalid path"
    if path.ndim != 2 or path.shape[1] != 2 or path.shape[0] == 0:
        return False, "invalid path shape"

    index = int(start_index)
    if index < 0 or index >= path.shape[0]:
        return False, "start index out of range"

    gx, gy = _world_to_cell(
        grid, gd, float(path[index, 0]), float(path[index, 1])
    )
    if not _cell_is_traversable(gd, gx, gy, bool(allow_unknown)):
        return False, "current path cell is blocked"

    try:
        remaining = max(0.0, float(lookahead_m))
    except (TypeError, ValueError):
        return False, "invalid lookahead distance"
    if remaining <= 0.0:
        return True, "clear"

    i = index
    while i < path.shape[0] - 1 and remaining > 1e-9:
        p0 = path[i]
        p1 = path[i + 1]
        delta = p1 - p0
        segment_length = float(np.linalg.norm(delta))
        if segment_length <= 1e-9:
            i += 1
            continue

        if segment_length > remaining:
            endpoint = p0 + delta * (remaining / segment_length)
            clear, _, _ = _line_profile_gd(
                gd, grid, p0, endpoint, bool(allow_unknown), _HARD_COST - 1e-3
            )
            if not clear:
                bx, by = _world_to_cell(
                    grid, gd, float(endpoint[0]), float(endpoint[1])
                )
                return False, "path blocked near grid cell (%d, %d)" % (bx, by)
            remaining = 0.0
            break

        clear, _, _ = _line_profile_gd(
            gd, grid, p0, p1, bool(allow_unknown), _HARD_COST - 1e-3
        )
        if not clear:
            bx, by = _world_to_cell(grid, gd, float(p1[0]), float(p1[1]))
            return False, "path blocked near grid cell (%d, %d)" % (bx, by)
        remaining -= segment_length
        i += 1

    return True, "clear"


__all__ = [
    "PlannerConfig",
    "PlanResult",
    "find_nearest_traversable",
    "line_is_traversable",
    "plan_semantic_path",
    "is_path_valid",
]