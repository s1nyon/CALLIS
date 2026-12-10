#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""空地协同导航的纯 Python + NumPy 目标解析与几何辅助模块（零 ROS 依赖）。

本模块从 ``scripts/air_ground_coordinator.py`` 中原样迁出与 ROS 无关的通用
能力，供协调器、离线工具与单元测试复用：

* 标量/路径归一化与几何工具（``_finite_xy``、``_as_path``、``_polyline_length``、
  ``_point_polyline_distance`` 等）；
* 语义地图只读适配层 ``_GridAccess``，兼容 ``labels`` / ``cost`` / ``road_mask`` /
  ``traversable`` 等不同字段命名以及 ``world_to_grid`` / ``grid_to_world`` 方法；
* 自然语言任务目的地解析 ``resolve_ugv_mission_goal``，支持直接坐标与
  “东/西/南/北侧主路”“最远道路”“前方路口”“回到起点”等语义短语；
* 不同规划器返回值的统一视图 ``_NormalizedPlan``。

模块只依赖标准库与 NumPy；``callis_core.geometry.wrap_angle`` 仅在可导入时复用，
否则使用等价的本地实现。坐标约定与协调器一致：``x`` 向东、``y`` 向北，角度单位
为弧度。
"""

from __future__ import annotations

import inspect
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# 直接以源码目录运行时（未安装/未 source catkin_ws）也能导入 callis_core。
try:
    from callis_core.geometry import wrap_angle as _geometry_wrap_angle
except ImportError:  # pragma: no cover - 正常 catkin/安装环境走第一条分支
    _CORE_SRC = Path(__file__).resolve().parents[3] / "callis_core" / "src"
    if str(_CORE_SRC) not in sys.path:
        sys.path.insert(0, str(_CORE_SRC))
    try:
        from callis_core.geometry import wrap_angle as _geometry_wrap_angle
    except ImportError:  # 最后兜底：保持与 callis_core.geometry.wrap_angle 等价

        def _geometry_wrap_angle(angle_rad: float) -> float:
            """Wrap an angle in radians into ``[-pi, pi)``."""
            return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


__all__ = [
    "resolve_ugv_mission_goal",
]
# 其余以下划线开头的辅助函数/类保持模块级可见，供协调器与单元测试按名导入。

_EPS = 1e-9
_INF = math.inf

# 语义类别严格采用 semantic_classes_v1.json：0=Unknown、1=Road。
_ROAD_LABEL = 1
_UNKNOWN_LABEL = 0


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


def _as_optional_bool(value: object) -> bool | None:
    """把 ROS 参数服务器常见的布尔写法归一化；无法识别时返回 ``None``。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value) in (0.0, 1.0):
            return bool(value)
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "on", "enable", "enabled"}:
            return True
        if text in {"0", "false", "no", "off", "disable", "disabled"}:
            return False
    return None


def _finite_xy(value: Any) -> tuple[float, float] | None:
    """把 ``(x, y)`` / ``[x, y]`` / ``{"x": .., "y": ..}`` 解析为有限二元组。"""
    if value is None:
        return None
    if isinstance(value, Mapping):
        if "x" not in value or "y" not in value:
            return None
        value = (value["x"], value["y"])
    try:
        arr = np.asarray(value, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size < 2:
        return None
    x, y = float(arr[0]), float(arr[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def _as_path(value: Any) -> np.ndarray:
    """把规划器返回值归一化成 ``float64[N, 2]`` 且剔除无效/重复点。"""
    if value is None:
        return np.zeros((0, 2), dtype=np.float64)
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros((0, 2), dtype=np.float64)
    if arr.ndim == 1:
        if arr.size == 2:
            arr = arr.reshape(1, 2)
        else:
            return np.zeros((0, 2), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.ascontiguousarray(arr[:, :2], dtype=np.float64)
    arr = arr[np.isfinite(arr).all(axis=1)]
    if arr.shape[0] < 2:
        return arr
    keep = [0]
    for i in range(1, arr.shape[0]):
        if float(np.linalg.norm(arr[i] - arr[keep[-1]])) > 1e-7:
            keep.append(i)
    return np.ascontiguousarray(arr[keep], dtype=np.float64)


def _clamp01(value: float | None) -> float:
    if value is None or not math.isfinite(float(value)):
        return 0.0
    return float(min(1.0, max(0.0, float(value))))


def _wrap_angle(angle: float) -> float:
    return float(_geometry_wrap_angle(angle))


def _polyline_length(path: np.ndarray) -> float:
    if path.ndim != 2 or path.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def _point_polyline_distance(point: np.ndarray, path: np.ndarray) -> float:
    """点到折线的最短距离；路径仅一个点时退化为点距。"""
    px, py = float(point[0]), float(point[1])
    if path.shape[0] == 0:
        return _INF
    if path.shape[0] == 1:
        return math.hypot(px - float(path[0, 0]), py - float(path[0, 1]))
    a = path[:-1]
    b = path[1:]
    ab = b - a
    ap = np.asarray([px, py], dtype=np.float64)[None, :] - a
    denom = np.sum(ab * ab, axis=1)
    t = np.zeros(denom.shape, dtype=np.float64)
    good = denom > _EPS
    t[good] = np.sum(ap[good] * ab[good], axis=1) / denom[good]
    t = np.clip(t, 0.0, 1.0)
    proj = a + ab * t[:, None]
    dist = np.linalg.norm(proj - np.asarray([px, py], dtype=np.float64), axis=1)
    return float(np.min(dist))


# ---------------------------------------------------------------------------
# 语义地图只读适配层
# ---------------------------------------------------------------------------


def _first_2d_array(obj: Any, names: Sequence[str]) -> np.ndarray | None:
    """按优先级读取第一个二维数组属性；允许无参 getter 方法。"""
    for name in names:
        if not hasattr(obj, name):
            continue
        value = getattr(obj, name)
        if callable(value):
            try:
                sig = inspect.signature(value)
                required = [
                    p
                    for p in sig.parameters.values()
                    if p.default is inspect.Parameter.empty
                    and p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                ]
                if required:
                    continue
                value = value()
            except (TypeError, ValueError, RuntimeError):
                continue
        if value is None:
            continue
        try:
            arr = np.asarray(value)
        except (TypeError, ValueError):
            continue
        if arr.ndim == 2 and arr.size > 0:
            return arr
    return None


def _as_bool_mask(array: np.ndarray | None) -> np.ndarray | None:
    if array is None:
        return None
    if array.dtype == np.bool_:
        return np.ascontiguousarray(array, dtype=bool)
    try:
        arr = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return np.ascontiguousarray(np.nan_to_num(arr, nan=0.0) != 0.0, dtype=bool)


def _attr_float(obj: Any, names: Sequence[str]) -> float | None:
    for name in names:
        if not hasattr(obj, name):
            continue
        try:
            value = float(getattr(obj, name))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            return value
    return None


def _attr_xy(obj: Any, names: Sequence[str]) -> tuple[float, float] | None:
    for name in names:
        if not hasattr(obj, name):
            continue
        parsed = _finite_xy(getattr(obj, name))
        if parsed is not None:
            return parsed
    return None


class _GridAccess:
    """对 ``TraversabilityGrid``（以及测试桩）的宽松只读访问器。

    真实网格可能存在 ``labels`` / ``class_grid`` / ``road_mask`` / ``cost``
    等不同命名，也可能只提供 ``world_to_grid`` / ``grid_to_world`` 方法。
    本适配层统一转换为 ``(row=y, col=x)`` 的数组索引，从而让语义目的地解析
    与路径合法性检查可以脱离具体实现复用。坐标映射优先使用方法，其次使用
    ``x_coords/y_coords``，最后使用 ``origin_xy + resolution_m``。
    """

    _LABEL_KEYS = ("semantic_id", "labels")
    _COST_KEYS = ("cost",)
    _ROAD_KEYS = ("road_mask",)
    _TRAV_KEYS = ("traversable",)
    _UNKNOWN_KEYS = ("unknown_mask", "unknown")

    def __init__(self, grid: Any) -> None:
        self.grid = grid
        self.labels = _first_2d_array(grid, self._LABEL_KEYS)
        self.cost = _first_2d_array(grid, self._COST_KEYS)
        self.road = _as_bool_mask(_first_2d_array(grid, self._ROAD_KEYS))
        self.traversable = _as_bool_mask(_first_2d_array(grid, self._TRAV_KEYS))
        self.unknown = _as_bool_mask(_first_2d_array(grid, self._UNKNOWN_KEYS))

        if self.road is None and self.labels is not None:
            try:
                self.road = np.ascontiguousarray(self.labels == _ROAD_LABEL)
            except (TypeError, ValueError):
                self.road = None

        if self.traversable is None and self.cost is not None:
            lethal = _attr_float(
                grid, ("lethal_cost", "obstacle_cost", "max_traversable_cost")
            )
            if lethal is None:
                lethal = 100.0
            try:
                cost = np.asarray(self.cost, dtype=np.float64)
                self.traversable = np.ascontiguousarray(
                    np.isfinite(cost) & (cost < lethal)
                )
            except (TypeError, ValueError):
                self.traversable = None

        if self.traversable is None and self.road is not None:
            # 没有独立可通行层时，Road(1) 即最小安全通行集合。
            self.traversable = self.road

        if self.unknown is None and self.labels is not None:
            try:
                self.unknown = np.ascontiguousarray(
                    self.labels == _UNKNOWN_LABEL
                )
            except (TypeError, ValueError):
                self.unknown = None

        self.shape = self._infer_shape()
        self.resolution = _attr_float(
            grid,
            (
                "resolution_m",
                "resolution",
                "cell_size_m",
                "cell_size",
                "res_m",
                "grid_resolution",
            ),
        )
        self.origin_xy = _attr_xy(
            grid,
            (
                "origin_xy",
                "map_origin",
                "world_origin",
                "origin_m",
                "bounds_min",
                "min_xy",
                "origin",
            ),
        )
        self.x_coords = _first_1d_array(
            grid, ("x_coords", "xs", "cell_centers_x", "grid_x", "x_centers")
        )
        self.y_coords = _first_1d_array(
            grid, ("y_coords", "ys", "cell_centers_y", "grid_y", "y_centers")
        )

        if self.resolution is None and self.x_coords is not None:
            if self.x_coords.size >= 2:
                res = float(np.median(np.abs(np.diff(self.x_coords))))
                if math.isfinite(res) and res > _EPS:
                    self.resolution = res
        if self.resolution is None and self.y_coords is not None:
            if self.y_coords.size >= 2:
                res = float(np.median(np.abs(np.diff(self.y_coords))))
                if math.isfinite(res) and res > _EPS:
                    self.resolution = res

        if self.origin_xy is None:
            if self.x_coords is not None and self.y_coords is not None:
                if self.x_coords.size and self.y_coords.size:
                    self.origin_xy = (
                        float(self.x_coords[0]),
                        float(self.y_coords[0]),
                    )
            elif self.shape is not None:
                origin = _attr_xy(grid, ("origin_xy", "origin", "min_xy"))
                if origin is not None:
                    self.origin_xy = origin

        self._world_to_grid = getattr(grid, "world_to_grid", None)
        if not callable(self._world_to_grid):
            self._world_to_grid = getattr(grid, "world_to_cell", None)
        self._grid_to_world = getattr(grid, "grid_to_world", None)
        if not callable(self._grid_to_world):
            self._grid_to_world = getattr(grid, "cell_to_world", None)

    # -- 几何属性 ---------------------------------------------------------

    def _infer_shape(self) -> tuple[int, int] | None:
        for arr in (
            self.labels,
            self.traversable,
            self.road,
            self.unknown,
            self.cost,
        ):
            if arr is not None and arr.ndim == 2:
                return int(arr.shape[0]), int(arr.shape[1])
        raw = getattr(self.grid, "shape", None)
        if raw is not None:
            try:
                seq = tuple(int(v) for v in np.asarray(raw).ravel()[:2])
            except (TypeError, ValueError):
                seq = ()
            if len(seq) == 2 and seq[0] > 0 and seq[1] > 0:
                return seq
        return None

    @property
    def geometry_ready(self) -> bool:
        if self.shape is None:
            return False
        if self.x_coords is not None and self.y_coords is not None:
            return True
        return (
            self.resolution is not None
            and self.resolution > _EPS
            and self.origin_xy is not None
        )

    def _in_bounds(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        if self.shape is None:
            return np.zeros(rows.shape, dtype=bool)
        return (
            (rows >= 0)
            & (rows < self.shape[0])
            & (cols >= 0)
            & (cols < self.shape[1])
        )

    # -- 坐标映射 ---------------------------------------------------------

    def world_to_cells(self, points: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        if pts.ndim != 2 or pts.shape[0] == 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, np.zeros(0, dtype=bool)
        xy = pts[:, :2]
        n = xy.shape[0]
        rows = np.full(n, -1, dtype=np.int64)
        cols = np.full(n, -1, dtype=np.int64)

        if callable(self._world_to_grid):
            for i in range(n):
                try:
                    result = self._world_to_grid(float(xy[i, 0]), float(xy[i, 1]))
                except (TypeError, ValueError, RuntimeError):
                    try:
                        result = self._world_to_grid((float(xy[i, 0]), float(xy[i, 1])))
                    except (TypeError, ValueError, RuntimeError):
                        continue
                rc = self._parse_cell_pair(result)
                if rc is None:
                    continue
                col, row = rc
                rows[i], cols[i] = row, col
        elif self.x_coords is not None and self.y_coords is not None:
            cols = _nearest_index(self.x_coords, xy[:, 0])
            rows = _nearest_index(self.y_coords, xy[:, 1])
        elif self.geometry_ready:
            assert self.origin_xy is not None and self.resolution is not None
            cols = np.floor(
                (xy[:, 0] - float(self.origin_xy[0])) / float(self.resolution)
            ).astype(np.int64)
            rows = np.floor(
                (xy[:, 1] - float(self.origin_xy[1])) / float(self.resolution)
            ).astype(np.int64)

        valid = self._in_bounds(rows, cols)
        return rows, cols, valid

    def _parse_cell_pair(self, result: Any) -> tuple[int, int] | None:
        if result is None:
            return None
        if isinstance(result, Mapping):
            col = result.get("col", result.get("gx", result.get("x")))
            row = result.get("row", result.get("gy", result.get("y")))
            if col is None or row is None:
                return None
            try:
                return int(col), int(row)
            except (TypeError, ValueError):
                return None
        try:
            arr = np.asarray(result).ravel()
        except (TypeError, ValueError):
            return None
        if arr.size < 2:
            return None
        try:
            col, row = int(arr[0]), int(arr[1])
        except (TypeError, ValueError):
            return None
        # 兼容少量返回 (row, col) 的实现：若第一维超出列数而第二维不超出，
        # 则交换。两者都合法时按主流 (col, row) 约定解释。
        if self.shape is not None:
            ny, nx = self.shape
            if not (0 <= col < nx) and (0 <= col < ny) and (0 <= row < nx):
                col, row = row, col
        return col, row

    def cells_to_world(self, rows: Any, cols: Any) -> tuple[np.ndarray, np.ndarray]:
        rr = np.asarray(rows, dtype=np.int64).ravel()
        cc = np.asarray(cols, dtype=np.int64).ravel()
        if self.x_coords is not None and self.y_coords is not None:
            safe_c = np.clip(cc, 0, max(0, self.x_coords.size - 1))
            safe_r = np.clip(rr, 0, max(0, self.y_coords.size - 1))
            return (
                np.asarray(self.x_coords[safe_c], dtype=np.float64),
                np.asarray(self.y_coords[safe_r], dtype=np.float64),
            )
        if self.geometry_ready:
            assert self.origin_xy is not None and self.resolution is not None
            x = float(self.origin_xy[0]) + (cc.astype(np.float64) + 0.5) * float(
                self.resolution
            )
            y = float(self.origin_xy[1]) + (rr.astype(np.float64) + 0.5) * float(
                self.resolution
            )
            return x, y
        return np.zeros(rr.shape, dtype=np.float64), np.zeros(
            rr.shape, dtype=np.float64
        )

    def mask_values(
        self, mask: np.ndarray | None, rows: np.ndarray, cols: np.ndarray
    ) -> np.ndarray | None:
        if mask is None or self.shape is None:
            return None
        valid = self._in_bounds(rows, cols)
        out = np.zeros(rows.shape, dtype=bool)
        if np.any(valid):
            out[valid] = mask[rows[valid], cols[valid]]
        return out

    def cells_in_bounds(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        return self._in_bounds(rows, cols)


def _first_1d_array(obj: Any, names: Sequence[str]) -> np.ndarray | None:
    for name in names:
        if not hasattr(obj, name):
            continue
        try:
            arr = np.asarray(getattr(obj, name), dtype=np.float64).ravel()
        except (TypeError, ValueError):
            continue
        if arr.size >= 1 and np.isfinite(arr).all():
            return arr
    return None


def _nearest_index(coords: np.ndarray, values: np.ndarray) -> np.ndarray:
    """在单调或近似单调的坐标轴上找最近索引（无需严格有序）。"""
    coords = np.asarray(coords, dtype=np.float64).ravel()
    values = np.asarray(values, dtype=np.float64).ravel()
    if coords.size == 0:
        return np.zeros(values.shape, dtype=np.int64)
    if coords.size == 1:
        return np.zeros(values.shape, dtype=np.int64)
    if np.all(np.diff(coords) >= 0):
        pos = np.searchsorted(coords, values)
        left = np.clip(pos - 1, 0, coords.size - 1)
        right = np.clip(pos, 0, coords.size - 1)
        choose_left = np.abs(values - coords[left]) <= np.abs(values - coords[right])
        return np.where(choose_left, left, right).astype(np.int64)
    # 非单调坐标轴（罕见）：逐点最近邻，路径点数通常很小。
    return np.abs(values[:, None] - coords[None, :]).argmin(axis=1).astype(np.int64)


def _erode_mask(mask: np.ndarray, iterations: int) -> np.ndarray:
    """用 4 邻域腐蚀给出“离障碍至少 N 格”的安全种子。"""
    current = np.ascontiguousarray(mask, dtype=bool)
    for _ in range(max(0, int(iterations))):
        padded = np.pad(current, 1, mode="constant", constant_values=False)
        current = (
            padded[1:-1, 1:-1]
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
    return current


def _safe_base_mask(view: _GridAccess) -> np.ndarray | None:
    """构造“道路 ∩ 可通行”的安全候选集，逐级放宽腐蚀半径。"""
    road = view.road
    trav = view.traversable
    if road is not None and trav is not None:
        base = road & trav
    elif road is not None:
        base = road
    elif trav is not None:
        base = trav
    else:
        return None
    if not np.any(base):
        return None
    return base


def _safe_mask(view: _GridAccess) -> np.ndarray | None:
    base = _safe_base_mask(view)
    if base is None:
        return None
    # 0.20 m 栅格下机器人半径约 2.7 格，优先选离障碍 2 格以上的点；
    # 窄路/稀疏地图上逐级退让，保证仍有可行目标。
    for iterations in (2, 1, 0):
        eroded = _erode_mask(base, iterations)
        if np.any(eroded):
            return eroded
    return base


def _mask_world(
    view: _GridAccess, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = np.nonzero(mask)
    wx, wy = view.cells_to_world(rows, cols)
    return rows, cols, wx, wy


def _nearest_in_mask(
    view: _GridAccess,
    target_xy: tuple[float, float],
    mask: np.ndarray,
    max_dist_m: float | None = None,
) -> tuple[tuple[float, float], float] | None:
    rows, cols, wx, wy = _mask_world(view, mask)
    if rows.size == 0:
        return None
    d2 = (wx - float(target_xy[0])) ** 2 + (wy - float(target_xy[1])) ** 2
    idx = int(np.argmin(d2))
    dist = float(math.sqrt(float(d2[idx])))
    if max_dist_m is not None and dist > float(max_dist_m) + _EPS:
        return None
    return (float(wx[idx]), float(wy[idx])), dist


def _shift_mask(mask: np.ndarray, dr: int, dc: int) -> np.ndarray:
    out = np.zeros_like(mask, dtype=bool)
    ny, nx = mask.shape
    r0, r1 = max(0, dr), min(ny, ny + dr)
    c0, c1 = max(0, dc), min(nx, nx + dc)
    if r0 >= r1 or c0 >= c1:
        return out
    out[r0:r1, c0:c1] = mask[r0 - dr : r1 - dr, c0 - dc : c1 - dc]
    return out


def _intersection_mask(view: _GridAccess) -> np.ndarray | None:
    road = view.road
    if road is None:
        return None
    res = view.resolution if view.resolution is not None else 0.2
    k = max(1, int(round(1.0 / max(res, 0.05))))
    up = _shift_mask(road, -k, 0)
    down = _shift_mask(road, k, 0)
    left = _shift_mask(road, 0, -k)
    right = _shift_mask(road, 0, k)
    cross = road & ((up | down) & (left | right))
    trav = view.traversable
    if trav is not None:
        cross = cross & trav
    return cross


def _grid_start_xy(grid: Any) -> tuple[float, float] | None:
    if grid is None:
        return None
    parsed = _attr_xy(
        grid,
        (
            "start_xy",
            "home_xy",
            "mission_start_xy",
            "start_position",
            "start_point",
            "home",
        ),
    )
    return parsed


# ---------------------------------------------------------------------------
# 自然语言目的地解析
# ---------------------------------------------------------------------------

_COORD_PATTERNS = (
    # "(42, 44)" / "[42.0, 44.0]"
    re.compile(
        r"[\(\[]\s*(-?\d+(?:\.\d+)?)\s*[,，;；]\s*(-?\d+(?:\.\d+)?)\s*[\)\]]"
    ),
    # "x=42 y=44" / "x:42, y:44"
    re.compile(
        r"x\s*[=:：]\s*(-?\d+(?:\.\d+)?)\s*[,，;；\s]+\s*"
        r"y\s*[=:：]\s*(-?\d+(?:\.\d+)?)"
    ),
    # "go to 42 44" / "前往 42 44" / "导航到 (42 44)"
    re.compile(
        r"(?:go\s*to|goto|前往|导航到|开到|驶向|去往|到达|抵达|去)\s*[\(\[]?\s*"
        r"(-?\d+(?:\.\d+)?)\s*[,，;；\s]\s*(-?\d+(?:\.\d+)?)"
    ),
    # "42,44" / "42，44"
    re.compile(r"(-?\d+(?:\.\d+)?)\s*[,，;；]\s*(-?\d+(?:\.\d+)?)"),
    # "42 44"（纯数字对）
    re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$"),
)


def _parse_coordinate_pair(text: str) -> tuple[float, float] | None:
    for pattern in _COORD_PATTERNS:
        match = pattern.search(text)
        if match is None:
            continue
        try:
            x = float(match.group(1))
            y = float(match.group(2))
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            return x, y
    return None


def _direction_from_text(text: str) -> tuple[str, float, float] | None:
    """返回 ``(中文名, dx, dy)``；方位按 x 东、y 北。"""
    if ("东" in text) or re.search(r"\beast\b", text):
        return "东", 1.0, 0.0
    if ("西" in text) or re.search(r"\bwest\b", text):
        return "西", -1.0, 0.0
    if ("北" in text) or re.search(r"\bnorth\b", text):
        return "北", 0.0, 1.0
    if ("南" in text) or re.search(r"\bsouth\b", text):
        return "南", 0.0, -1.0
    return None


def _resolve_semantic_phrase(
    text: str, grid: Any, ugv_xy: tuple[float, float]
) -> tuple[tuple[float, float] | None, str]:
    view = _GridAccess(grid) if grid is not None else None
    if view is None:
        return None, "缺少语义地图，无法解析语义目的地"
    if not view.geometry_ready:
        return None, "语义地图缺少分辨率/原点信息，无法解析语义目的地"

    safe = _safe_mask(view)
    if safe is None:
        return None, "语义地图中没有可通行的 Road(1) 栅格"

    # 回到起点：优先读取地图显式起点字段，否则使用地图原点 (0, 0)。
    if any(
        token in text
        for token in (
            "回到起点",
            "返回起点",
            "回起点",
            "返航",
            "起点",
            "back to start",
            "return to start",
            "start point",
            "home",
        )
    ):
        start = _grid_start_xy(grid)
        if start is None:
            start = (0.0, 0.0)
        snapped = _nearest_in_mask(view, start, safe, max_dist_m=None)
        if snapped is not None:
            (gx, gy), dist = snapped
            reason = "语义目的地：回到起点"
            if dist > 1e-6:
                reason += f"（吸附至最近安全道路 {dist:.2f} m）"
            return (gx, gy), reason
        return start, "语义目的地：回到起点（地图原点）"

    rows, cols, wx, wy = _mask_world(view, safe)
    if wx.size == 0:
        return None, "语义地图中没有安全可通行目标"

    # 最远道路：以欧氏距离选离 UGV 最远的 Road(1) 安全栅格。
    if ("最远" in text) or re.search(r"\b(farthest|furthest)\b", text):
        d2 = (wx - float(ugv_xy[0])) ** 2 + (wy - float(ugv_xy[1])) ** 2
        idx = int(np.argmax(d2))
        return (float(wx[idx]), float(wy[idx])), "语义目的地：最远道路"

    # 路口：道路四邻域同时存在横向与纵向道路的栅格。
    if any(
        token in text
        for token in ("路口", "交叉口", "丁字路口", "十字路口", "intersection")
    ) or re.search(r"\b(junction|crossing)\b", text):
        inter = _intersection_mask(view)
        if inter is not None:
            inter_safe = inter & safe
            if not np.any(inter_safe):
                inter_safe = inter
            snapped = _nearest_in_mask(view, ugv_xy, inter_safe, max_dist_m=None)
            if snapped is not None:
                (gx, gy), _ = snapped
                return (gx, gy), "语义目的地：前方路口"
        snapped = _nearest_in_mask(view, ugv_xy, safe, max_dist_m=None)
        if snapped is not None:
            return snapped[0], "语义目的地：前方路口（未检出交叉口，选最近道路）"

    direction = _direction_from_text(text)
    if direction is not None:
        name, dx, dy = direction
        proj = wx * dx + wy * dy
        hi = float(np.max(proj))
        lo = float(np.min(proj))
        span = max(hi - lo, 1e-6)
        # 取该方向最外侧约 12% 的带状区域，再在其中选离 UGV 最近的点，
        # 避免总是吸附到地图最边缘不可达的角落。
        band = proj >= hi - max(1.5, 0.12 * span)
        if not np.any(band):
            band = np.ones(proj.shape, dtype=bool)
        idxs = np.nonzero(band)[0]
        d2 = (wx[idxs] - float(ugv_xy[0])) ** 2 + (
            wy[idxs] - float(ugv_xy[1])
        ) ** 2
        idx = int(idxs[int(np.argmin(d2))])
        return (float(wx[idx]), float(wy[idx])), f"语义目的地：{name}侧主路"

    # 前方/主路/道路等通用语义：选最近的安全 Road(1) 栅格。
    if any(
        token in text
        for token in (
            "前方",
            "主路",
            "道路",
            "路面",
            "路上",
            "ahead",
            "main road",
            "road",
            "street",
        )
    ):
        snapped = _nearest_in_mask(view, ugv_xy, safe, max_dist_m=None)
        if snapped is not None:
            (gx, gy), dist = snapped
            reason = "语义目的地：前方主路"
            if "最" not in text and dist > 30.0:
                reason = "语义目的地：最近道路"
            return (gx, gy), reason

    return None, "未识别到目的地语义（支持坐标、方位、最远道路、路口、回到起点）"


def resolve_ugv_mission_goal(
    mission_text: str, grid: Any, ugv_xy: tuple[float, float]
) -> tuple[tuple[float, float] | None, str]:
    """把任务文本解析为 UGV 世界系目标点。

    支持两类输入：

    * 直接坐标：``"42,44"``、``"(42, 44)"``、``"前往 x=42 y=44"``、
      ``"go to 42 44"`` 等；
    * 语义/方位短语：``"东/西/南/北侧主路"``、``"最远道路"``、
      ``"前方路口"``、``"回到起点"`` 等。语义目标只在 ``grid`` 的
      Road(1) ∩ 可通行栅格中选取，并优先使用腐蚀后的安全种子；找不到
      安全点时会逐级放宽，而不是把车导向建筑/植被/未知区。

    Returns:
        ``((gx, gy), reason)``；无法解析时返回 ``(None, reason)``。
    """
    text = str(mission_text or "").strip()
    if not text:
        return None, "任务文本为空"

    try:
        ux, uy = float(ugv_xy[0]), float(ugv_xy[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("ugv_xy 需要 (x, y) 两个数值") from exc
    if not (math.isfinite(ux) and math.isfinite(uy)):
        raise ValueError("ugv_xy 必须为有限数值")

    lower = text.lower()
    coord = _parse_coordinate_pair(lower)
    if coord is not None:
        if grid is None:
            return coord, "直接坐标目标"
        view = _GridAccess(grid)
        if not view.geometry_ready:
            return coord, "直接坐标目标（地图缺少几何信息，未做范围校验）"
        rows, cols, valid = view.world_to_cells(np.asarray([coord], dtype=np.float64))
        if bool(valid[0]):
            return coord, "直接坐标目标"
        # 坐标落在栅格范围外时，只在 goal_snap_max_m 默认 4 m 内吸附，
        # 超出的显式坐标视为越界，避免静默把任务改到很远的位置。
        safe = _safe_mask(view)
        if safe is not None:
            snapped = _nearest_in_mask(view, coord, safe, max_dist_m=4.0)
            if snapped is not None:
                (gx, gy), dist = snapped
                return (
                    (float(gx), float(gy)),
                    f"坐标超出地图范围，已吸附至最近安全道路 {dist:.2f} m",
                )
        return None, "坐标超出语义地图范围且 4 m 内无可通行栅格"

    try:
        return _resolve_semantic_phrase(lower, grid, (ux, uy))
    except (ValueError, TypeError, RuntimeError) as exc:
        return None, f"语义目的地解析失败: {exc}"


# ---------------------------------------------------------------------------
# 规划器返回值归一化
# ---------------------------------------------------------------------------


@dataclass
class _NormalizedPlan:
    """不同规划器返回值的统一视图；``plan_result`` 本身仍原样返回给调用方。"""

    success: bool
    path: np.ndarray
    unknown_ratio: float | None
    road_ratio: float | None
    reason: str
    scout_target_xy: tuple[float, float] | None


def _get_result_field(result: Any, names: Sequence[str]) -> Any:
    if result is None:
        return None
    if isinstance(result, Mapping):
        for name in names:
            if name in result and result[name] is not None:
                return result[name]
        return None
    for name in names:
        if hasattr(result, name):
            value = getattr(result, name)
            if value is not None:
                return value
    return None


def _path_like(value: Any) -> bool:
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError):
        return False
    if arr.ndim == 1:
        return arr.size == 2
    return arr.ndim == 2 and arr.shape[1] >= 2 and arr.shape[0] > 0


def _normalize_plan_result(result: Any) -> _NormalizedPlan:
    """兼容 ``PlanResult`` 对象、dict、ndarray 以及 ``(path, info)`` 元组。"""
    path_value: Any = None
    info: Any = result

    if isinstance(result, tuple) and len(result) == 2:
        first, second = result
        if _path_like(first):
            path_value, info = first, second
        elif _path_like(second):
            path_value, info = second, first
        elif isinstance(second, Mapping):
            info = second
    elif isinstance(result, np.ndarray):
        path_value, info = result, None
    elif isinstance(result, (list, tuple)) and result and _path_like(result):
        path_value, info = result, None

    if path_value is None:
        path_value = _get_result_field(
            info,
            (
                "smooth_path_xy",
                "raw_path_xy",
                "path",
                "path_xy",
                "waypoints",
                "points",
                "plan",
            ),
        )
    path = _as_path(path_value)

    success_raw = _get_result_field(
        info, ("success", "ok", "found", "valid", "reached")
    )
    if success_raw is None:
        success = path.shape[0] > 0
    else:
        success = bool(success_raw) and path.shape[0] > 0
    if path.shape[0] > 0 and success_raw is False:
        success = False

    unknown_raw = _get_result_field(
        info,
        (
            "unknown_ratio",
            "unknown_path_ratio",
            "path_unknown_ratio",
            "unknown_fraction",
        ),
    )
    road_raw = _get_result_field(
        info,
        ("road_ratio", "road_path_ratio", "path_road_ratio", "road_fraction"),
    )
    try:
        unknown = None if unknown_raw is None else _clamp01(float(unknown_raw))
    except (TypeError, ValueError):
        unknown = None
    try:
        road = None if road_raw is None else _clamp01(float(road_raw))
    except (TypeError, ValueError):
        road = None

    reason_raw = _get_result_field(info, ("reason", "message", "error", "detail"))
    reason = str(reason_raw) if reason_raw is not None else ""
    if not reason and not success:
        reason = "语义规划器未找到可行路径"

    target_raw = _get_result_field(
        info,
        (
            "scout_target_xy",
            "unknown_cluster_xy",
            "target_xy",
            "unknown_goal_xy",
            "blind_spot_xy",
        ),
    )
    target = _finite_xy(target_raw)
    if target is None:
        centroids = _get_result_field(info, ("unknown_centroids_xy",))
        if isinstance(centroids, (list, tuple)) and len(centroids) > 0:
            target = _finite_xy(centroids[0])

    return _NormalizedPlan(
        success=bool(success),
        path=path,
        unknown_ratio=unknown,
        road_ratio=road,
        reason=reason,
        scout_target_xy=target,
    )