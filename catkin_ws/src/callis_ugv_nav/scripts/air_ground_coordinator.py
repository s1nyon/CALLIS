#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""空地协同导航状态机（[low-alt] 专属，纯 Python + NumPy，零 rospy 依赖）。

本模块把同目录的三个离线算法组件串成一个可复用的调度器：

* :mod:`traversability_grid`：``0.08 m`` 三维语义点云 → 2.5D 语义可通行代价图；
* :mod:`semantic_planner`：语义加权 A* / 路径平滑与盲区比例评估；
* :mod:`ugv_controller`：Pure Pursuit + 2D 激光护盾底盘控制器。

调度器本身不做 ROS I/O，也不构造任何 ROS 消息。ROS 节点只负责：

1. 把 ``/callis/live/semantic_map`` 解包成 ``xyz + labels`` 后调用
   :meth:`AirGroundCoordinator.update_map`；
2. 把 ``/callis/ugv/pose``、``/front/scan`` 与位姿传入
   :meth:`AirGroundCoordinator.step`；
3. 将返回的 ``cmd`` 发布到 ``/cmd_vel``；
4. 若 ``scout_mission_request`` 非空，将其发布到
   ``/callis/active_recon/mission``，由 ``callis_active_recon`` 执行 UAV
   前出补扫。

核心状态机::

    IDLE ──set_goal──▶ PLANNING ──plan_ok──▶ NAVIGATING ──arrived──▶ ARRIVED
                          │                     │
                          │                     ├─unknown_ratio>阈值──▶ WAITING_UAV_SCOUT
                          │                     │                         │
                          │                     │                         └─地图更新/超时──▶ NAVIGATING
                          │                     └─blocked/stuck/path_invalid──▶ PLANNING（节流）
                          └─plan_fail──▶ FAILED

``stop`` 随时进入 ``STOPPED``，``resume`` 恢复之前的运行态，``return_start``
以首次观测到的 UGV 位姿（或地图提供的 ``start_xy``）为新目标重新规划。

坐标约定与 ``ugv_controller`` 保持一致：``pose_xyyaw = (x, y, yaw)``，
``x`` 向前、``y`` 向左、``yaw`` 绕 ``+z`` 逆时针，单位 m / rad / s。
语义类别严格采用 ``semantic_classes_v1.json``：0=Unknown、1=Road。
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import math
import os
import re
import sys
from dataclasses import dataclass, field, fields
from typing import Any, Mapping, Sequence

import numpy as np

# 直接作为脚本/被节点 import 时都保证能加载同目录的 ugv_controller.py。
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

try:  # pragma: no cover - 正常 ROS/测试环境走第一条分支
    from .ugv_controller import (  # type: ignore[import-not-found]
        ControlCommand,
        ControllerConfig,
        LidarScanSummary,
        UgvPathController,
    )
except ImportError:  # pragma: no cover
    from ugv_controller import (  # type: ignore[no-redef]
        ControlCommand,
        ControllerConfig,
        LidarScanSummary,
        UgvPathController,
    )

__all__ = [
    "STATE_IDLE",
    "STATE_PLANNING",
    "STATE_WAITING_UAV_SCOUT",
    "STATE_NAVIGATING",
    "STATE_ARRIVED",
    "STATE_FAILED",
    "STATE_STOPPED",
    "CoordinatorConfig",
    "CoordinatorStepOutput",
    "AirGroundCoordinator",
    "resolve_ugv_mission_goal",
]

_EPS = 1e-9
_INF = math.inf

STATE_IDLE = "IDLE"
STATE_PLANNING = "PLANNING"
STATE_WAITING_UAV_SCOUT = "WAITING_UAV_SCOUT"
STATE_NAVIGATING = "NAVIGATING"
STATE_ARRIVED = "ARRIVED"
STATE_FAILED = "FAILED"
STATE_STOPPED = "STOPPED"

_ALL_STATES = frozenset(
    {
        STATE_IDLE,
        STATE_PLANNING,
        STATE_WAITING_UAV_SCOUT,
        STATE_NAVIGATING,
        STATE_ARRIVED,
        STATE_FAILED,
        STATE_STOPPED,
    }
)

_ROAD_LABEL = 1
_UNKNOWN_LABEL = 0


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


@dataclass
class CoordinatorConfig:
    """空地协同调度参数（时间单位 s，距离单位 m，比例单位 1）。

    ``from_dict`` 与 ``ControllerConfig.from_dict`` 风格一致：忽略未知键与
    ``None``，数值键统一转 ``float``，``enable_uav_scout`` 额外接受
    ``bool`` / ``0/1`` / ``"true"`` / ``"false"`` 等常见写法。
    """

    scout_unknown_ratio_threshold: float = 0.25
    scout_wait_timeout_s: float = 45.0
    scout_mission_budget_s: float = 60.0
    replan_min_interval_s: float = 1.5
    dynamic_obstacle_ttl_s: float = 6.0
    goal_snap_max_m: float = 4.0
    enable_uav_scout: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= self.scout_unknown_ratio_threshold <= 1.0):
            raise ValueError("scout_unknown_ratio_threshold 必须位于 [0, 1]")
        if self.scout_wait_timeout_s <= 0.0:
            raise ValueError("scout_wait_timeout_s 必须为正数")
        if self.scout_mission_budget_s <= 0.0:
            raise ValueError("scout_mission_budget_s 必须为正数")
        if self.replan_min_interval_s < 0.0:
            raise ValueError("replan_min_interval_s 不能为负")
        if self.dynamic_obstacle_ttl_s < 0.0:
            raise ValueError("dynamic_obstacle_ttl_s 不能为负")
        if self.goal_snap_max_m < 0.0:
            raise ValueError("goal_snap_max_m 不能为负")

    @classmethod
    def from_dict(cls, data: Mapping[str, object] | None) -> "CoordinatorConfig":
        """从映射构造配置；未知键、``None`` 与无法识别的布尔值会被忽略。"""
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(
                f"CoordinatorConfig.from_dict 需要 Mapping，得到 {type(data)!r}"
            )

        allowed = {f.name for f in fields(cls)}
        kwargs: dict[str, object] = {}
        for name, value in data.items():
            if name not in allowed or value is None:
                continue
            if name == "enable_uav_scout":
                parsed = _as_optional_bool(value)
                if parsed is not None:
                    kwargs[name] = parsed
                continue
            try:
                kwargs[name] = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"配置项 {name!r} 不是合法数值: {value!r}") from exc
        return cls(**kwargs)  # type: ignore[arg-type]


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


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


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
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _polyline_length(path: np.ndarray) -> float:
    if path.ndim != 2 or path.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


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

    _LABEL_KEYS = (
        "labels",
        "class_grid",
        "class_map",
        "semantic_labels",
        "semantic_grid",
        "semantic",
        "label_grid",
        "category_grid",
        "categories",
        "grid",
    )
    _COST_KEYS = (
        "cost",
        "cost_map",
        "costs",
        "traversability_cost",
        "traversal_cost",
    )
    _ROAD_KEYS = ("road_mask", "road", "roads", "is_road")
    _TRAV_KEYS = (
        "traversable",
        "traversable_mask",
        "passable",
        "passable_mask",
        "free_mask",
        "navigable",
        "navigable_mask",
        "walkable",
    )
    _UNKNOWN_KEYS = ("unknown_mask", "unknown", "unknown_cells", "unobserved")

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
# 单步输出
# ---------------------------------------------------------------------------


@dataclass
class CoordinatorStepOutput:
    """一次 :meth:`AirGroundCoordinator.step` 的完整输出。"""

    cmd: ControlCommand
    replanned: bool = False
    plan_result: Any | None = None
    scout_mission_request: dict | None = None
    status: dict = field(default_factory=dict)


@dataclass
class _NormalizedPlan:
    """不同规划器返回值的统一视图；``plan_result`` 本身仍原样返回给调用方。"""

    success: bool
    path: np.ndarray
    unknown_ratio: float | None
    road_ratio: float | None
    reason: str
    scout_target_xy: tuple[float, float] | None


# ---------------------------------------------------------------------------
# 协同状态机
# ---------------------------------------------------------------------------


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


class AirGroundCoordinator:
    """UGV 语义导航 + UAV 盲区补扫的空地协同状态机。

    所有与 ROS 相关的 I/O 都在节点层；本类只消费纯 NumPy 数组/字典，返回
    :class:`CoordinatorStepOutput`。``traversability_grid`` 与
    ``semantic_planner`` 采用惰性导入：构造协调器不要求两个模块已经可导入，
    真正执行 ``step`` 时才加载，从而便于离线单测和渐进式集成。
    """

    def __init__(
        self,
        trav_cfg: Any,
        plan_cfg: Any,
        ctrl_cfg: Any,
        coord_cfg: Any,
    ) -> None:
        self.coord_cfg = CoordinatorConfig.from_dict(coord_cfg)
        self.ctrl_cfg = ControllerConfig.from_dict(ctrl_cfg)
        self.controller = UgvPathController(self.ctrl_cfg)

        # 网格/规划器配置在首次需要时与对应模块一起归一化，避免模块尚未
        # 落盘时构造协调器就失败。
        self._trav_cfg_raw = trav_cfg
        self._plan_cfg_raw = plan_cfg
        self._trav_cfg: Any = trav_cfg
        self._plan_cfg: Any = plan_cfg
        self._trav_mod: Any | None = None
        self._plan_mod: Any | None = None
        self._modules_ready = False

        self._state = STATE_IDLE
        self._resume_state = STATE_IDLE
        self._goal_xy: tuple[float, float] | None = None
        self._requested_goal_xy: tuple[float, float] | None = None
        self._mission_text = ""
        self._reason = "初始化完成"

        self._pose_xyyaw: tuple[float, float, float] | None = None
        self._start_xy: tuple[float, float] | None = None
        self._travel_m = 0.0
        self._arrived = False

        self._grid: Any | None = None
        self._grid_revision = 0
        self._grid_view: _GridAccess | None = None
        self._last_grid_rebuild_s: float | None = None
        self._map_points: np.ndarray | None = None
        self._map_labels: np.ndarray | None = None
        self._map_dirty = False
        self._dynamic_dirty = False
        self._last_map_update_s: float | None = None

        self._path = np.zeros((0, 2), dtype=np.float64)
        self._path_map_revision = -1
        self._plan_result: Any | None = None
        self._plan_unknown_ratio = 0.0
        self._plan_road_ratio = 0.0
        self._replan_needed = False
        self._last_plan_attempt_s: float | None = None
        self._mission_start_s: float | None = None
        self._replan_count = 0

        self._dynamic_obstacles: list[tuple[float, float, float]] = []
        self._min_lidar_m = _INF
        self._mode = STATE_IDLE
        self._prev_ctrl_mode = ""

        self._scout_requests = 0
        self._scout_triggered_for_goal = False
        self._scout_deadline_s: float | None = None
        self._scout_started_s: float | None = None
        self._waiting_grid_revision = -1
        self._last_scout_request: dict | None = None

        self._avoid_events = 0
        self._emergency_stops = 0

        self._uav_status: dict[str, Any] = {}
        self._uav_status_s: float | None = None

    # ------------------------------------------------------------------
    # 模块与配置
    # ------------------------------------------------------------------

    @staticmethod
    def _import_sibling(name: str) -> Any:
        """导入同目录纯 Python 模块；必要时按文件路径显式加载。"""
        try:
            return importlib.import_module(name)
        except ImportError:
            path = os.path.join(_SCRIPT_DIR, f"{name}.py")
            if not os.path.isfile(path):
                raise ImportError(f"无法导入同目录模块 {name!r}: {path} 不存在")
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"无法为 {path} 创建导入 spec")
            module = importlib.util.module_from_spec(spec)
            sys.modules.setdefault(name, module)
            spec.loader.exec_module(module)
            return module

    @staticmethod
    def _coerce_config(value: Any, cls: Any) -> Any:
        if cls is None:
            return value
        if value is None:
            return cls()
        try:
            if isinstance(value, cls):
                return value
        except TypeError:
            pass
        if isinstance(value, Mapping):
            if hasattr(cls, "from_dict"):
                return cls.from_dict(value)
            allowed = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in value.items() if k in allowed})
        # 已是外部构造的配置对象时原样使用。
        return value

    def _ensure_modules(self) -> None:
        if self._modules_ready:
            return
        trav_mod = self._import_sibling("traversability_grid")
        plan_mod = self._import_sibling("semantic_planner")
        self._trav_mod = trav_mod
        self._plan_mod = plan_mod
        self._trav_cfg = self._coerce_config(
            self._trav_cfg_raw, getattr(trav_mod, "TraversabilityConfig", None)
        )
        self._plan_cfg = self._coerce_config(
            self._plan_cfg_raw, getattr(plan_mod, "PlannerConfig", None)
        )
        self._modules_ready = True

    # ------------------------------------------------------------------
    # 公开状态
    # ------------------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    def get_latest_grid(self) -> Any | None:
        return self._grid

    def get_latest_path(self) -> np.ndarray:
        return np.array(self._path, copy=True)

    def get_status(self) -> dict:
        goal = self._goal_xy
        pose = self._pose_xyyaw
        if goal is not None and pose is not None:
            goal_dist = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
        else:
            goal_dist = _INF

        if self._grid is None:
            self._grid_view = None
        elif self._grid_view is None:
            self._grid_view = _GridAccess(self._grid)

        path_length = (
            self.controller.path_length_m
            if self.controller.has_path
            else _polyline_length(self._path)
        )
        return {
            "state": self._state,
            "goal_xy": list(goal) if goal is not None else None,
            "mission_text": self._mission_text,
            "pose_xyyaw": list(pose) if pose is not None else None,
            "goal_dist_m": float(goal_dist),
            "path_length_m": float(path_length),
            "road_ratio": float(_clamp01(self._plan_road_ratio)),
            "unknown_ratio": float(_clamp01(self._plan_unknown_ratio)),
            "min_lidar_m": float(self._min_lidar_m),
            "mode": str(self._mode),
            "replan_count": int(self._replan_count),
            "scout_requests": int(self._scout_requests),
            "avoid_events": int(self._avoid_events),
            "emergency_stops": int(self._emergency_stops),
            "travel_m": float(self._travel_m),
            "arrived": bool(self._arrived or self._state == STATE_ARRIVED),
            "reason": str(self._reason),
            "grid_ready": self._grid is not None,
            "map_revision": int(self._grid_revision),
            "dynamic_obstacle_count": int(len(self._dynamic_obstacles)),
            "scout_pending": self._state == STATE_WAITING_UAV_SCOUT,
        }

    # ------------------------------------------------------------------
    # 目标 / 任务 / 控制命令
    # ------------------------------------------------------------------

    def _snap_goal_if_needed(
        self, goal_xy: tuple[float, float]
    ) -> tuple[tuple[float, float], str]:
        if self._grid is None or self.coord_cfg.goal_snap_max_m <= 0.0:
            return goal_xy, ""
        try:
            view = _GridAccess(self._grid)
            if not view.geometry_ready:
                return goal_xy, ""
            rows, cols, valid = view.world_to_cells(
                np.asarray([goal_xy], dtype=np.float64)
            )
            if bool(valid[0]):
                trav = view.mask_values(view.traversable, rows, cols)
                road = view.mask_values(view.road, rows, cols)
                safe_here = bool(
                    (trav is not None and bool(trav[0]))
                    or (road is not None and bool(road[0]))
                )
                if safe_here:
                    return goal_xy, ""
            safe = _safe_mask(view)
            if safe is None:
                return goal_xy, ""
            snapped = _nearest_in_mask(
                view, goal_xy, safe, max_dist_m=self.coord_cfg.goal_snap_max_m
            )
            if snapped is None:
                return goal_xy, "目标点附近无可通行栅格"
            (gx, gy), dist = snapped
            return (float(gx), float(gy)), f"目标点已吸附至安全道路 {dist:.2f} m"
        except (ValueError, TypeError, RuntimeError) as exc:
            return goal_xy, f"目标吸附跳过: {exc}"

    def set_goal(
        self,
        goal_xy: tuple[float, float],
        mission_text: str = "",
        now_s: float = 0.0,
    ) -> None:
        """设置新的 UGV 目标并重置本目标相关的规划/补扫状态。"""
        try:
            gx, gy = float(goal_xy[0]), float(goal_xy[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError("goal_xy 需要 (x, y) 两个数值") from exc
        if not (math.isfinite(gx) and math.isfinite(gy)):
            raise ValueError("goal_xy 必须为有限数值")

        requested = (gx, gy)
        snapped, snap_reason = self._snap_goal_if_needed(requested)
        self._requested_goal_xy = requested
        self._goal_xy = snapped
        self._mission_text = str(mission_text or "")
        self._state = STATE_PLANNING
        self._resume_state = STATE_PLANNING
        self._arrived = False
        self._path = np.zeros((0, 2), dtype=np.float64)
        self._path_map_revision = -1
        self.controller.reset()
        self._plan_result = None
        self._plan_unknown_ratio = 0.0
        self._plan_road_ratio = 0.0
        self._replan_needed = False
        self._last_plan_attempt_s = None
        self._mission_start_s = None
        self._scout_triggered_for_goal = False
        self._scout_deadline_s = None
        self._scout_started_s = None
        self._waiting_grid_revision = -1
        self._last_scout_request = None
        self._mode = STATE_PLANNING
        if snap_reason:
            self._reason = f"已设置目标 ({gx:.2f}, {gy:.2f})；{snap_reason}"
        elif self._mission_text:
            self._reason = f"已设置任务目标: {self._mission_text}"
        else:
            self._reason = f"已设置目标 ({gx:.2f}, {gy:.2f})"
        del now_s  # 时间基准在首次 step 时建立，保持接口对称

    def submit_mission(self, mission_text: str, now_s: float = 0.0) -> dict:
        """解析自然语言/坐标任务并设目标，返回可直接 JSON 序列化的响应。"""
        text = str(mission_text or "").strip()
        if self._pose_xyyaw is not None:
            ugv_xy = (self._pose_xyyaw[0], self._pose_xyyaw[1])
        else:
            ugv_xy = (0.0, 0.0)

        goal, reason = resolve_ugv_mission_goal(text, self._grid, ugv_xy)
        if goal is None:
            self._reason = f"任务解析失败: {reason}"
            return {
                "ok": False,
                "goal_xy": None,
                "mission_text": text,
                "reason": self._reason,
                "state": self._state,
            }

        self.set_goal(goal, text, now_s)
        # set_goal 可能因 goal_snap_max_m 对语义点做二次吸附，以实际目标为准。
        return {
            "ok": True,
            "goal_xy": list(self._goal_xy) if self._goal_xy is not None else None,
            "mission_text": text,
            "reason": f"{reason}；{self._reason}",
            "state": self._state,
        }

    def handle_command(self, command: str, now_s: float = 0.0) -> dict:
        """处理 ``stop`` / ``resume`` / ``return_start`` 三种高层命令。"""
        raw = str(command or "").strip().lower()
        cmd = raw.replace("-", "_").replace(" ", "_")

        if cmd in {"stop", "halt", "pause", "emergency_stop", "停止", "急停"}:
            if self._state != STATE_STOPPED:
                self._resume_state = self._state
            self._state = STATE_STOPPED
            self._mode = STATE_STOPPED
            self._reason = "收到 stop 命令，已停车"
            return {
                "ok": True,
                "state": self._state,
                "goal_xy": list(self._goal_xy) if self._goal_xy is not None else None,
                "reason": self._reason,
            }

        if cmd in {"resume", "continue", "start", "go", "继续", "恢复"}:
            if self._state == STATE_STOPPED:
                if self._goal_xy is None:
                    self._state = STATE_IDLE
                    reason = "没有活动目标，恢复到 IDLE"
                elif self._resume_state == STATE_ARRIVED:
                    self._state = STATE_ARRIVED
                    reason = "目标已到达，恢复 ARRIVED"
                elif self._resume_state == STATE_FAILED:
                    self._state = STATE_FAILED
                    reason = "规划失败状态未解除，恢复 FAILED"
                elif self._resume_state == STATE_WAITING_UAV_SCOUT and (
                    self._scout_deadline_s is None or now_s < self._scout_deadline_s
                ):
                    self._state = STATE_WAITING_UAV_SCOUT
                    reason = "恢复等待 UAV 盲区补扫"
                elif self._path.shape[0] > 0:
                    self._state = STATE_NAVIGATING
                    reason = "恢复路径跟踪"
                else:
                    self._state = STATE_PLANNING
                    reason = "恢复后重新规划"
                self._mode = self._state
                self._reason = reason
            return {
                "ok": True,
                "state": self._state,
                "goal_xy": list(self._goal_xy) if self._goal_xy is not None else None,
                "reason": self._reason,
            }

        if cmd in {
            "return_start",
            "return_to_start",
            "back_to_start",
            "start",
            "返航",
            "回起点",
            "回到起点",
            "返回起点",
        }:
            start = _grid_start_xy(self._grid)
            if start is None:
                start = self._start_xy
            if start is None:
                start = (0.0, 0.0)
            self.set_goal(start, "return_start", now_s)
            self._reason = f"收到 return_start 命令，返回起点 {start}"
            return {
                "ok": True,
                "state": self._state,
                "goal_xy": list(self._goal_xy) if self._goal_xy is not None else None,
                "reason": self._reason,
            }

        return {
            "ok": False,
            "state": self._state,
            "goal_xy": list(self._goal_xy) if self._goal_xy is not None else None,
            "reason": f"不支持的命令: {command!r}（支持 stop/resume/return_start）",
        }

    # ------------------------------------------------------------------
    # 地图 / UAV 状态输入
    # ------------------------------------------------------------------

    def update_map(self, xyz: np.ndarray, labels: np.ndarray, now_s: float) -> None:
        """缓存最新语义点云，并标记地图待重建（实际重建在 ``step`` 中节流）。"""
        points = np.asarray(xyz, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(f"xyz 需要形状 [N, 3]，得到 {points.shape}")
        classes = np.asarray(labels).ravel()
        if classes.size != points.shape[0]:
            raise ValueError(
                f"labels 数量 {classes.size} 与点云数量 {points.shape[0]} 不一致"
            )
        finite = np.isfinite(points[:, :3]).all(axis=1)
        points = points[finite, :3]
        classes = classes[finite]
        if points.shape[0] == 0:
            self._map_points = np.zeros((0, 3), dtype=np.float64)
            self._map_labels = np.zeros(0, dtype=np.int32)
        else:
            self._map_points = np.ascontiguousarray(points, dtype=np.float64)
            self._map_labels = np.ascontiguousarray(classes, dtype=np.int32)
        self._map_dirty = True
        self._last_map_update_s = float(now_s)
        self._grid_view = None
        if self._state == STATE_FAILED and self._goal_xy is not None:
            # In live incremental mapping, a newly streamed UAV map often reveals
            # previously unmapped corridors; recover from FAILED into PLANNING.
            self._state = STATE_PLANNING
            self._mode = STATE_PLANNING
            self._replan_needed = True
        self._reason = "收到新语义地图，等待重建可通行代价图"

    def update_uav_status(self, uav_status: dict, now_s: float) -> None:
        """缓存 UAV 主动补扫状态；状态机在 ``step`` 内据此提前放行。"""
        if uav_status is None:
            uav_status = {}
        if not isinstance(uav_status, Mapping):
            raise TypeError("uav_status 需要 dict/Mapping")
        self._uav_status = dict(uav_status)
        self._uav_status_s = float(now_s)

    @staticmethod
    def _uav_mission_finished(status: Mapping[str, Any]) -> bool:
        if not status:
            return False
        state = str(
            status.get("state")
            or status.get("status")
            or status.get("phase")
            or status.get("mission_state")
            or ""
        ).strip().upper()
        if not state:
            return False
        if any(token in state for token in ("FAIL", "ABORT", "ERROR", "CANCEL")):
            return True
        return state in {
            "DONE",
            "FINISHED",
            "COMPLETE",
            "COMPLETED",
            "LANDED",
            "MISSION_COMPLETE",
        }

    # ------------------------------------------------------------------
    # 动态障碍与地图重建
    # ------------------------------------------------------------------

    def _dynamic_xy(self) -> np.ndarray:
        if not self._dynamic_obstacles:
            return np.zeros((0, 2), dtype=np.float64)
        pts = np.asarray(
            [(x, y) for (x, y, _ts) in self._dynamic_obstacles], dtype=np.float64
        )
        if self._pose_xyyaw is not None and pts.shape[0] > 0:
            clear_r = float(getattr(self._trav_cfg, "robot_radius_m", 0.55)) + 0.15
            d = np.hypot(
                pts[:, 0] - float(self._pose_xyyaw[0]),
                pts[:, 1] - float(self._pose_xyyaw[1]),
            )
            pts = pts[d > clear_r]
        return pts

    @staticmethod
    def _scan_points(scan_summary: Any) -> np.ndarray | None:
        if scan_summary is None:
            return None
        if isinstance(scan_summary, Mapping):
            value = scan_summary.get("obstacle_points_world")
        else:
            value = getattr(scan_summary, "obstacle_points_world", None)
        if value is None:
            return None
        try:
            arr = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if arr.size == 0:
            return np.zeros((0, 2), dtype=np.float64)
        if arr.ndim == 1:
            if arr.size == 2:
                arr = arr.reshape(1, 2)
            else:
                return None
        if arr.ndim != 2 or arr.shape[1] < 2:
            return None
        arr = arr[:, :2]
        return arr[np.isfinite(arr).all(axis=1)]

    def _ingest_scan(self, scan_summary: Any, now_s: float) -> None:
        pts = self._scan_points(scan_summary)
        if pts is not None and pts.shape[0] > 0:
            # 单帧最多保留 512 个近距点，避免异常雷达数据无限膨胀。
            pts = pts[:512]
            changed = False
            for x, y in pts:
                merged = False
                for i, (ox, oy, _ts) in enumerate(self._dynamic_obstacles):
                    if math.hypot(float(x) - ox, float(y) - oy) <= 0.25:
                        self._dynamic_obstacles[i] = (float(x), float(y), float(now_s))
                        merged = True
                        break
                if not merged:
                    self._dynamic_obstacles.append((float(x), float(y), float(now_s)))
                    changed = True
            if len(self._dynamic_obstacles) > 512:
                self._dynamic_obstacles = self._dynamic_obstacles[-512:]
            if changed:
                self._dynamic_dirty = True

        values: list[float] = []
        if scan_summary is not None:
            for name in ("min_front_m", "min_left_m", "min_right_m", "min_lidar_m"):
                if isinstance(scan_summary, Mapping):
                    value = scan_summary.get(name)
                else:
                    value = getattr(scan_summary, name, None)
                if value is None:
                    continue
                try:
                    parsed = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(parsed):
                    values.append(parsed)
        if values:
            self._min_lidar_m = float(min(values))

    def _prune_dynamic(self, now_s: float) -> None:
        if not self._dynamic_obstacles:
            return
        ttl = float(self.coord_cfg.dynamic_obstacle_ttl_s)
        kept: list[tuple[float, float, float]] = []
        changed = False
        for x, y, stamp in self._dynamic_obstacles:
            age = float(now_s) - float(stamp)
            # 时间戳回绕时视为新数据；正常老化超过 TTL 才删除。
            if age < 0.0 or age <= ttl + _EPS:
                kept.append((x, y, stamp))
            else:
                changed = True
        if changed:
            self._dynamic_obstacles = kept
            self._dynamic_dirty = True

    def _call_factory(self, factory: Any, xyz: np.ndarray, labels: np.ndarray) -> Any:
        variants = (
            ((xyz, labels, self._trav_cfg), {}),
            ((self._trav_cfg, xyz, labels), {}),
            ((xyz, labels), {}),
            ((), {"xyz": xyz, "labels": labels, "config": self._trav_cfg}),
            ((), {"xyz": xyz, "labels": labels}),
        )
        last_exc: Exception | None = None
        for args, kwargs in variants:
            try:
                return factory(*args, **kwargs)
            except TypeError as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise TypeError("无法调用 TraversabilityGrid 工厂")

    def _call_build_method(
        self, grid: Any, method: Any, xyz: np.ndarray, labels: np.ndarray
    ) -> Any:
        dynamic = self._dynamic_xy()
        variants = (
            ((xyz, labels), {}),
            ((xyz, labels, self._trav_cfg), {}),
            ((xyz, labels, dynamic), {}),
            ((xyz, labels, self._trav_cfg, dynamic), {}),
            ((self._trav_cfg, xyz, labels), {}),
            (
                (),
                {
                    "xyz": xyz,
                    "labels": labels,
                    "config": self._trav_cfg,
                    "dynamic_obstacles": dynamic,
                },
            ),
            ((xyz,), {"labels": labels}),
        )
        last_exc: Exception | None = None
        for args, kwargs in variants:
            try:
                return method(*args, **kwargs)
            except TypeError as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise TypeError("无法调用 TraversabilityGrid 构建方法")

    def _inject_dynamic_obstacles(self, grid: Any) -> None:
        dynamic = self._dynamic_xy()
        if dynamic.shape[0] == 0:
            return
        for name in (
            "set_dynamic_obstacles",
            "apply_dynamic_obstacles",
            "update_dynamic_obstacles",
            "add_dynamic_obstacles",
            "stamp_dynamic_obstacles",
        ):
            method = getattr(grid, name, None)
            if not callable(method):
                continue
            for args in (
                (dynamic,),
                (dynamic, self.coord_cfg.dynamic_obstacle_ttl_s),
            ):
                try:
                    method(*args)
                    return
                except TypeError:
                    continue
        if hasattr(grid, "dynamic_obstacles"):
            try:
                setattr(grid, "dynamic_obstacles", dynamic)
            except (AttributeError, TypeError):
                pass

    def _build_grid(self) -> Any:
        self._ensure_modules()
        assert self._map_points is not None and self._map_labels is not None
        xyz, labels = self._map_points, self._map_labels
        dynamic = self._dynamic_xy()
        if xyz.shape[0] == 0 and dynamic.shape[0] == 0:
            if self._grid is not None:
                return self._grid
            raise ValueError("语义点云与动态障碍均为空，无法构建代价图")

        builder = getattr(self._trav_mod, "build_traversability_grid", None)
        if callable(builder):
            xs: list[np.ndarray] = []
            ys: list[np.ndarray] = []
            if xyz.shape[0] > 0:
                xs.append(xyz[:, 0])
                ys.append(xyz[:, 1])
            if dynamic.shape[0] > 0:
                xs.append(dynamic[:, 0])
                ys.append(dynamic[:, 1])
            if self._pose_xyyaw is not None:
                xs.append(np.array([float(self._pose_xyyaw[0])]))
                ys.append(np.array([float(self._pose_xyyaw[1])]))
            if self._goal_xy is not None:
                xs.append(np.array([float(self._goal_xy[0])]))
                ys.append(np.array([float(self._goal_xy[1])]))
            bounds = None
            if xs:
                all_x = np.concatenate(xs)
                all_y = np.concatenate(ys)
                bounds = (
                    float(np.min(all_x)),
                    float(np.min(all_y)),
                    float(np.max(all_x)),
                    float(np.max(all_y)),
                )
            return builder(
                xyz,
                labels,
                self._trav_cfg,
                bounds=bounds,
                dynamic_obstacles_xy=dynamic if dynamic.shape[0] > 0 else None,
            )

        cls = getattr(self._trav_mod, "TraversabilityGrid", None)
        if cls is None:
            raise RuntimeError("traversability_grid 未导出 build_traversability_grid 或 TraversabilityGrid")

        grid: Any | None = None
        for factory_name in (
            "from_semantic_points",
            "from_points",
            "build_from_points",
            "from_semantic_cloud",
        ):
            factory = getattr(cls, factory_name, None)
            if callable(factory):
                try:
                    grid = self._call_factory(factory, xyz, labels)
                except (TypeError, ValueError, RuntimeError):
                    grid = None
                if grid is not None:
                    break

        if grid is None:
            constructors = (
                ((self._trav_cfg,), {}),
                ((self._trav_cfg, xyz, labels), {}),
                ((xyz, labels, self._trav_cfg), {}),
                ((), {}),
                ((), {"config": self._trav_cfg}),
            )
            last_exc: Exception | None = None
            for args, kwargs in constructors:
                try:
                    grid = cls(*args, **kwargs)
                    break
                except TypeError as exc:
                    last_exc = exc
                    continue
            if grid is None:
                if last_exc is not None:
                    raise last_exc
                raise RuntimeError("无法构造 TraversabilityGrid")

        # 若构造时未接收点云，则调用 build/rebuild/update 等构建方法。
        for method_name in (
            "rebuild",
            "build",
            "update_semantic_map",
            "set_semantic_map",
            "update_map",
            "update",
            "ingest",
        ):
            method = getattr(grid, method_name, None)
            if not callable(method):
                continue
            try:
                result = self._call_build_method(grid, method, xyz, labels)
            except (TypeError, ValueError, RuntimeError):
                continue
            if result is not None and result is not grid:
                grid = result
            break

        self._inject_dynamic_obstacles(grid)
        return grid

    def _maybe_rebuild_grid(self, now_s: float) -> bool:
        if not (self._map_dirty or self._dynamic_dirty):
            return False
        if self._map_points is None or self._map_labels is None:
            return False
        interval = max(0.0, float(self.coord_cfg.replan_min_interval_s))
        if (
            self._grid is not None
            and self._last_grid_rebuild_s is not None
            and float(now_s) - float(self._last_grid_rebuild_s) < interval - _EPS
        ):
            return False

        self._last_grid_rebuild_s = float(now_s)
        try:
            grid = self._build_grid()
        except Exception as exc:  # noqa: BLE001 - 模块边界需要转成状态原因
            self._reason = f"语义可通行图重建失败: {exc}"
            return False

        self._grid = grid
        self._grid_view = None
        self._grid_revision += 1
        self._map_dirty = False
        self._dynamic_dirty = False
        self._reason = "语义可通行图已重建"
        self._on_grid_rebuilt()
        return True

    def _on_grid_rebuilt(self) -> None:
        if self._state == STATE_FAILED and self._goal_xy is not None:
            self._state = STATE_PLANNING
            self._replan_needed = False
            self._reason = "地图已更新，重新尝试规划"
            return
        if self._state in {STATE_NAVIGATING, STATE_WAITING_UAV_SCOUT}:
            if self._path.shape[0] > 0 and not self._path_is_valid(self._path):
                self._replan_needed = True
                self._reason = "新地图/动态障碍使当前路径失效，等待重规划"

    # ------------------------------------------------------------------
    # 路径评估
    # ------------------------------------------------------------------

    def _path_metrics(
        self, path: np.ndarray
    ) -> tuple[float | None, float | None]:
        if self._grid is None or path.shape[0] == 0:
            return None, None
        try:
            view = self._grid_view or _GridAccess(self._grid)
            self._grid_view = view
            rows, cols, valid = view.world_to_cells(path)
        except (ValueError, TypeError, RuntimeError):
            return None, None
        if not np.any(valid):
            return None, None
        unknown_values = view.mask_values(view.unknown, rows, cols)
        road_values = view.mask_values(view.road, rows, cols)
        unknown = (
            float(np.mean(unknown_values[valid]))
            if unknown_values is not None and np.any(valid)
            else None
        )
        road = (
            float(np.mean(road_values[valid]))
            if road_values is not None and np.any(valid)
            else None
        )
        return unknown, road

    def _path_is_valid(self, path: np.ndarray) -> bool:
        if path.shape[0] == 0 or self._grid is None:
            return False
        try:
            view = self._grid_view or _GridAccess(self._grid)
            self._grid_view = view
            rows, cols, valid = view.world_to_cells(path)
            if not np.any(valid):
                return False
            trav = view.mask_values(view.traversable, rows, cols)
            if trav is not None and not bool(np.all(trav[valid])):
                return False
        except (ValueError, TypeError, RuntimeError):
            return True

        # 动态障碍点不是栅格层，单独做路径净空检查。
        dynamic = self._dynamic_xy()
        if dynamic.shape[0] > 0:
            clearance = max(0.35, 0.5 * float(self.ctrl_cfg.lidar_stop_dist_m))
            for point in dynamic:
                if _point_polyline_distance(point, path) < clearance:
                    return False
        return True

    # ------------------------------------------------------------------
    # 规划与 UAV 补扫
    # ------------------------------------------------------------------

    def _can_plan(self, now_s: float) -> bool:
        if self._last_plan_attempt_s is None:
            return True
        interval = max(0.0, float(self.coord_cfg.replan_min_interval_s))
        return float(now_s) - float(self._last_plan_attempt_s) >= interval - _EPS

    def _call_planner(
        self,
        func: Any,
        grid: Any,
        start: tuple[float, float],
        goal: tuple[float, float],
        obstacles: np.ndarray,
    ) -> Any:
        mapping = {
            "grid": grid,
            "trav_grid": grid,
            "traversability_grid": grid,
            "start": start,
            "start_xy": start,
            "start_point": start,
            "ugv_xy": start,
            "start_pose": start,
            "goal": goal,
            "goal_xy": goal,
            "goal_point": goal,
            "target_xy": goal,
            "target": goal,
            "config": self._plan_cfg,
            "cfg": self._plan_cfg,
            "planner_config": self._plan_cfg,
            "plan_cfg": self._plan_cfg,
            "dynamic_obstacles": obstacles,
            "obstacles": obstacles,
            "dynamic_obstacle_points": obstacles,
        }
        try:
            sig = inspect.signature(func)
        except (TypeError, ValueError):
            sig = None

        if sig is not None:
            params = list(sig.parameters.values())
            if not any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
                kwargs: dict[str, Any] = {}
                missing: list[str] = []
                for param in params:
                    if param.kind in (
                        inspect.Parameter.VAR_KEYWORD,
                        inspect.Parameter.POSITIONAL_ONLY,
                    ):
                        continue
                    if param.name in mapping:
                        kwargs[param.name] = mapping[param.name]
                    elif param.default is inspect.Parameter.empty:
                        missing.append(param.name)
                if not missing:
                    try:
                        return func(**kwargs)
                    except TypeError:
                        pass

        variants = (
            ((grid, start, goal, self._plan_cfg), {}),
            ((grid, start, goal), {}),
            ((grid, start, goal, self._plan_cfg, obstacles), {}),
            ((grid, start, goal, obstacles, self._plan_cfg), {}),
            ((self._plan_cfg, grid, start, goal), {}),
            ((grid, start, goal, obstacles), {}),
        )
        last_exc: Exception | None = None
        for args, kwargs in variants:
            try:
                return func(*args, **kwargs)
            except TypeError as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise TypeError("无法调用 plan_semantic_path")

    def _invoke_planner(
        self, start: tuple[float, float], goal: tuple[float, float]
    ) -> Any:
        self._ensure_modules()
        obstacles = self._dynamic_xy()
        func = getattr(self._plan_mod, "plan_semantic_path", None)
        if callable(func):
            return self._call_planner(func, self._grid, start, goal, obstacles)

        planner_cls = getattr(self._plan_mod, "SemanticPlanner", None)
        if planner_cls is not None:
            if isinstance(self._plan_cfg, planner_cls):
                planner = self._plan_cfg
            else:
                planner = planner_cls(self._plan_cfg)
            for name in ("plan_semantic_path", "plan", "find_path"):
                method = getattr(planner, name, None)
                if callable(method):
                    return self._call_planner(
                        method, self._grid, start, goal, obstacles
                    )
        raise RuntimeError("semantic_planner 未导出 plan_semantic_path")

    def _select_scout_target(
        self, normalized: _NormalizedPlan
    ) -> tuple[float, float]:
        if normalized.scout_target_xy is not None:
            return normalized.scout_target_xy
        path = normalized.path if normalized.path.shape[0] else self._path
        ugv = (
            self._pose_xyyaw[:2]
            if self._pose_xyyaw is not None
            else (0.0, 0.0)
        )
        if self._grid is not None and path.shape[0] > 0:
            try:
                view = self._grid_view or _GridAccess(self._grid)
                self._grid_view = view
                rows, cols, valid = view.world_to_cells(path)
                if view.unknown is not None and np.any(valid):
                    unknown_values = view.mask_values(view.unknown, rows, cols)
                    if unknown_values is not None:
                        idxs = np.nonzero(valid & unknown_values)[0]
                        if idxs.size:
                            wx, wy = view.cells_to_world(rows[idxs], cols[idxs])
                            d2 = (wx - float(ugv[0])) ** 2 + (
                                wy - float(ugv[1])
                            ) ** 2
                            best = int(np.argmax(d2))
                            return (float(wx[best]), float(wy[best]))
            except (ValueError, TypeError, RuntimeError):
                pass
        if path.shape[0] > 0:
            # 无未知层时，取路径约 60% 处作为前出补扫参考点。
            idx = int(round(0.6 * (path.shape[0] - 1)))
            return (float(path[idx, 0]), float(path[idx, 1]))
        if self._goal_xy is not None:
            return self._goal_xy
        return (float(ugv[0]), float(ugv[1]))

    def _begin_scout(self, now_s: float, normalized: _NormalizedPlan) -> None:
        target = self._select_scout_target(normalized)
        ratio = float(self._plan_unknown_ratio)
        mission = (
            f"对 UGV 目标 ({self._goal_xy[0]:.2f}, {self._goal_xy[1]:.2f}) "
            f"前方语义盲区进行主动补扫；当前路径未知率 {ratio:.2%}"
        )
        request = {
            "mission": mission,
            "budget_s": float(self.coord_cfg.scout_mission_budget_s),
            "target_xy": [float(target[0]), float(target[1])],
        }
        self._state = STATE_WAITING_UAV_SCOUT
        self._scout_triggered_for_goal = True
        self._scout_requests += 1
        self._scout_started_s = float(now_s)
        self._scout_deadline_s = float(now_s) + float(
            self.coord_cfg.scout_wait_timeout_s
        )
        self._waiting_grid_revision = self._grid_revision
        self._last_scout_request = dict(request)
        self._mode = STATE_WAITING_UAV_SCOUT
        self._reason = (
            f"路径未知率 {ratio:.2%} > 阈值 "
            f"{self.coord_cfg.scout_unknown_ratio_threshold:.2%}，请求 UAV 补扫"
        )

    def _attempt_plan(
        self, now_s: float, force: bool = False
    ) -> tuple[bool, Any | None]:
        """执行一次规划；返回 ``(是否成功, 原始 plan_result)``。"""
        if self._goal_xy is None:
            self._state = STATE_FAILED
            self._reason = "没有可规划的目标"
            return False, None
        if self._grid is None:
            self._reason = "等待语义地图，暂不能规划"
            return False, None
        if not force and not self._can_plan(now_s):
            return False, None

        if self._mission_start_s is None:
            self._mission_start_s = float(now_s)
        self._last_plan_attempt_s = float(now_s)
        self._replan_count += 1
        start = (
            (float(self._pose_xyyaw[0]), float(self._pose_xyyaw[1]))
            if self._pose_xyyaw is not None
            else (0.0, 0.0)
        )
        try:
            result = self._invoke_planner(start, self._goal_xy)
        except Exception as exc:  # noqa: BLE001 - 状态机需要捕获第三方模块异常
            self._state = STATE_FAILED
            self._replan_needed = False
            self._path = np.zeros((0, 2), dtype=np.float64)
            self.controller.reset()
            self._plan_result = None
            self._mode = STATE_FAILED
            self._reason = f"语义规划失败: {exc}"
            return False, None

        normalized = _normalize_plan_result(result)
        if (
            (not normalized.success or normalized.path.shape[0] == 0)
            and self._dynamic_obstacles
            and self._map_points is not None
        ):
            # Transient/drifted 2D LiDAR dynamic obstacles can momentarily seal a
            # narrow street; flush stale dynamic blobs and retry on the semantic
            # map while the real-time 2D LiDAR shield keeps protecting Husky.
            self._dynamic_obstacles.clear()
            self._dynamic_dirty = False
            try:
                self._grid = self._build_grid()
                self._grid_view = _GridAccess(self._grid)
                self._grid_revision += 1
                result = self._invoke_planner(start, self._goal_xy)
                normalized = _normalize_plan_result(result)
            except Exception:
                pass
        self._plan_result = result
        if not normalized.success or normalized.path.shape[0] == 0:
            self._state = STATE_FAILED
            self._replan_needed = False
            self._path = np.zeros((0, 2), dtype=np.float64)
            self.controller.reset()
            self._plan_unknown_ratio = 0.0
            self._plan_road_ratio = 0.0
            self._mode = STATE_FAILED
            self._reason = normalized.reason or "语义规划失败：无可行路径"
            return False, result

        self._path = normalized.path
        self._path_map_revision = self._grid_revision
        self.controller.set_path(self._path, now_s)
        self._state = STATE_NAVIGATING
        self._replan_needed = False
        self._mode = STATE_NAVIGATING

        computed_unknown, computed_road = self._path_metrics(self._path)
        if normalized.unknown_ratio is not None:
            self._plan_unknown_ratio = normalized.unknown_ratio
        elif computed_unknown is not None:
            self._plan_unknown_ratio = computed_unknown
        else:
            self._plan_unknown_ratio = 0.0
        if normalized.road_ratio is not None:
            self._plan_road_ratio = normalized.road_ratio
        elif computed_road is not None:
            self._plan_road_ratio = computed_road
        else:
            self._plan_road_ratio = 0.0

        self._reason = normalized.reason or "语义路径规划成功"

        # In live non-VLM air-ground collaboration, do not drive blindly off-road
        # across unmapped trees/corners during the first ~45 s while the UAV is
        # still lifting off and scanning the initial street corridor.
        if (
            not self.coord_cfg.enable_uav_scout
            and self._travel_m < 0.5
            and self._plan_unknown_ratio > 0.70
            and self._plan_road_ratio < 0.25
            and self._mission_start_s is not None
            and (float(now_s) - self._mission_start_s) < 45.0
            and self._map_points is not None
            and self._map_points.shape[0] > 0
        ):
            self.controller.reset()
            self._state = STATE_PLANNING
            self._mode = STATE_PLANNING
            self._replan_needed = True
            self._reason = "等待无人机首段语义建图覆盖道路"
            return False, result

        if (
            self.coord_cfg.enable_uav_scout
            and not self._scout_triggered_for_goal
            and self._plan_unknown_ratio
            > float(self.coord_cfg.scout_unknown_ratio_threshold)
        ):
            self._begin_scout(now_s, normalized)
        return True, result

    def _refresh_waiting(self, now_s: float) -> tuple[bool, Any | None]:
        """等待补扫期间按新地图重算未知率，并处理阈值/超时放行。"""
        replanned = False
        plan_result: Any | None = None

        if self._grid_revision != self._waiting_grid_revision:
            self._waiting_grid_revision = self._grid_revision
            if self._grid is not None and self._path.shape[0] > 0:
                if self._can_plan(now_s):
                    old_path = self._path
                    old_unknown = self._plan_unknown_ratio
                    old_road = self._plan_road_ratio
                    old_result = self._plan_result
                    ok, result = self._attempt_plan(now_s, force=False)
                    if ok:
                        replanned = True
                        plan_result = result
                        # _attempt_plan 成功后会进入 NAVIGATING；等待态由本轮
                        # 阈值判断决定是否继续保持。
                        self._state = STATE_WAITING_UAV_SCOUT
                    else:
                        self._state = STATE_WAITING_UAV_SCOUT
                        self._path = old_path
                        if old_path.shape[0] > 0:
                            self.controller.set_path(old_path, now_s)
                        self._plan_unknown_ratio = old_unknown
                        self._plan_road_ratio = old_road
                        self._plan_result = old_result
                else:
                    # 速率受限时仍用当前网格重算路径未知率，满足“新地图到达
                    # 即重算”的实时性要求。
                    unknown, road = self._path_metrics(self._path)
                    if unknown is not None:
                        self._plan_unknown_ratio = unknown
                    if road is not None:
                        self._plan_road_ratio = road

        threshold = float(self.coord_cfg.scout_unknown_ratio_threshold)
        if self._plan_unknown_ratio <= threshold + _EPS:
            self._state = STATE_NAVIGATING
            self._mode = STATE_NAVIGATING
            self._reason = (
                f"未知率降至 {self._plan_unknown_ratio:.2%}，UAV 补扫放行"
            )
        elif self._uav_mission_finished(self._uav_status):
            self._state = STATE_NAVIGATING
            self._mode = STATE_NAVIGATING
            self._reason = "UAV 补扫任务结束，放行 UGV 路径跟踪"
        elif self._scout_deadline_s is not None and now_s >= self._scout_deadline_s:
            self._state = STATE_NAVIGATING
            self._mode = STATE_NAVIGATING
            self._reason = (
                f"UAV 补扫等待超时 {self.coord_cfg.scout_wait_timeout_s:.1f} s，"
                "按当前路径放行"
            )
        else:
            remaining = (
                self._scout_deadline_s - now_s
                if self._scout_deadline_s is not None
                else 0.0
            )
            self._reason = (
                f"等待 UAV 补扫：未知率 {self._plan_unknown_ratio:.2%}，"
                f"剩余 {max(0.0, remaining):.1f} s"
            )
        return replanned, plan_result

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------

    def _update_pose(self, pose_xyyaw: Sequence[float]) -> None:
        try:
            x, y, yaw = (float(v) for v in pose_xyyaw)
        except (TypeError, ValueError) as exc:
            raise ValueError("ugv_pose_xyyaw 需要 (x, y, yaw) 三个数值") from exc
        if not all(math.isfinite(v) for v in (x, y, yaw)):
            raise ValueError("ugv_pose_xyyaw 必须为有限数值")
        yaw = _wrap_angle(yaw)
        if self._pose_xyyaw is not None:
            dx = x - self._pose_xyyaw[0]
            dy = y - self._pose_xyyaw[1]
            step = math.hypot(dx, dy)
            # 仿真重播/定位跳变时不把瞬移计入行驶里程。
            if step <= 5.0:
                self._travel_m += step
        if self._start_xy is None:
            self._start_xy = (x, y)
        self._pose_xyyaw = (x, y, yaw)

    def _zero_command(self, mode: str) -> ControlCommand:
        if self._goal_xy is not None and self._pose_xyyaw is not None:
            goal_dist = math.hypot(
                self._goal_xy[0] - self._pose_xyyaw[0],
                self._goal_xy[1] - self._pose_xyyaw[1],
            )
        else:
            goal_dist = _INF
        return ControlCommand(
            linear_mps=0.0,
            angular_radps=0.0,
            arrived=bool(mode == STATE_ARRIVED),
            blocked=False,
            stuck=False,
            closest_path_idx=0,
            cross_track_error_m=0.0,
            goal_dist_m=float(goal_dist),
            min_lidar_m=float(self._min_lidar_m),
            mode=mode,
        )

    def _output(
        self,
        cmd: ControlCommand,
        replanned: bool = False,
        plan_result: Any | None = None,
        scout_mission_request: dict | None = None,
    ) -> CoordinatorStepOutput:
        return CoordinatorStepOutput(
            cmd=cmd,
            replanned=bool(replanned),
            plan_result=plan_result,
            scout_mission_request=scout_mission_request,
            status=self.get_status(),
        )

    def step(
        self,
        ugv_pose_xyyaw: tuple[float, float, float],
        now_s: float,
        scan_summary: LidarScanSummary | None = None,
    ) -> CoordinatorStepOutput:
        """推进一帧协同调度，返回底盘指令、规划结果与 UAV 补扫请求。"""
        now = float(now_s)
        if not math.isfinite(now):
            raise ValueError("now_s 必须为有限数值")
        self._update_pose(ugv_pose_xyyaw)
        if scan_summary is not None:
            self._ingest_scan(scan_summary, now)
        self._prune_dynamic(now)
        rebuilt = self._maybe_rebuild_grid(now)
        if rebuilt:
            self._grid_view = None

        if self._state == STATE_STOPPED:
            self._mode = STATE_STOPPED
            return self._output(self._zero_command(STATE_STOPPED))

        if self._state == STATE_IDLE and self._goal_xy is not None:
            self._state = STATE_PLANNING
            self._reason = "收到目标，开始语义规划"

        replanned = False
        plan_result: Any | None = None
        scout_request: dict | None = None

        # 1) 等待 UAV 补扫：新地图重算未知率 / 阈值下降 / 超时放行。
        if self._state == STATE_WAITING_UAV_SCOUT:
            waiting_replanned, waiting_result = self._refresh_waiting(now)
            replanned = replanned or waiting_replanned
            if waiting_result is not None:
                plan_result = waiting_result
            if self._state == STATE_WAITING_UAV_SCOUT:
                self._mode = STATE_WAITING_UAV_SCOUT
                return self._output(
                    self._zero_command(STATE_WAITING_UAV_SCOUT),
                    replanned=replanned,
                    plan_result=plan_result,
                )
            # 放行后落到后续 NAVIGATING 控制；若路径因新地图失效，下方会
            # 在节流允许时立即重规划。

        # 2) 初始规划 / 路径失效、被堵、卡滞后的重规划。
        need_plan = self._state == STATE_PLANNING or (
            self._state == STATE_NAVIGATING and self._replan_needed
        )
        if need_plan:
            force = self._state == STATE_PLANNING
            ok, result = self._attempt_plan(now, force=force)
            replanned = replanned or ok
            if result is not None:
                plan_result = result
            if self._state == STATE_WAITING_UAV_SCOUT:
                scout_request = (
                    dict(self._last_scout_request)
                    if self._last_scout_request is not None
                    else None
                )
                return self._output(
                    self._zero_command(STATE_WAITING_UAV_SCOUT),
                    replanned=replanned,
                    plan_result=plan_result,
                    scout_mission_request=scout_request,
                )
            if self._state == STATE_FAILED:
                return self._output(
                    self._zero_command(STATE_FAILED),
                    replanned=replanned,
                    plan_result=plan_result,
                )
            if not ok and self._state == STATE_NAVIGATING:
                # 被节流：继续沿用旧路径；控制器激光护盾仍会兜底停车。
                self._mode = STATE_NAVIGATING
            elif not ok:
                # 地图尚未到达时保持 PLANNING，等 update_map 后自动重试。
                if self._grid is None and self._state == STATE_PLANNING:
                    self._mode = STATE_PLANNING
                    return self._output(
                        self._zero_command(STATE_PLANNING),
                        replanned=replanned,
                        plan_result=plan_result,
                    )
                self._state = STATE_FAILED
                self._mode = STATE_FAILED
                return self._output(
                    self._zero_command(STATE_FAILED),
                    replanned=replanned,
                    plan_result=plan_result,
                )

        # 3) 正常导航：调用 UgvPathController，统计避障与急停事件。
        if self._state == STATE_NAVIGATING and self.controller.has_path:
            cmd = self.controller.compute_control(
                ugv_pose_xyyaw, now, scan_summary
            )
            self._mode = str(cmd.mode)
            if math.isfinite(float(cmd.min_lidar_m)):
                self._min_lidar_m = float(cmd.min_lidar_m)

            if cmd.mode == "AVOIDING" and self._prev_ctrl_mode != "AVOIDING":
                self._avoid_events += 1
            if (
                cmd.mode == "EMERGENCY_STOP"
                and self._prev_ctrl_mode != "EMERGENCY_STOP"
            ):
                self._emergency_stops += 1
            self._prev_ctrl_mode = str(cmd.mode)

            if cmd.blocked:
                self._replan_needed = True
                self._reason = "前方激光急停，等待节流后重规划"
            elif cmd.stuck:
                self._replan_needed = True
                self._reason = "检测到卡滞，等待节流后重规划"
            elif cmd.arrived:
                self._state = STATE_ARRIVED
                self._arrived = True
                self._mode = STATE_ARRIVED
                self._reason = "已到达目标点"
                cmd.arrived = True
            elif self._replan_needed:
                self._reason = "路径待重规划（重规划节流中）"
            return self._output(
                cmd,
                replanned=replanned,
                plan_result=plan_result,
            )

        if self._state == STATE_ARRIVED:
            self._mode = STATE_ARRIVED
            return self._output(
                self._zero_command(STATE_ARRIVED),
                replanned=replanned,
                plan_result=plan_result,
            )

        if self._state == STATE_FAILED:
            self._mode = STATE_FAILED
            return self._output(
                self._zero_command(STATE_FAILED),
                replanned=replanned,
                plan_result=plan_result,
            )

        if self._state == STATE_PLANNING:
            self._mode = STATE_PLANNING
            return self._output(
                self._zero_command(STATE_PLANNING),
                replanned=replanned,
                plan_result=plan_result,
            )

        # IDLE / 无路径的兜底。
        self._mode = self._state
        return self._output(
            self._zero_command(self._state),
            replanned=replanned,
            plan_result=plan_result,
        )


# ---------------------------------------------------------------------------
# 几何辅助
# ---------------------------------------------------------------------------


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