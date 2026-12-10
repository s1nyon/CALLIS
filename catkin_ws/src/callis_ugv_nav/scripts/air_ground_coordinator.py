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

_PACKAGE_DIR = os.path.dirname(_SCRIPT_DIR)
_WS_SRC_DIR = os.path.dirname(_PACKAGE_DIR)
for _extra in (
    os.path.join(_PACKAGE_DIR, "src"),
    os.path.join(_WS_SRC_DIR, "callis_core", "src"),
):
    if os.path.isdir(_extra) and _extra not in sys.path:
        sys.path.insert(0, _extra)

from callis_ugv_nav.grid_goal_helpers import (  # noqa: E402
    _EPS,
    _INF,
    _GridAccess,
    _NormalizedPlan,
    _as_bool_mask,
    _as_optional_bool,
    _as_path,
    _attr_float,
    _attr_xy,
    _clamp01,
    _direction_from_text,
    _erode_mask,
    _finite_xy,
    _first_1d_array,
    _first_2d_array,
    _get_result_field,
    _grid_start_xy,
    _intersection_mask,
    _mask_world,
    _nearest_in_mask,
    _nearest_index,
    _normalize_plan_result,
    _parse_coordinate_pair,
    _path_like,
    _point_polyline_distance,
    _polyline_length,
    _resolve_semantic_phrase,
    _safe_base_mask,
    _safe_mask,
    _shift_mask,
    _wrap_angle,
    resolve_ugv_mission_goal,
)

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


