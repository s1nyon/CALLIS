#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Husky 差速底盘路径跟踪 + 2D 激光局部避障护盾控制器（[low-alt] 专属）。

本模块只依赖 Python 标准库与 NumPy，不导入 rospy 或任何 ROS 消息类型，
便于在无 ROS 环境、单元测试和离线回放中直接复用：

* :func:`summarize_laser_scan` 把一帧 ``sensor_msgs/LaserScan`` 的原始数组
  解析为前/左前/右前三扇区最小距离，并将近距障碍点变换到 ``callis_map``
  世界系，供上层局部重规划注入。
* :class:`UgvPathController` 在路径上做 Pure Pursuit 跟踪。最近路径点索引
  只允许单调前进，环形路线闭合处不会发生索引回跳；航向偏差过大时原地
  转向。激光护盾分两级：``stop`` 距离内紧急停车并向开阔侧试探转向，
  ``stop..slow`` 区间平滑降速并叠加左右斥力偏航；另有基于滑动窗口位移的
  卡滞检测。

坐标约定：``pose_xyyaw = (x, y, yaw)``，``x`` 向前、``y`` 向左、``yaw``
为绕 ``+z`` 的逆时针角（弧度）；LaserScan 角度以传感器 ``+x`` 为 0、逆时
针为正。横向误差 ``cross_track_error_m`` 以路径前进方向为基准，机器人位于
路径左侧时为正、右侧为负。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, fields
from typing import Mapping, Sequence

import numpy as np

__all__ = [
    "ControllerConfig",
    "LidarScanSummary",
    "ControlCommand",
    "summarize_laser_scan",
    "UgvPathController",
]

_EPS = 1e-9
_DEG = math.pi / 180.0

# 障碍点注入数组的 dtype，明确定义以兼容后续 numpy 版本。
_POINT_DTYPE = np.float32


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


@dataclass
class ControllerConfig:
    """控制器参数（单位：m / m/s / rad/s / deg / s）。

    所有字段在 :meth:`from_dict` 中按 float 解析，未提供的字段使用默认值，
    未知键会被静默忽略，方便直接喂 ROS 参数服务器导出的字典。
    """

    max_linear_mps: float = 0.85
    min_linear_mps: float = 0.15
    max_angular_radps: float = 1.2
    lookahead_min_m: float = 1.1
    lookahead_max_m: float = 2.6
    lookahead_gain: float = 1.2
    rotate_in_place_deg: float = 42.0
    goal_tolerance_m: float = 0.65
    slow_down_dist_m: float = 2.5
    lidar_min_valid_m: float = 0.40  # 忽略 Husky 车身自遮挡
    lidar_max_valid_m: float = 15.0
    lidar_stop_dist_m: float = 0.90
    lidar_slow_dist_m: float = 2.20
    lidar_avoid_dist_m: float = 3.00
    lidar_front_half_fov_deg: float = 65.0
    lidar_avoid_gain: float = 1.1
    stuck_window_s: float = 8.0
    stuck_min_progress_m: float = 0.15

    def __post_init__(self) -> None:
        if self.max_linear_mps <= 0.0:
            raise ValueError("max_linear_mps 必须为正数")
        if self.max_angular_radps <= 0.0:
            raise ValueError("max_angular_radps 必须为正数")
        if self.min_linear_mps < 0.0 or self.min_linear_mps > self.max_linear_mps:
            raise ValueError("min_linear_mps 必须位于 [0, max_linear_mps]")
        if not (0.0 < self.lookahead_min_m <= self.lookahead_max_m):
            raise ValueError("lookahead_min_m 必须位于 (0, lookahead_max_m]")
        if not (0.0 < self.goal_tolerance_m < self.slow_down_dist_m):
            raise ValueError("需要 0 < goal_tolerance_m < slow_down_dist_m")
        if not (0.0 <= self.rotate_in_place_deg <= 180.0):
            raise ValueError("rotate_in_place_deg 必须位于 [0, 180]")
        if self.lidar_min_valid_m < 0.0:
            raise ValueError("lidar_min_valid_m 不能为负")
        if self.lidar_max_valid_m <= self.lidar_min_valid_m:
            raise ValueError("lidar_max_valid_m 必须大于 lidar_min_valid_m")
        if not (
            0.0 < self.lidar_stop_dist_m
            <= self.lidar_slow_dist_m
            <= self.lidar_avoid_dist_m
        ):
            raise ValueError("激光距离阈值需满足 0 < stop <= slow <= avoid")
        if not (0.0 < self.lidar_front_half_fov_deg <= 90.0):
            raise ValueError("lidar_front_half_fov_deg 必须位于 (0, 90]")
        if self.lidar_avoid_gain < 0.0:
            raise ValueError("lidar_avoid_gain 不能为负")
        if self.stuck_window_s <= 0.0:
            raise ValueError("stuck_window_s 必须为正数")
        if self.stuck_min_progress_m < 0.0:
            raise ValueError("stuck_min_progress_m 不能为负")

    @classmethod
    def from_dict(cls, data: Mapping[str, object] | None) -> "ControllerConfig":
        """从映射构造配置；忽略未知键与 ``None``，数值统一转 ``float``。"""
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"ControllerConfig.from_dict 需要 Mapping，得到 {type(data)!r}")

        allowed = {f.name for f in fields(cls)}
        kwargs: dict[str, float] = {}
        for name, value in data.items():
            if name not in allowed or value is None:
                continue
            try:
                kwargs[name] = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"配置项 {name!r} 不是合法数值: {value!r}") from exc
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class LidarScanSummary:
    """一帧激光的结构化摘要。无有效回波时三扇区距离为 ``inf``。"""

    min_front_m: float = math.inf
    min_left_m: float = math.inf
    min_right_m: float = math.inf
    blocked: bool = False
    obstacle_points_world: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=_POINT_DTYPE)
    )


@dataclass
class ControlCommand:
    """差速底盘速度指令与状态诊断。``mode`` 取值见模块说明。"""

    linear_mps: float = 0.0
    angular_radps: float = 0.0
    arrived: bool = False
    blocked: bool = False
    stuck: bool = False
    closest_path_idx: int = 0
    cross_track_error_m: float = 0.0
    goal_dist_m: float = 0.0
    min_lidar_m: float = math.inf
    mode: str = "IDLE"


# ---------------------------------------------------------------------------
# 激光解析
# ---------------------------------------------------------------------------


def _sector_min(
    ranges: np.ndarray,
    angles: np.ndarray,
    valid: np.ndarray,
    lo_rad: float,
    hi_rad: float,
) -> float:
    """返回 ``[lo_rad, hi_rad]`` 扇区内有效回波的最小距离。"""
    mask = valid & (angles >= lo_rad) & (angles <= hi_rad)
    if not np.any(mask):
        return math.inf
    return float(np.min(ranges[mask]))


def summarize_laser_scan(
    ranges: Sequence[float] | np.ndarray,
    angle_min: float,
    angle_increment: float,
    pose_xyyaw: Sequence[float],
    config: ControllerConfig,
    sensor_offset_xy: tuple[float, float] = (0.22, 0.0),
) -> LidarScanSummary:
    """解析 2D LaserScan 为扇区最小距离和世界系近距障碍点。

    参数
    ----
    ranges, angle_min, angle_increment:
        LaserScan 原始字段，纯 NumPy 处理，不依赖 ROS 消息对象。
    pose_xyyaw:
        激光所在底盘在 ``callis_map`` 中的位姿 ``(x, y, yaw)``。
    config:
        提供有效距离区间、扇区半角与避障距离阈值。
    sensor_offset_xy:
        激光安装点在 ``base_link`` 下的平面偏移，默认 Husky 前向 0.22 m。

    过滤规则：丢弃 ``NaN``/``inf``、小于 ``lidar_min_valid_m``（车身自遮挡）
    或大于 ``lidar_max_valid_m`` 的回波。正前扇区为
    ``±lidar_front_half_fov_deg``，左右前扇区默认分别为 ``+18°..+65°`` 与
    ``-65°..-18°``；近距障碍点（``< lidar_avoid_dist_m``）按距离升序排列并
    变换到世界系，形状 ``[K, 2]``、dtype ``float32``。
    """
    scan = np.asarray(ranges, dtype=np.float64).ravel()
    empty_pts = np.zeros((0, 2), dtype=_POINT_DTYPE)
    if scan.size == 0:
        return LidarScanSummary(obstacle_points_world=empty_pts)

    try:
        x, y, yaw = (float(v) for v in pose_xyyaw)
    except (TypeError, ValueError) as exc:
        raise ValueError("pose_xyyaw 需要 (x, y, yaw) 三个数值") from exc
    if not all(math.isfinite(v) for v in (x, y, yaw)):
        return LidarScanSummary(obstacle_points_world=empty_pts)

    inc = float(angle_increment)
    if not math.isfinite(inc) or abs(inc) < _EPS:
        return LidarScanSummary(obstacle_points_world=empty_pts)

    angles = float(angle_min) + np.arange(scan.size, dtype=np.float64) * inc
    # 归一到 [-pi, pi]，使右前扇区的负角度判断在任意 angle_min 下都成立。
    angles = np.arctan2(np.sin(angles), np.cos(angles))

    valid = (
        np.isfinite(scan)
        & (scan >= config.lidar_min_valid_m)
        & (scan <= config.lidar_max_valid_m)
    )

    front_half = min(26.0, config.lidar_front_half_fov_deg) * _DEG
    side_lo = min(18.0, config.lidar_front_half_fov_deg) * _DEG
    side_hi = config.lidar_front_half_fov_deg * _DEG
    min_front = _sector_min(scan, angles, valid, -front_half, front_half)
    min_left = _sector_min(scan, angles, valid, side_lo, side_hi)
    min_right = _sector_min(scan, angles, valid, -side_hi, -side_lo)

    # Only project obstacles within the forward hemisphere (<=95 deg) and
    # outside Husky's inner chassis core (0.55 m) so rear-chassis/arch self-hits
    # from the 270 deg SICK LMS1xx never paint lethal cells onto the robot itself.
    near = valid & (scan < config.lidar_avoid_dist_m) & (np.abs(angles) <= 95.0 * _DEG)
    if np.any(near):
        r = scan[near]
        a = angles[near]
        # 传感器安装点先随底盘位姿旋转平移，再叠加每个回波的角度。
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        sx = x + cos_yaw * sensor_offset_xy[0] - sin_yaw * sensor_offset_xy[1]
        sy = y + sin_yaw * sensor_offset_xy[0] + cos_yaw * sensor_offset_xy[1]
        wx = sx + r * np.cos(yaw + a)
        wy = sy + r * np.sin(yaw + a)
        keep_ext = np.hypot(wx - x, wy - y) > 0.55
        if np.any(keep_ext):
            r = r[keep_ext]
            wx = wx[keep_ext]
            wy = wy[keep_ext]
            order = np.argsort(r, kind="stable")
            pts = np.stack((wx[order], wy[order]), axis=1).astype(_POINT_DTYPE)
        else:
            pts = empty_pts
    else:
        pts = empty_pts

    return LidarScanSummary(
        min_front_m=min_front,
        min_left_m=min_left,
        min_right_m=min_right,
        blocked=bool(min_front < config.lidar_stop_dist_m),
        obstacle_points_world=pts,
    )


# ---------------------------------------------------------------------------
# 路径跟踪控制器
# ---------------------------------------------------------------------------


def _wrap_angle(angle: float) -> float:
    """把角度归一化到 ``[-pi, pi)``。"""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


class UgvPathController:
    """Husky 差速底盘的 Pure Pursuit + 激光护盾控制器。

    状态机模式：
    ``TRACKING`` / ``ROTATE_IN_PLACE`` / ``AVOIDING`` / ``EMERGENCY_STOP``
    / ``ARRIVED`` / ``IDLE``。``AVOIDING`` 仅表示前方 ``stop..slow`` 区间内
    正在降速绕行；真正触发停车时一定返回 ``EMERGENCY_STOP`` 且
    ``blocked=True``。
    """

    def __init__(self, config: ControllerConfig | None = None) -> None:
        self.config = config if config is not None else ControllerConfig()
        self._path = np.zeros((0, 2), dtype=np.float64)
        self._path_s = np.zeros(0, dtype=np.float64)
        self._path_yaw = np.zeros(0, dtype=np.float64)
        self._total_s = 0.0
        self._last_idx = 0
        self._last_v = 0.0
        self._pose_hist: deque[tuple[float, float, float]] = deque(maxlen=4096)
        self._rotate_latch = False
        self._avoid_sign: float = 0.0
        self._blocked_since_s: float | None = None
        self._stuck_since_s: float | None = None
        self._backup_until_s: float = -math.inf

    # -- 生命周期 ---------------------------------------------------------

    def reset(self) -> None:
        """清空路径、进度、卡滞窗口与转向锁存，回到 ``IDLE``。"""
        self._path = np.zeros((0, 2), dtype=np.float64)
        self._path_s = np.zeros(0, dtype=np.float64)
        self._path_yaw = np.zeros(0, dtype=np.float64)
        self._total_s = 0.0
        self._last_idx = 0
        self._last_v = 0.0
        self._pose_hist.clear()
        self._rotate_latch = False
        self._avoid_sign = 0.0
        self._blocked_since_s = None
        self._stuck_since_s = None
        self._backup_until_s = -math.inf

    def set_path(self, path_xy: np.ndarray, now_s: float = 0.0) -> None:
        """设置待跟踪折线路径 ``[N, 2]``（``callis_map`` 世界系）。

        ``now_s`` 仅用于接口对称，路径切换后卡滞窗口必然从新时刻重新累计。
        连续重复点会被剔除；少于两点的路径退化为“单目标点”模式。
        """
        del now_s  # 路径切换本身即重置时间基准，无需额外使用该时间戳
        arr = np.asarray(path_xy, dtype=np.float64)
        if arr.size == 0:
            self.reset()
            return
        if arr.ndim == 1:
            if arr.size != 2:
                raise ValueError("path_xy 需要形状 [N, 2]")
            arr = arr.reshape(1, 2)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"path_xy 需要形状 [N, 2]，得到 {arr.shape}")
        arr = arr[np.isfinite(arr).all(axis=1)]

        # 剔除零长度段，避免投影时分母为 0。
        if arr.shape[0] >= 2:
            keep = [0]
            for i in range(1, arr.shape[0]):
                if np.linalg.norm(arr[i] - arr[keep[-1]]) > 1e-6:
                    keep.append(i)
            arr = arr[keep]

        self.reset()
        self._path = np.ascontiguousarray(arr, dtype=np.float64)
        n = self._path.shape[0]
        if n >= 2:
            diffs = np.diff(self._path, axis=0)
            seg_len = np.linalg.norm(diffs, axis=1)
            self._path_s = np.concatenate(([0.0], np.cumsum(seg_len)))
            self._path_yaw = np.arctan2(diffs[:, 1], diffs[:, 0])
            self._total_s = float(self._path_s[-1])
        else:
            self._path_s = np.zeros(n, dtype=np.float64)
            self._path_yaw = np.zeros(n, dtype=np.float64)
            self._total_s = 0.0

    @property
    def has_path(self) -> bool:
        return self._path.shape[0] > 0

    @property
    def path_length_m(self) -> float:
        return self._total_s

    # -- 几何工具 ---------------------------------------------------------

    def _search_segments(
        self, i0: int, i1: int, x: float, y: float
    ) -> tuple[float, int, float, float, float]:
        """在闭区间线段 ``[i0, i1]`` 上找最近投影，返回 ``(d2, j, t, px, py)``。"""
        path = self._path
        best_d2 = math.inf
        best_j = i0
        best_t = 0.0
        best_px = float(path[i0, 0])
        best_py = float(path[i0, 1])
        for j in range(i0, i1 + 1):
            ax, ay = float(path[j, 0]), float(path[j, 1])
            bx, by = float(path[j + 1, 0]), float(path[j + 1, 1])
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 <= _EPS:
                continue
            t = ((x - ax) * dx + (y - ay) * dy) / l2
            t = _clamp(t, 0.0, 1.0)
            px, py = ax + t * dx, ay + t * dy
            d2 = (x - px) ** 2 + (y - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_j = j
                best_t = t
                best_px, best_py = px, py
        return best_d2, best_j, best_t, best_px, best_py

    def _project_to_path(self, x: float, y: float) -> tuple[int, float, float, float]:
        """把位姿投影到路径前进窗口内的最近线段。

        返回 ``(segment_idx, s_progress, cross_track_m, tangent_yaw)``。搜索
        只从 ``_last_idx`` 向前推进，因此环形路径闭合处不会跳回起点。当机器人
        距当前窗口内的路径仍超过 2.5 m（如刚初始化在路径末端附近）时，再沿
        ``>= _last_idx`` 做一次全局前向搜索，保证仍能收敛到最近的前方路段。
        """
        path = self._path
        s = self._path_s
        n = path.shape[0]
        if n < 2:
            return 0, 0.0, 0.0, 0.0

        i0 = min(self._last_idx, n - 2)
        max_span = max(4.0, 2.0 * self.config.lookahead_max_m)
        i1 = int(np.searchsorted(s, s[i0] + max_span, side="right")) - 1
        i1 = min(max(i1, i0), n - 2)

        best_d2, best_j, best_t, best_px, best_py = self._search_segments(
            i0, i1, x, y
        )
        far_radius = max(2.5, 3.0 * self.config.goal_tolerance_m)
        if best_d2 > far_radius * far_radius and i1 < n - 2:
            alt = self._search_segments(i0, n - 2, x, y)
            if alt[0] < best_d2:
                best_d2, best_j, best_t, best_px, best_py = alt

        seg_len = float(s[best_j + 1] - s[best_j])
        s_prog = float(s[best_j] + best_t * seg_len)
        tangent = float(self._path_yaw[best_j])
        # 左法向为 (-sin, cos)，与残差点乘即为带符号横向误差（左正右负）。
        cross = -math.sin(tangent) * (x - best_px) + math.cos(tangent) * (y - best_py)
        self._last_idx = max(self._last_idx, best_j)
        return best_j, s_prog, cross, tangent

    def _point_at_s(self, s_target: float) -> tuple[np.ndarray, float]:
        """按弧长插值路径点，超出末端时返回终点。"""
        n = self._path.shape[0]
        if s_target >= self._total_s or n < 2:
            return self._path[-1].copy(), float(self._path_yaw[-1])
        j = int(np.searchsorted(self._path_s, s_target, side="right")) - 1
        j = min(max(j, 0), n - 2)
        seg_len = float(self._path_s[j + 1] - self._path_s[j])
        frac = 0.0 if seg_len <= _EPS else (s_target - self._path_s[j]) / seg_len
        point = self._path[j] + frac * (self._path[j + 1] - self._path[j])
        return point, float(self._path_yaw[j])

    # -- 卡滞检测 ---------------------------------------------------------

    def _update_stuck(self, x: float, y: float, now_s: float) -> bool:
        """滑动窗口位移小于阈值则判定卡滞；触发后清空窗口避免连报。"""
        hist = self._pose_hist
        if hist and now_s < hist[-1][0]:
            hist.clear()  # 时间回绕 / 仿真重播
        hist.append((float(now_s), x, y))

        window = self.config.stuck_window_s
        while len(hist) > 2 and now_s - hist[0][0] > window:
            hist.popleft()
        if len(hist) < 2:
            return False

        span = now_s - hist[0][0]
        if span < 0.8 * window:
            return False
        disp = math.hypot(x - hist[0][1], y - hist[0][2])
        if disp < self.config.stuck_min_progress_m:
            hist.clear()
            return True
        return False

    # -- 主控制入口 -------------------------------------------------------

    def compute_control(
        self,
        pose_xyyaw: tuple[float, float, float],
        now_s: float,
        scan_summary: LidarScanSummary | None = None,
    ) -> ControlCommand:
        """根据当前位姿与（可选）激光摘要计算差速速度指令。"""
        cfg = self.config
        try:
            x, y, yaw = (float(v) for v in pose_xyyaw)
        except (TypeError, ValueError) as exc:
            raise ValueError("pose_xyyaw 需要 (x, y, yaw) 三个数值") from exc
        if not all(math.isfinite(v) for v in (x, y, yaw, float(now_s))):
            raise ValueError("pose_xyyaw / now_s 必须为有限数值")
        yaw = _wrap_angle(yaw)

        scan = scan_summary
        min_front = float(scan.min_front_m) if scan is not None else math.inf
        min_left = float(scan.min_left_m) if scan is not None else math.inf
        min_right = float(scan.min_right_m) if scan is not None else math.inf
        min_lidar = min(min_front, min_left, min_right)

        if not self.has_path:
            return ControlCommand(min_lidar_m=min_lidar, mode="IDLE")

        goal = self._path[-1]
        goal_dist = math.hypot(float(goal[0]) - x, float(goal[1]) - y)

        # 单点路径：没有切线可跟，直接朝目标点收敛。
        if self._path.shape[0] < 2:
            if goal_dist <= cfg.goal_tolerance_m:
                self._pose_hist.clear()
                return ControlCommand(
                    arrived=True,
                    goal_dist_m=goal_dist,
                    min_lidar_m=min_lidar,
                    closest_path_idx=0,
                    mode="ARRIVED",
                )
            stuck = self._update_stuck(x, y, now_s)
            heading_err = _wrap_angle(
                math.atan2(float(goal[1]) - y, float(goal[0]) - x) - yaw
            )
            if abs(heading_err) > cfg.rotate_in_place_deg * _DEG:
                v, w = 0.0, _clamp(1.6 * heading_err, -cfg.max_angular_radps, cfg.max_angular_radps)
                mode = "ROTATE_IN_PLACE"
            else:
                v = _clamp(0.8 * goal_dist, 0.0, cfg.max_linear_mps)
                v = max(v, min(cfg.min_linear_mps, 0.8 * goal_dist))
                w = _clamp(1.8 * heading_err, -cfg.max_angular_radps, cfg.max_angular_radps)
                mode = "TRACKING"
            return self._finish_command(
                cfg, scan, x, y, now_s, v, w, goal_dist, 0, 0.0,
                stuck, mode, min_lidar,
            )

        idx, s_prog, cross, tangent = self._project_to_path(x, y)
        path_err = _wrap_angle(tangent - yaw)
        rotate_threshold = cfg.rotate_in_place_deg * _DEG

        # 闭环路径首尾常重合，不能只凭“离终点近”判到达，否则起点会立即
        # ARRIVED。再要求剩余弧长足够短；短路径退化时只看几何距离。
        remaining = max(0.0, self._total_s - s_prog)
        arrive_arc = max(2.0 * cfg.goal_tolerance_m, 1.0)
        if goal_dist <= cfg.goal_tolerance_m and (
            remaining <= arrive_arc or self._total_s <= arrive_arc
        ):
            self._pose_hist.clear()
            return ControlCommand(
                arrived=True,
                goal_dist_m=goal_dist,
                min_lidar_m=min_lidar,
                closest_path_idx=int(idx),
                cross_track_error_m=float(cross),
                mode="ARRIVED",
            )

        stuck = self._update_stuck(x, y, now_s)

        # 转向锁存：进入大航向差后，需回落到 60% 阈值才恢复跟踪，抑制抖动。
        if abs(path_err) > rotate_threshold:
            self._rotate_latch = True
        elif abs(path_err) < 0.6 * rotate_threshold:
            self._rotate_latch = False

        if self._rotate_latch:
            v = 0.0
            w = _clamp(1.6 * path_err, -cfg.max_angular_radps, cfg.max_angular_radps)
            mode = "ROTATE_IN_PLACE"
        else:
            # 自适应前视：基础项随上次速度增长，横向误差大时适当加长，
            # 避免远离路径时 Pure Pursuit 以过小的前视距离切内弯。
            v_ref = max(abs(self._last_v), cfg.min_linear_mps)
            lookahead = cfg.lookahead_min_m + cfg.lookahead_gain * v_ref
            lookahead = max(lookahead, min(cfg.lookahead_max_m, 0.9 * abs(cross) + 0.6))
            lookahead = _clamp(lookahead, cfg.lookahead_min_m, cfg.lookahead_max_m)

            target, _ = self._point_at_s(s_prog + lookahead)
            dx = float(target[0]) - x
            dy = float(target[1]) - y
            cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
            lx = cos_yaw * dx + sin_yaw * dy
            ly = -sin_yaw * dx + cos_yaw * dy
            alpha = math.atan2(ly, lx)
            ld_actual = max(math.hypot(lx, ly), 1e-3)
            curvature = 2.0 * math.sin(alpha) / ld_actual

            v = cfg.max_linear_mps
            v *= 1.0 / (1.0 + 0.35 * abs(cross))          # 横向误差惩罚
            v *= _clamp(math.cos(alpha), 0.25, 1.0)       # 大朝向偏差降速
            if goal_dist < cfg.slow_down_dist_m:
                v *= _clamp(goal_dist / cfg.slow_down_dist_m, 0.15, 1.0)
            if goal_dist > 2.0 * cfg.goal_tolerance_m:
                v = max(v, cfg.min_linear_mps)

            w = v * curvature
            if abs(w) > cfg.max_angular_radps:
                # 角速度饱和时同步降速，避免差速底盘被要求走不可实现的圆弧。
                w = math.copysign(cfg.max_angular_radps, w)
                if abs(curvature) > _EPS:
                    v = min(v, cfg.max_angular_radps / abs(curvature))
            mode = "TRACKING"

        # 卡滞逃生：首次进入卡滞先原地朝开阔侧试探；持续 >1.5 s 仍受困则执行倒车弧线脱困。
        if stuck and min_front >= cfg.lidar_stop_dist_m:
            if self._stuck_since_s is None:
                self._stuck_since_s = float(now_s)
            if self._avoid_sign == 0.0:
                self._avoid_sign = 1.0 if min_left >= min_right else -1.0
            if float(now_s) - self._stuck_since_s >= 1.5:
                self._backup_until_s = max(self._backup_until_s, float(now_s) + 1.6)
                self._stuck_since_s = None
                self._pose_hist.clear()
            v = 0.0
            w = self._avoid_sign * 0.75 * cfg.max_angular_radps
            mode = "ROTATE_IN_PLACE"
        else:
            self._stuck_since_s = None

        return self._finish_command(
            cfg, scan, x, y, now_s, v, w, goal_dist, idx, cross,
            stuck, mode, min_lidar,
        )

    # -- 激光护盾 + 指令收尾 ---------------------------------------------

    def _finish_command(
        self,
        cfg: ControllerConfig,
        scan: LidarScanSummary | None,
        x: float,
        y: float,
        now_s: float,
        v: float,
        w: float,
        goal_dist: float,
        idx: int,
        cross: float,
        stuck: bool,
        mode: str,
        min_lidar: float,
    ) -> ControlCommand:
        """叠加激光护盾（含方向滞回与倒车弧线脱困），统一限幅后生成 :class:`ControlCommand`。"""
        del x, y
        blocked = False
        allow_reverse = False
        t_now = float(now_s)

        if scan is not None:
            front = scan.min_front_m
            left = scan.min_left_m
            right = scan.min_right_m

            if t_now < self._backup_until_s:
                # 正在执行定时倒车弧线脱困（避免在树干/马路牙子前原地打转磨轮）。
                if self._avoid_sign == 0.0:
                    self._avoid_sign = 1.0 if left >= right else -1.0
                v = -0.28
                w = -self._avoid_sign * 0.55 * cfg.max_angular_radps
                mode = "EMERGENCY_STOP"
                blocked = True
                allow_reverse = True
            elif front < cfg.lidar_stop_dist_m:
                # 一级护盾：立即停车并锁存更开阔转向方向（滞回消除左右抖动）；
                # 若持续阻塞 >= 1.2 s，则自动转入 1.6 s 倒车弧线脱困。
                if self._avoid_sign == 0.0:
                    self._avoid_sign = 1.0 if left >= right else -1.0
                if self._blocked_since_s is None:
                    self._blocked_since_s = t_now
                elif t_now - self._blocked_since_s >= 1.2:
                    self._backup_until_s = t_now + 1.6
                    self._blocked_since_s = None
                    v = -0.28
                    w = -self._avoid_sign * 0.55 * cfg.max_angular_radps
                    allow_reverse = True
                if not allow_reverse:
                    v = 0.0
                    w = self._avoid_sign * 0.80 * cfg.max_angular_radps
                mode = "EMERGENCY_STOP"
                blocked = True
            else:
                self._blocked_since_s = None
                if front >= cfg.lidar_slow_dist_m:
                    self._avoid_sign = 0.0

                # 二级护盾：stop..slow 平滑降速（smoothstep 保证速度连续）。
                if front < cfg.lidar_slow_dist_m:
                    span = max(cfg.lidar_slow_dist_m - cfg.lidar_stop_dist_m, _EPS)
                    ratio = _clamp(
                        (front - cfg.lidar_stop_dist_m) / span, 0.0, 1.0
                    )
                    smooth = ratio * ratio * (3.0 - 2.0 * ratio)
                    v *= smooth
                    if v > 0.0 and v < 0.5 * cfg.min_linear_mps:
                        v = 0.0  # 低于蠕行死区直接停转，避免堵转
                    mode = "AVOIDING"

                # 左右斥力偏航：障碍越近压力越大，合力方向背离更近的一侧。
                avoid = cfg.lidar_avoid_dist_m
                left_p = 0.0 if left >= avoid else ((avoid - left) / avoid) ** 2
                right_p = 0.0 if right >= avoid else ((avoid - right) / avoid) ** 2
                w += (
                    cfg.lidar_avoid_gain
                    * (right_p - left_p)
                    * 0.65
                    * cfg.max_angular_radps
                )
        elif t_now < self._backup_until_s:
            if self._avoid_sign == 0.0:
                self._avoid_sign = 1.0
            v = -0.28
            w = -self._avoid_sign * 0.55 * cfg.max_angular_radps
            mode = "ROTATE_IN_PLACE"
            allow_reverse = True

        if blocked:
            stuck = False

        min_v = -0.35 if allow_reverse else 0.0
        v = _clamp(v if math.isfinite(v) else 0.0, min_v, cfg.max_linear_mps)
        w = _clamp(w if math.isfinite(w) else 0.0, -cfg.max_angular_radps, cfg.max_angular_radps)
        self._last_v = v

        return ControlCommand(
            linear_mps=float(v),
            angular_radps=float(w),
            arrived=False,
            blocked=bool(blocked),
            stuck=bool(stuck),
            closest_path_idx=int(idx),
            cross_track_error_m=float(cross),
            goal_dist_m=float(goal_dist),
            min_lidar_m=float(min_lidar),
            mode=mode,
        )