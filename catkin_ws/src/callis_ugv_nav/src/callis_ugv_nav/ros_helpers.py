"""Pure-Python ROS message parsing and grid serialization helpers for UGV navigation."""

from __future__ import annotations

import json
import math
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np


def _msg_attr(message: Any, name: str, default: Any = None) -> Any:
    if isinstance(message, Mapping):
        return message.get(name, default)
    return getattr(message, name, default)


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "y"}
    return bool(value)


def _quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        return 0.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _pose_xyyaw_from_msg(msg: Any) -> Optional[Tuple[float, float, float]]:
    """从 PoseStamped / Odometry / PoseWithCovarianceStamped 提取 ``(x, y, yaw)``。"""

    pose: Any = _msg_attr(msg, "pose", None)
    if pose is None and _msg_attr(msg, "position", None) is not None:
        pose = msg
    if pose is None:
        return None
    nested = _msg_attr(pose, "pose", None)
    if nested is not None:
        pose = nested
    position = _msg_attr(pose, "position", None)
    orientation = _msg_attr(pose, "orientation", None)
    if position is None:
        return None
    try:
        x = float(_msg_attr(position, "x", 0.0))
        y = float(_msg_attr(position, "y", 0.0))
    except (TypeError, ValueError):
        return None
    yaw = 0.0
    if orientation is not None:
        try:
            yaw = _quaternion_to_yaw(
                float(_msg_attr(orientation, "x", 0.0)),
                float(_msg_attr(orientation, "y", 0.0)),
                float(_msg_attr(orientation, "z", 0.0)),
                float(_msg_attr(orientation, "w", 1.0)),
            )
        except (TypeError, ValueError):
            yaw = 0.0
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
        return None
    return x, y, yaw


def _parse_mission_text(raw: Any) -> Optional[str]:
    """支持纯文本或 JSON ``{"mission": ...}`` 的任务消息。"""

    text = str(raw or "").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return text
    if isinstance(payload, str):
        return payload.strip() or None
    if isinstance(payload, Mapping):
        for key in ("mission", "text", "goal", "command", "target"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        for key in ("goal_xy", "xy", "target_xy", "position"):
            value = payload.get(key)
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                try:
                    return f"{float(value[0])},{float(value[1])}"
                except (TypeError, ValueError):
                    continue
    return text


def _parse_command_text(raw: Any) -> Optional[str]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return text
    if isinstance(payload, str):
        return payload.strip() or None
    if isinstance(payload, Mapping):
        for key in ("command", "cmd", "action"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return text


def _summarize_localization_stats(raw: Any) -> dict[str, Any]:
    """提取 UGV 定位遥测的关键指标（纯函数，无 ROS 依赖）。"""

    if not isinstance(raw, Mapping):
        return {"localization_mode": "unknown"}
    attempts = int(raw.get("reg_attempts", 0) or 0)
    rejected = int(raw.get("reg_rejected", 0) or 0)
    reject_ratio = raw.get("reg_reject_ratio")
    if reject_ratio is None:
        reject_ratio = (rejected / attempts) if attempts > 0 else 0.0
    return {
        "localization_mode": str(raw.get("localization_mode") or "reg"),
        "locked": bool(raw.get("locked", False)),
        "xy_rmse_m": float(raw.get("xy_rmse_m", 0.0) or 0.0),
        "locked_xy_rmse_m": float(raw.get("locked_xy_rmse_m", 0.0) or 0.0),
        "max_err_xy_m": float(raw.get("max_err_xy_m", 0.0) or 0.0),
        "locked_max_err_xy_m": float(raw.get("locked_max_err_xy_m", 0.0) or 0.0),
        "reg_attempts": attempts,
        "reg_accepted": int(raw.get("reg_accepted", 0) or 0),
        "reg_rejected": rejected,
        "reg_reject_ratio": float(reject_ratio),
        "consecutive_rejects": int(raw.get("consecutive_rejects", 0) or 0),
        "relock_count": int(raw.get("relock_count", 0) or 0),
    }


def _parse_uav_status(raw: Any) -> dict:
    text = str(raw or "").strip()
    if not text:
        return {}
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return {"state": text, "raw": text}
    if isinstance(payload, Mapping):
        return dict(payload)
    return {"state": str(payload), "raw": text}


def _uav_pose_from_status(status: Any) -> Optional[Tuple[float, float]]:
    if not isinstance(status, Mapping):
        return None
    for key in ("uav_xy", "pose_xyyaw", "pose", "position", "xy", "target_xy", "uav_pose"):
        value = status.get(key)
        if value is None:
            continue
        if isinstance(value, Mapping):
            try:
                return float(value["x"]), float(value["y"])
            except (KeyError, TypeError, ValueError):
                continue
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            try:
                return float(value[0]), float(value[1])
            except (TypeError, ValueError):
                continue
    try:
        return float(status["x"]), float(status["y"])
    except (KeyError, TypeError, ValueError):
        return None


def _occupancy_data(grid: Any) -> List[int]:
    cost = np.asarray(getattr(grid, "cost"))
    if cost.ndim != 2:
        raise ValueError(f"代价图需要二维数组，得到 {cost.shape}")
    flat = cost.reshape(-1)
    values = np.clip(flat, -1, 100).astype(np.int8, copy=True)
    values[flat < 0] = -1
    return values.tolist()
