#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS 1 薄适配器：低空空地协同地面无人车语义导航（[low-alt] 专属）。

本文件只负责 ROS I/O，不包含任何导航算法：

* :mod:`traversability_grid` 把三维语义点云投影成 2.5D 代价图；
* :mod:`semantic_planner` 在代价图上做语义加权 A*；
* :mod:`ugv_controller` 做 Pure Pursuit + 2D 激光护盾；
* :mod:`air_ground_coordinator` 串联三者并调度 UAV 盲区补扫。

顶层刻意不导入 ``rospy``，因此 ``load_yaml_config``、``load_static_map_npz``、
``parse_goal_arg``、``unpack_semantic_pointcloud2`` 与 ``build_parser`` 可以在
无 ROS 环境、单元测试和离线回放中直接复用。ROS 消息类型只在 ``main()``
内部延迟导入。

坐标约定与算法模块一致：``x`` 向前、``y`` 向左、``yaw`` 绕 ``+z`` 逆时针；
代价图与发布的消息统一使用 ``callis_map`` 坐标系。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import signal
import sys
import tempfile
import threading
import time
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

_LOGGER = logging.getLogger(__name__)

# 允许直接 `python3 scripts/ugv_nav_node.py` 与被 catkin_install_python 安装后
# 都能导入同目录的纯 Python 模块。
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

_PACKAGE_DIR = os.path.dirname(_SCRIPT_DIR)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_PACKAGE_DIR)))
_DEFAULT_CONFIG_PATH = os.path.join(_PACKAGE_DIR, "config", "ugv_nav.yaml")
_DEFAULT_SEMANTIC_CLASSES_PATH = os.path.join(
    os.path.dirname(_PACKAGE_DIR),
    "callis_road_segmentation",
    "config",
    "semantic_classes_v1.json",
)

# semantic_classes_v1.json 的默认色表。文件存在时会优先读取 JSON；这里的
# 常量只是为了让纯函数在没有仓库配置文件的离线环境中仍然可用。
_DEFAULT_CLASS_IDS = np.arange(9, dtype=np.uint8)
_DEFAULT_CLASS_COLORS = np.asarray(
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

_PALETTE_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}

# PointField.datatype -> (numpy 标量格式, 字节数)
_DATATYPE_FORMATS = {
    1: ("i1", 1),   # INT8
    2: ("u1", 1),   # UINT8
    3: ("i2", 2),   # INT16
    4: ("u2", 2),   # UINT16
    5: ("i4", 4),   # INT32
    6: ("u4", 4),   # UINT32
    7: ("f4", 4),   # FLOAT32
    8: ("f8", 8),   # FLOAT64
}

_SEMANTIC_COLOR_ENV = "CALLIS_SEMANTIC_CLASSES_JSON"


# ---------------------------------------------------------------------------
# 纯 Python 辅助函数（不依赖 rospy）
# ---------------------------------------------------------------------------


def load_yaml_config(path: str) -> dict:
    """读取 YAML 配置文件并返回顶层字典。

    只依赖 PyYAML；找不到文件、解析失败或顶层不是映射时抛出异常，让节点在
    启动阶段快速失败，而不是带着默认参数静默运行。
    """

    if path is None:
        raise ValueError("config path 不能为空")
    config_path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    with open(config_path, "r", encoding="utf-8") as stream:
        text = stream.read()

    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - ROS 环境通常自带 PyYAML
        raise RuntimeError("读取 YAML 配置需要 PyYAML（python3-yaml）") from exc

    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML 顶层必须是映射，得到 {type(data).__name__}")
    return data


def _find_npz_array(npz: Any, candidates: Sequence[str]) -> Any | None:
    """按候选键名在 ``np.load`` 结果中查找数组（大小写不敏感）。"""

    names = list(getattr(npz, "files", ()) or ())
    lower_map = {str(name).lower(): name for name in names}
    for candidate in candidates:
        key = lower_map.get(str(candidate).lower())
        if key is not None:
            return npz[key]
    # 兼容 `final_semantic_map_v2.npz` 之类的带前后缀键名。
    for name in names:
        lowered = str(name).lower()
        for candidate in candidates:
            if str(candidate).lower() in lowered:
                return npz[name]
    return None


def _points_to_array(array: Any) -> np.ndarray:
    """把点数组统一成未过滤的 ``float64 [N, 3]``。"""

    arr = np.asarray(array)
    if arr.dtype.names:
        field_map = {str(name).lower(): name for name in arr.dtype.names}
        try:
            names = [field_map["x"], field_map["y"], field_map["z"]]
        except KeyError as exc:
            raise ValueError("结构化点数组缺少 x/y/z 字段") from exc
        arr = np.stack([arr[name] for name in names], axis=1)

    if arr.ndim == 1:
        if arr.size < 3:
            raise ValueError(f"点数组元素不足 3 个，得到 shape={arr.shape}")
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or min(arr.shape) < 1:
        raise ValueError(f"点数组需要形状 [N, 3]，得到 {arr.shape}")
    # 兼容以列向量保存的 (3, N) 点云；N == 3 时保持行优先。
    if arr.shape[0] == 3 and arr.shape[1] != 3:
        arr = arr.T
    if arr.shape[1] < 3:
        raise ValueError(f"点数组需要形状 [N, 3]，得到 {arr.shape}")
    return np.asarray(arr[:, :3], dtype=np.float64)


def _points_to_xyz(array: Any) -> np.ndarray:
    """把点数组统一成已剔除无效值的 ``float32 [N, 3]``。"""

    arr = _points_to_array(array)
    finite = np.isfinite(arr).all(axis=1)
    if not np.all(finite):
        arr = arr[finite]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _labels_to_uint8(array: Any, expected: int) -> np.ndarray:
    """把语义标签统一成 ``uint8 [N]``，非法/忽略值归为 Unknown(0)。"""

    arr = np.asarray(array)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    arr = arr.reshape(-1)
    if arr.size != expected:
        raise ValueError(
            f"标签数量 {arr.size} 与点数量 {expected} 不一致"
        )

    if arr.dtype.kind in "fc":
        values = np.nan_to_num(
            arr.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0
        )
        values = np.rint(values).astype(np.int64, copy=False)
    else:
        values = arr.astype(np.int64, copy=False)

    # 0..8 是 callis semantic_classes_v1 的稳定 id 空间；255 表示忽略。
    values = np.where((values >= 0) & (values <= 8), values, 0)
    return np.ascontiguousarray(values, dtype=np.uint8)


def load_static_map_npz(path: str) -> tuple[np.ndarray, np.ndarray]:
    """加载 Callis 静态三维语义地图 ``.npz``。

    兼容 ``points``/``xyz`` 与 ``labels``/``semantic_labels``/``class_ids``
    等常见键名，返回 ``(xyz float32 [N,3], labels uint8 [N])``。
    """

    if path is None:
        raise ValueError("static map path 不能为空")
    map_path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    with np.load(map_path, allow_pickle=False) as npz:
        points_raw = _find_npz_array(
            npz,
            (
                "points",
                "xyz",
                "coords",
                "coordinates",
                "vertices",
                "point_cloud",
            ),
        )
        if points_raw is None:
            raise KeyError(
                f"{map_path} 中找不到点云数组（支持 points/xyz/coords 等键名）"
            )
        labels_raw = _find_npz_array(
            npz,
            (
                "labels",
                "semantic_labels",
                "class_ids",
                "semantic_ids",
                "classes",
                "label",
            ),
        )
        raw_points = _points_to_array(points_raw)
        if labels_raw is None:
            raw_labels = np.zeros(raw_points.shape[0], dtype=np.uint8)
        else:
            raw_labels = np.asarray(labels_raw)
            if raw_labels.ndim > 1:
                raw_labels = raw_labels.reshape(-1)
            if raw_labels.size != raw_points.shape[0]:
                raise ValueError(
                    "静态地图标签数量 "
                    f"{raw_labels.size} 与点数量 {raw_points.shape[0]} 不一致"
                )

    finite = np.isfinite(raw_points).all(axis=1)
    xyz = np.ascontiguousarray(raw_points[finite], dtype=np.float32)
    if labels_raw is None:
        labels = np.zeros(xyz.shape[0], dtype=np.uint8)
    else:
        labels = _labels_to_uint8(raw_labels[finite], xyz.shape[0])
    return xyz, np.ascontiguousarray(labels, dtype=np.uint8)


def parse_goal_arg(raw: str) -> tuple[float, float] | None:
    """解析 ``"x,y"`` 形式的目标坐标；非法输入返回 ``None``。"""

    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    text = text.strip("[](){}\"' ")
    if not text:
        return None
    parts = text.split(",") if "," in text else text.split()
    if len(parts) != 2:
        return None
    try:
        x = float(parts[0].strip())
        y = float(parts[1].strip())
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def _semantic_classes_path() -> str:
    override = os.environ.get(_SEMANTIC_COLOR_ENV)
    if override:
        return os.path.abspath(os.path.expanduser(override))
    candidates = (
        _DEFAULT_SEMANTIC_CLASSES_PATH,
        os.path.join(
            _REPO_ROOT,
            "catkin_ws",
            "src",
            "callis_road_segmentation",
            "config",
            "semantic_classes_v1.json",
        ),
    )
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return candidates[0]


def _parse_hex_color(value: Any) -> tuple[int, int, int] | None:
    if isinstance(value, str):
        text = value.strip().lstrip("#")
        if len(text) == 3:
            text = "".join(ch * 2 for ch in text)
        if len(text) >= 6:
            try:
                return (
                    int(text[0:2], 16),
                    int(text[2:4], 16),
                    int(text[4:6], 16),
                )
            except ValueError:
                return None
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            return tuple(int(v) for v in value[:3])
        except (TypeError, ValueError):
            return None
    return None


def _load_palette() -> tuple[np.ndarray, np.ndarray]:
    """返回 ``(class_ids, rgb)``；优先使用仓库中的 semantic_classes_v1.json。"""

    path = _semantic_classes_path()
    cached = _PALETTE_CACHE.get(path)
    if cached is not None:
        return cached

    ids: list[int] = []
    colors: list[tuple[int, int, int]] = []
    try:
        with open(path, "r", encoding="utf-8") as stream:
            document = json.load(stream)
        classes = document.get("classes", []) if isinstance(document, dict) else []
        for entry in classes:
            if not isinstance(entry, Mapping):
                continue
            try:
                class_id = int(entry["id"])
            except (KeyError, TypeError, ValueError):
                continue
            color = _parse_hex_color(entry.get("color"))
            if color is None or not (0 <= class_id <= 255):
                continue
            ids.append(class_id)
            colors.append(color)
    except (OSError, ValueError, TypeError):
        ids = []
        colors = []

    if not ids:
        palette_ids = _DEFAULT_CLASS_IDS.copy()
        palette_rgb = _DEFAULT_CLASS_COLORS.copy()
    else:
        palette_ids = np.asarray(ids, dtype=np.uint8)
        palette_rgb = np.asarray(colors, dtype=np.uint8)

    palette_ids.setflags(write=False)
    palette_rgb.setflags(write=False)
    _PALETTE_CACHE[path] = (palette_ids, palette_rgb)
    return palette_ids, palette_rgb


def _labels_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """按 ``semantic_classes_v1.json`` 色表把 RGB 映射为类别 id。"""

    colors = np.asarray(rgb, dtype=np.uint8)
    if colors.ndim != 2 or colors.shape[1] < 3:
        raise ValueError(f"rgb 需要形状 [N, 3]，得到 {colors.shape}")
    if colors.shape[0] == 0:
        return np.zeros(0, dtype=np.uint8)

    palette_ids, palette_rgb = _load_palette()
    packed = (
        (colors[:, 0].astype(np.uint32) << 16)
        | (colors[:, 1].astype(np.uint32) << 8)
        | colors[:, 2].astype(np.uint32)
    )
    palette_packed = (
        (palette_rgb[:, 0].astype(np.uint32) << 16)
        | (palette_rgb[:, 1].astype(np.uint32) << 8)
        | palette_rgb[:, 2].astype(np.uint32)
    )
    labels = np.zeros(packed.shape[0], dtype=np.uint8)
    matched = np.zeros(packed.shape[0], dtype=bool)
    for class_id, key in zip(palette_ids.tolist(), palette_packed.tolist()):
        hit = packed == int(key)
        if np.any(hit):
            labels[hit] = np.uint8(class_id)
            matched |= hit

    if np.all(matched):
        return labels

    unmatched_idx = np.flatnonzero(~matched)
    unique, inverse = np.unique(packed[unmatched_idx], return_inverse=True)
    lookup = np.empty(unique.size, dtype=np.uint8)
    palette_i32 = palette_rgb.astype(np.int32, copy=False)
    for index, key in enumerate(unique.tolist()):
        color = np.asarray(
            (
                (int(key) >> 16) & 0xFF,
                (int(key) >> 8) & 0xFF,
                int(key) & 0xFF,
            ),
            dtype=np.int32,
        )
        delta = palette_i32 - color[None, :]
        nearest = int(np.argmin(np.sum(delta * delta, axis=1)))
        lookup[index] = np.uint8(palette_ids[nearest])
    labels[unmatched_idx] = lookup[inverse]
    return labels


def _msg_attr(message: Any, name: str, default: Any = None) -> Any:
    if isinstance(message, Mapping):
        return message.get(name, default)
    return getattr(message, name, default)


def _field_name(field: Any) -> str:
    return str(_msg_attr(field, "name", "")).strip().lower()


def unpack_semantic_pointcloud2(msg: Any) -> tuple[np.ndarray, np.ndarray]:
    """把语义 ``PointCloud2`` 解码为 ``(xyz float32 [N,3], labels uint8 [N])``。

    发布端（``callis_semantic_fusion_3d``）使用 ``x/y/z/rgb`` 四个字段，其中
    ``rgb`` 是打包到 float32 的 ``0x00RRGGBB``。这里一次性用 NumPy 结构化
    dtype + ``frombuffer`` 解码，绝不逐点 Python 循环。为兼容测试桩与其它
    发布端，也支持：

    * ``rgb`` 为 UINT32/INT32；
    * 独立的 ``r/g/b`` UINT8 字段；
    * 直接携带 ``label``/``semantic_label``/``class_id`` 字段；
    * 有组织点云的 ``row_step`` 行填充。
    """

    fields = list(_msg_attr(msg, "fields", ()) or ())
    if not fields:
        raise ValueError("PointCloud2 没有 fields")

    field_map: dict[str, Any] = {}
    for field in fields:
        name = _field_name(field)
        if name and name not in field_map:
            field_map[name] = field

    def _require(name: str, aliases: Sequence[str] = ()) -> Any:
        for candidate in (name,) + tuple(aliases):
            if candidate in field_map:
                return field_map[candidate]
        raise ValueError(f"PointCloud2 缺少字段 {name!r}")

    x_field = _require("x")
    y_field = _require("y")
    z_field = _require("z")

    data = _msg_attr(msg, "data", b"")
    if data is None:
        data = b""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        data = bytes(data)
    data = bytes(data)
    if not data:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros(0, dtype=np.uint8),
        )

    width = int(_msg_attr(msg, "width", 0) or 0)
    height = int(_msg_attr(msg, "height", 0) or 0)
    row_step = int(_msg_attr(msg, "row_step", 0) or 0)
    point_step = int(_msg_attr(msg, "point_step", 0) or 0)
    little_endian = not bool(_msg_attr(msg, "is_bigendian", False))
    prefix = "<" if little_endian else ">"

    rgb_field = field_map.get("rgb") or field_map.get("rgba")
    label_field = None
    for name in (
        "label",
        "labels",
        "semantic_label",
        "semantic_labels",
        "class_id",
        "semantic_id",
        "class",
    ):
        if name in field_map:
            label_field = field_map[name]
            break
    r_field = field_map.get("r")
    g_field = field_map.get("g")
    b_field = field_map.get("b")
    split_rgb = (
        r_field is not None and g_field is not None and b_field is not None
    )

    spec: list[tuple[str, int, str]] = []
    max_offset = 0

    def _add(
        internal_name: str,
        field: Any,
        *,
        force_format: str | None = None,
    ) -> None:
        nonlocal max_offset
        try:
            offset = int(_msg_attr(field, "offset", 0))
            datatype = int(_msg_attr(field, "datatype", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"PointCloud2 字段 {_field_name(field)!r} 非法") from exc
        fmt_info = _DATATYPE_FORMATS.get(datatype)
        if fmt_info is None:
            raise ValueError(f"不支持的 PointField datatype={datatype}")
        fmt, size = fmt_info
        if force_format is not None:
            fmt = force_format
        spec.append((internal_name, offset, prefix + fmt))
        max_offset = max(max_offset, offset + size)

    _add("x", x_field)
    _add("y", y_field)
    _add("z", z_field)

    if rgb_field is not None:
        # rgb 若声明为 FLOAT32，字节布局与 UINT32 完全相同，直接按 u4 读取。
        rgb_datatype = int(_msg_attr(rgb_field, "datatype", 0) or 0)
        if rgb_datatype not in (5, 6, 7):
            raise ValueError(
                "rgb 字段必须是 FLOAT32/UINT32/INT32 之一，"
                f"得到 datatype={rgb_datatype}"
            )
        _add("rgb", rgb_field, force_format="u4")
    elif split_rgb:
        _add("r", r_field, force_format="u1")
        _add("g", g_field, force_format="u1")
        _add("b", b_field, force_format="u1")
    elif label_field is None:
        raise ValueError("PointCloud2 缺少 rgb（或独立的 r/g/b/label）字段")

    if label_field is not None:
        _add("label", label_field)

    if point_step <= 0:
        point_step = max_offset
    point_step = max(point_step, max_offset)

    dtype = np.dtype(
        {
            "names": [item[0] for item in spec],
            "formats": [item[2] for item in spec],
            "offsets": [item[1] for item in spec],
            "itemsize": point_step,
        }
    )

    count = width * height if width > 0 and height > 0 else 0
    if count <= 0:
        count = len(data) // point_step
    else:
        count = min(count, len(data) // point_step)
    if count <= 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros(0, dtype=np.uint8),
        )

    # 有组织点云的行可能有填充字节；先按 row_step 切片再去掉每行尾部填充，
    # 这样结构化 dtype 的 itemsize=point_step 仍然能正确对齐。
    if (
        width > 0
        and height > 1
        and row_step > width * point_step
        and len(data) >= height * row_step
    ):
        rows = np.frombuffer(data, dtype=np.uint8, count=height * row_step).reshape(
            height, row_step
        )
        payload = np.ascontiguousarray(rows[:, : width * point_step]).tobytes()
    else:
        payload = data

    cloud = np.frombuffer(payload, dtype=dtype, count=count)

    xyz = np.empty((count, 3), dtype=np.float32)
    xyz[:, 0] = np.asarray(cloud["x"], dtype=np.float32)
    xyz[:, 1] = np.asarray(cloud["y"], dtype=np.float32)
    xyz[:, 2] = np.asarray(cloud["z"], dtype=np.float32)

    if label_field is not None:
        raw_labels = np.asarray(cloud["label"])
        if raw_labels.dtype.kind in "fc":
            values = np.nan_to_num(
                raw_labels.astype(np.float64, copy=False),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            values = np.rint(values).astype(np.int64, copy=False)
        else:
            values = raw_labels.astype(np.int64, copy=False)
        values = np.where((values >= 0) & (values <= 8), values, 0)
        labels = np.ascontiguousarray(values, dtype=np.uint8)
    else:
        if rgb_field is not None:
            packed = np.asarray(cloud["rgb"]).astype(np.uint32, copy=False)
            red = ((packed >> 16) & 0xFF).astype(np.uint8)
            green = ((packed >> 8) & 0xFF).astype(np.uint8)
            blue = (packed & 0xFF).astype(np.uint8)
        else:
            red = np.asarray(cloud["r"], dtype=np.uint8)
            green = np.asarray(cloud["g"], dtype=np.uint8)
            blue = np.asarray(cloud["b"], dtype=np.uint8)
        rgb = np.stack((red, green, blue), axis=1).astype(np.uint8, copy=False)
        labels = _labels_from_rgb(rgb)

    finite = np.isfinite(xyz).all(axis=1)
    if not np.all(finite):
        xyz = xyz[finite]
        labels = labels[finite]

    return (
        np.ascontiguousarray(xyz, dtype=np.float32),
        np.ascontiguousarray(labels, dtype=np.uint8),
    )


def build_parser() -> argparse.ArgumentParser:
    """构造命令行走参数解析器（纯函数，不依赖 ROS）。"""

    parser = argparse.ArgumentParser(
        prog="ugv_nav_node.py",
        description=(
            "CALLIS 低空空地协同 UGV 语义导航 ROS 1 适配器："
            "消费三维语义地图，规划并跟踪全局路径，同时调度 UAV 盲区补扫。"
        ),
    )
    parser.add_argument(
        "--config",
        default=_DEFAULT_CONFIG_PATH,
        help="ugv_nav.yaml 路径（默认：%(default)s）",
    )
    parser.add_argument(
        "--backend",
        choices=("move_base", "legacy"),
        default="move_base",
        help="导航规划与控制后端：move_base（ROS 1 move_base + TEB）或 legacy（Pure Pursuit + 2D 斥力）",
    )
    parser.add_argument(
        "--static-map-max-vis-points",
        type=int,
        default=0,
        help="静态地图发布到 RViz 的最大点数（0 表示不截断、全分辨率发布；默认：0）",
    )
    parser.add_argument(
        "--static-map-npz",
        default=None,
        help="启动时加载的静态三维语义地图 .npz（可选）",
    )
    parser.add_argument(
        "--goal",
        default=None,
        help="启动时设置的初始目标，格式 'x,y'（可选）",
    )
    parser.add_argument(
        "--enable-uav-scout",
        action="store_true",
        help="未知盲区比例超阈值时请求 UAV 主动补扫",
    )
    parser.add_argument(
        "--scout-policy",
        choices=("sequential", "leapfrog"),
        default="sequential",
        help="空地协同策略：sequential（范式 A 先探后行，确认全走廊连通后再发车）或 leapfrog（范式 C 并发蛙跳）",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Web 控制台产物目录（代价图 PNG、轨迹与摘要）",
    )
    parser.add_argument(
        "--rate-hz",
        type=float,
        default=20.0,
        help="主循环频率（默认：%(default)s）",
    )
    parser.add_argument(
        "--map-topic",
        default="/callis/live/semantic_map",
        help="在线三维语义点云话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--pose-topic",
        default="/callis/ugv/pose",
        help="UGV 位姿话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--localization-stats-topic",
        default="/callis/ugv/localization_stats",
        help="UGV 定位统计 JSON 话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--scan-topic",
        default="/front/scan",
        help="2D 激光话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--cmd-vel-topic",
        default="/cmd_vel",
        help="底盘速度话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--costmap-topic",
        default="/callis/ugv/costmap",
        help="2.5D 代价图话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--path-topic",
        default="/callis/ugv/global_path",
        help="全局路径话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--status-topic",
        default="/callis/ugv/status",
        help="导航状态 JSON 话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--goal-topic",
        default="/callis/ugv/goal",
        help="目标 PoseStamped 话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--mission-topic",
        default="/callis/ugv/mission",
        help="任务文本话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--command-topic",
        default="/callis/ugv/command",
        help="高层命令话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--uav-mission-topic",
        default="/callis/active_recon/mission",
        help="UAV 补扫请求话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--uav-status-topic",
        default="/callis/active_recon/status",
        help="UAV 补扫状态话题（默认：%(default)s）",
    )
    parser.add_argument(
        "--sam-road-graph",
        default="",
        help="可选 SAM-Road 卫星路网 road_graph.json 路径；启用后优先沿路网规划 UAV 全局路线",
    )
    parser.add_argument(
        "--map-origin-x",
        type=float,
        default=3.0,
        help="callis_map 原点在 Gazebo/卫星世界坐标系中的 X 偏移（默认：3.0）",
    )
    parser.add_argument(
        "--map-origin-y",
        type=float,
        default=0.0,
        help="callis_map 原点在 Gazebo/卫星世界坐标系中的 Y 偏移（默认：0.0）",
    )
    parser.add_argument(
        "--uav-cruise-altitude",
        type=float,
        default=7.0,
        help="SAM-Road UAV 全局航线巡航高度（默认：7.0 m）",
    )
    return parser


# ---------------------------------------------------------------------------
# 模块兼容层
# ---------------------------------------------------------------------------


def _install_grid_compatibility(trav_module: Any) -> None:
    """给 ``TraversabilityGrid`` 补上协调器/规划器期望的只读别名。

    四个算法模块由不同接口约定独立演进：代价图容器使用 ``cost`` /
    ``semantic_id`` / ``resolution_m``，而 A* 与协同状态机按
    ``labels`` / ``semantic_labels`` 读取语义层。这里在运行时挂载只读
    property 与一个工厂类方法，不修改算法源文件，也不复制算法逻辑。
    """

    grid_cls = getattr(trav_module, "TraversabilityGrid", None)
    build_func = getattr(trav_module, "build_traversability_grid", None)
    if grid_cls is None or not callable(build_func):
        return

    if not hasattr(grid_cls, "labels"):
        setattr(
            grid_cls,
            "labels",
            property(lambda self: getattr(self, "semantic_id")),
        )
    if not hasattr(grid_cls, "semantic_labels"):
        setattr(
            grid_cls,
            "semantic_labels",
            property(lambda self: getattr(self, "semantic_id")),
        )
    if not hasattr(grid_cls, "origin_xy"):
        setattr(
            grid_cls,
            "origin_xy",
            property(
                lambda self: (
                    float(self.origin_x),
                    float(self.origin_y),
                )
            ),
        )

    if callable(getattr(grid_cls, "from_semantic_points", None)):
        return

    config_cls = getattr(trav_module, "TraversabilityConfig", None)

    def _from_semantic_points(
        cls: Any,
        xyz: np.ndarray,
        labels: np.ndarray,
        config: Any = None,
        **kwargs: Any,
    ) -> Any:
        del cls
        if config is None:
            if config_cls is None:
                raise TypeError("缺少 TraversabilityConfig")
            config = config_cls()
        return build_func(xyz, labels, config, **kwargs)

    setattr(
        grid_cls,
        "from_semantic_points",
        classmethod(_from_semantic_points),
    )


def _load_algorithm_modules() -> dict[str, Any]:
    """延迟导入四个纯 Python 算法模块并安装兼容别名。"""

    import air_ground_coordinator as coordinator_module
    import corridor_scout_planner as scout_planner_module
    import move_base_bridge as mb_bridge_module
    import semantic_planner as planner_module
    import traversability_grid as trav_module
    import ugv_controller as controller_module

    _install_grid_compatibility(trav_module)
    return {
        "traversability": trav_module,
        "planner": planner_module,
        "controller": controller_module,
        "coordinator": coordinator_module,
        "move_base_bridge": mb_bridge_module,
        "scout_planner": scout_planner_module,
    }


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "y"}
    return bool(value)


def _quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        return 0.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def _pose_xyyaw_from_msg(msg: Any) -> tuple[float, float, float] | None:
    """从 PoseStamped / Odometry / PoseWithCovarianceStamped 提取位姿。"""

    pose: Any = _msg_attr(msg, "pose", None)
    if pose is None and _msg_attr(msg, "position", None) is not None:
        pose = msg
    if pose is None:
        return None
    # PoseWithCovarianceStamped / Odometry 比 PoseStamped 多一层 .pose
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


def _parse_mission_text(raw: Any) -> str | None:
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


def _parse_command_text(raw: Any) -> str | None:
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
    """提取 UGV 定位遥测的关键诚实指标（纯函数，无 ROS 依赖）。"""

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


def _uav_pose_from_status(status: Any) -> tuple[float, float] | None:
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


def _json_safe(value: Any) -> Any:
    """把 NumPy 标量、数组以及 inf/nan 转成可 JSON 序列化的值。"""

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _atomic_write_text(path: str, text: str) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _atomic_write_csv(
    path: str,
    header: Sequence[str],
    rows: Iterable[Sequence[Any]],
) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(list(header))
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _occupancy_data(grid: Any) -> list[int]:
    cost = np.asarray(getattr(grid, "cost"))
    if cost.ndim != 2:
        raise ValueError(f"代价图需要二维数组，得到 {cost.shape}")
    flat = cost.reshape(-1)
    values = np.clip(flat, -1, 100).astype(np.int8, copy=True)
    values[flat < 0] = -1
    return values.tolist()


def _export_outputs(
    output_dir: str,
    coordinator: Any,
    trajectory_rows: Sequence[Sequence[Any]],
    planned_path_rows: Sequence[Sequence[Any]],
    *,
    config_path: str,
    static_map_path: str | None,
    started_wall: float,
    elapsed_s: float,
    pose_source: str,
    rate_hz: float,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """原子写出摘要/轨迹/规划路径，返回文件路径。"""

    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "ugv_nav_summary.json")
    trajectory_path = os.path.join(output_dir, "ugv_trajectory.csv")
    planned_path_path = os.path.join(output_dir, "ugv_planned_path.csv")
    costmap_png_path = os.path.join(output_dir, "ugv_costmap.png")

    trajectory_length = 0.0
    previous: tuple[float, float] | None = None
    for row in trajectory_rows:
        try:
            x = float(row[2])
            y = float(row[3])
        except (IndexError, TypeError, ValueError):
            continue
        if previous is not None:
            trajectory_length += math.hypot(x - previous[0], y - previous[1])
        previous = (x, y)

    files: dict[str, str] = {
        "summary": summary_path,
        "trajectory": trajectory_path,
        "planned_path": planned_path_path,
    }
    if os.path.exists(costmap_png_path):
        files["costmap_png"] = costmap_png_path

    summary: dict[str, Any] = {
        "generated_at": _iso_now(),
        "node": "callis_ugv_nav",
        "config_path": config_path,
        "static_map_npz": static_map_path,
        "rate_hz": float(rate_hz),
        "started_unix": float(started_wall),
        "duration_s": float(elapsed_s),
        "pose_source": pose_source,
        "trajectory_points": int(len(trajectory_rows)),
        "trajectory_length_m": float(trajectory_length),
        "planned_path_snapshots": int(
            max(
                (
                    int(row[1])
                    for row in planned_path_rows
                    if len(row) > 1
                ),
                default=0,
            )
        ),
        "files": files,
    }
    try:
        summary["status"] = coordinator.get_status()
    except Exception as exc:  # noqa: BLE001 - 退出阶段不能因状态查询失败丢文件
        summary["status_error"] = str(exc)
    if extra:
        summary.update(dict(extra))

    _atomic_write_text(
        summary_path,
        json.dumps(_json_safe(summary), ensure_ascii=False, indent=2),
    )
    _atomic_write_csv(
        trajectory_path,
        (
            "stamp_iso",
            "elapsed_s",
            "x",
            "y",
            "z",
            "yaw",
            "linear_mps",
            "angular_radps",
            "state",
            "mode",
        ),
        trajectory_rows,
    )
    _atomic_write_csv(
        planned_path_path,
        ("stamp_iso", "snapshot", "index", "x", "y", "z"),
        planned_path_rows,
    )
    return files


# ---------------------------------------------------------------------------
# ROS 1 节点
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """ROS 1 节点入口；``rospy`` 只在这里延迟导入。"""

    parser = build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(float(args.rate_hz)) or float(args.rate_hz) <= 0.0:
        parser.error("--rate-hz 必须是正数")

    # 顶层不导入 rospy；所有 ROS 消息类型也只在节点入口内导入。
    import rospy
    from actionlib_msgs.msg import GoalID, GoalStatusArray
    from geometry_msgs.msg import (
        PoseStamped,
        PoseWithCovarianceStamped,
        Twist,
    )
    from nav_msgs.msg import OccupancyGrid, Odometry, Path
    from sensor_msgs.msg import LaserScan, PointCloud2
    from std_msgs.msg import String

    rospy.init_node("callis_ugv_nav", anonymous=False, disable_signals=True)

    stop_event = threading.Event()

    def _handle_signal(signum: int, frame: Any) -> None:
        del signum, frame
        stop_event.set()

    for signal_number in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(signal_number, _handle_signal)
        except (ValueError, OSError):  # pragma: no cover - 非主线程嵌入场景
            pass

    # 加载算法模块与配置。
    try:
        modules = _load_algorithm_modules()
        trav_module = modules["traversability"]
        coordinator_module = modules["coordinator"]
    except Exception as exc:  # noqa: BLE001 - 启动阶段统一报错
        rospy.logfatal("无法导入 UGV 导航算法模块: %s", exc)
        return 2

    try:
        raw_config = load_yaml_config(args.config)
    except Exception as exc:  # noqa: BLE001
        rospy.logfatal("读取配置 %s 失败: %s", args.config, exc)
        return 2

    traversability_cfg = dict(raw_config.get("traversability") or {})
    planner_cfg = raw_config.get("planner") or {}
    controller_cfg = raw_config.get("controller") or {}
    coordinator_cfg = dict(raw_config.get("coordinator") or {})
    coordinator_cfg["enable_uav_scout"] = bool(
        args.enable_uav_scout
        or _as_bool(coordinator_cfg.get("enable_uav_scout", False))
    )
    use_move_base = str(args.backend) == "move_base"

    # Under move_base, costmap_2d's InflationLayer performs exact polygon
    # inflation. Keep raw semantic obstacle thickness minimal here to avoid
    # double-inflating narrow roads/curbs, and require >= 0.18 m 3D relief
    # above local ground so flat z=0 pole/tree shadows on asphalt never seal
    # off paved roads (while real cars/walls/trunks + Husky VLP-16 still trigger).
    mb_trav_cfg_dict = dict(traversability_cfg)
    if use_move_base:
        mb_trav_cfg_dict["robot_radius_m"] = 0.10
        mb_trav_cfg_dict["inflation_radius_m"] = 0.20
        mb_trav_cfg_dict["hard_class_min_rel_z_m"] = 0.18
        mb_trav_cfg_dict["clearance_include_unknown"] = False

    try:
        coordinator = coordinator_module.AirGroundCoordinator(
            mb_trav_cfg_dict if use_move_base else traversability_cfg,
            planner_cfg,
            controller_cfg,
            coordinator_cfg,
        )
    except Exception as exc:  # noqa: BLE001
        rospy.logfatal("初始化 AirGroundCoordinator 失败: %s", exc)
        return 2

    mb_bridge_mod = modules["move_base_bridge"]
    mb_trav_cfg = trav_module.TraversabilityConfig.from_dict(mb_trav_cfg_dict)
    mb_bridge = None
    mb_grid = None
    mb_map_revision = 0

    # 静态地图在启动时注入；在线地图仍会持续覆盖/更新它。
    static_map_xyz: np.ndarray | None = None
    static_map_labels: np.ndarray | None = None
    if args.static_map_npz:
        try:
            static_map_xyz, static_map_labels = load_static_map_npz(
                args.static_map_npz
            )
            if use_move_base:
                mb_grid = trav_module.build_traversability_grid(
                    static_map_xyz, static_map_labels, mb_trav_cfg
                )
                mb_map_revision = 1
            else:
                coordinator.update_map(
                    static_map_xyz, static_map_labels, time.monotonic()
                )
            rospy.loginfo(
                "已加载静态语义地图 %s：%d 个点 (backend=%s)",
                args.static_map_npz,
                static_map_xyz.shape[0],
                args.backend,
            )
        except Exception as exc:  # noqa: BLE001
            rospy.logfatal("加载静态语义地图失败: %s", exc)
            return 2

    if use_move_base:
        goal_tol = float(controller_cfg.get("goal_tolerance_m", 0.65))
        wait_to = float(coordinator_cfg.get("scout_wait_timeout_s", 35.0))
        mb_bridge = mb_bridge_mod.MoveBaseMissionBridge(
            config=mb_bridge_mod.MoveBaseBridgeConfig(
                goal_tolerance_m=goal_tol,
                live_road_wait_timeout_s=min(wait_to, 35.0),
                min_initial_road_cells=80,
                max_goal_retries=5,
                retry_backoff_s=2.5,
                enable_uav_scout=bool(coordinator_cfg["enable_uav_scout"]),
                scout_policy=str(args.scout_policy),
                verified_confirm_count=2,
                sequential_scout_timeout_s=120.0,
                stagnation_timeout_s=28.0,
                scout_wait_timeout_s=18.0,
                hold_resume_cooldown_s=10.0,
            ),
            static_map_loaded=(static_map_xyz is not None),
        )
        if mb_grid is not None:
            road_cells = int(np.count_nonzero(mb_grid.semantic_id == 1))
            known_cells = int(np.count_nonzero(~mb_grid.unknown_mask))
            mb_bridge.update_map_summary(road_cells, known_cells, mb_map_revision)

    scout_planner_mod = modules["scout_planner"]
    planner_mod = modules["planner"]
    scout_cfg = scout_planner_mod.CorridorScoutConfig(
        lookahead_m=28.0,
        overflight_past_m=12.0,
        flank_sweep_offset_m=14.0,
    )
    scout_astar_cfg = planner_mod.PlannerConfig.from_dict(
        {
            **dict(planner_cfg),
            "allow_unknown": True,
            "snap_radius_m": 3.0,
            "smooth_iterations": 1,
            "line_of_sight_prune": True,
            "max_expansions": 180000,
        }
    )

    output_dir = ""
    if args.output_dir:
        try:
            output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
            os.makedirs(output_dir, exist_ok=True)
        except OSError as exc:
            rospy.logfatal("创建输出目录 %s 失败: %s", args.output_dir, exc)
            return 2

    initial_goal = parse_goal_arg(args.goal) if args.goal else None
    if args.goal and initial_goal is None:
        rospy.logfatal("无法解析 --goal=%r，期望 'x,y'", args.goal)
        return 2
    def _bridge_now_s() -> float:
        try:
            ros_t = float(rospy.get_time())
            if math.isfinite(ros_t) and ros_t > 0.0:
                return ros_t
        except Exception:  # noqa: BLE001
            pass
        return 0.0

    if initial_goal is not None:
        if use_move_base and mb_bridge is not None:
            mb_bridge.set_goal(initial_goal, "启动参数 --goal", _bridge_now_s())
        else:
            coordinator.set_goal(initial_goal, "启动参数 --goal", time.monotonic())

    # ROS 发布器。move_base 模式下严禁向 /cmd_vel 发布，由 TEB 全权控制底盘。
    cmd_vel_pub = (
        None
        if use_move_base
        else rospy.Publisher(args.cmd_vel_topic, Twist, queue_size=1)
    )
    mb_goal_pub = (
        rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=1)
        if use_move_base
        else None
    )
    mb_cancel_pub = (
        rospy.Publisher("/move_base/cancel", GoalID, queue_size=1)
        if use_move_base
        else None
    )
    costmap_pub = rospy.Publisher(
        args.costmap_topic, OccupancyGrid, queue_size=1, latch=True
    )
    path_pub = rospy.Publisher(
        args.path_topic, Path, queue_size=1, latch=True
    )
    status_pub = rospy.Publisher(
        args.status_topic, String, queue_size=1, latch=True
    )
    uav_mission_pub = rospy.Publisher(
        args.uav_mission_topic, String, queue_size=1, latch=True
    )
    sam_road_route_pub = rospy.Publisher(
        "/callis/sam_road/uav_global_route", Path, queue_size=1, latch=True
    )
    sam_road_planner = None
    sam_road_graph_arg = str(getattr(args, "sam_road_graph", "") or "").strip()
    if sam_road_graph_arg and os.path.isfile(sam_road_graph_arg):
        try:
            _sat_src = os.path.join(
                os.path.dirname(_PACKAGE_DIR), "callis_satellite_roads", "src"
            )
            if os.path.isdir(_sat_src) and _sat_src not in sys.path:
                sys.path.insert(0, _sat_src)
            from callis_satellite_roads.route_planner import SamRoadRoutePlanner

            sam_road_planner = SamRoadRoutePlanner.from_json(
                sam_road_graph_arg,
                map_origin_xy=(
                    float(getattr(args, "map_origin_x", 3.0)),
                    float(getattr(args, "map_origin_y", 0.0)),
                ),
            )
            rospy.loginfo(
                "已加载 SAM-Road 卫星路网全局规划器: %s (origin=(%.2f, %.2f))",
                sam_road_graph_arg,
                float(getattr(args, "map_origin_x", 3.0)),
                float(getattr(args, "map_origin_y", 0.0)),
            )
        except Exception as exc:  # noqa: BLE001
            rospy.logwarn("加载 SAM-Road 路网失败（将退回无先验走廊探路）: %s", exc)
    # Scene A (static NPZ map): also publish a latched colored 3D semantic map
    # on /callis/live/semantic_map (and /callis/live/semantic_map_viz) so RViz
    # renders the full 3D colored city even without live_semantic_fusion.py.
    static_map_pub = None
    static_map_viz_pub = None
    if static_map_xyz is not None and static_map_labels is not None and static_map_xyz.shape[0] > 0:
        from sensor_msgs.msg import PointField  # type: ignore[import-not-found]
        static_map_pub = rospy.Publisher(
            args.map_topic, PointCloud2, queue_size=1, latch=True
        )
        static_map_viz_pub = rospy.Publisher(
            "/callis/live/semantic_map_viz", PointCloud2, queue_size=1, latch=True
        )
        try:
            pts = np.asarray(static_map_xyz, dtype=np.float32)
            labs = np.asarray(static_map_labels, dtype=np.uint8).ravel()
            max_vis = int(args.static_map_max_vis_points)
            if max_vis > 0 and pts.shape[0] > max_vis:
                step = max(1, pts.shape[0] // max_vis)
                pts = pts[::step]
                labs = labs[::step]
            colors = _DEFAULT_CLASS_COLORS[np.clip(labs, 0, len(_DEFAULT_CLASS_COLORS) - 1)]
            rgb_u32 = (
                (colors[:, 0].astype(np.uint32) << 16)
                | (colors[:, 1].astype(np.uint32) << 8)
                | colors[:, 2].astype(np.uint32)
            )
            rgb_f32 = rgb_u32.view(np.float32)
            buf = np.empty((pts.shape[0], 4), dtype=np.float32)
            buf[:, :3] = pts
            buf[:, 3] = rgb_f32
            cloud = PointCloud2()
            cloud.header.stamp = rospy.Time.now()
            cloud.header.frame_id = "callis_map"
            cloud.height = 1
            cloud.width = int(pts.shape[0])
            cloud.fields = [
                PointField("x", 0, PointField.FLOAT32, 1),
                PointField("y", 4, PointField.FLOAT32, 1),
                PointField("z", 8, PointField.FLOAT32, 1),
                PointField("rgb", 12, PointField.FLOAT32, 1),
            ]
            cloud.is_bigendian = False
            cloud.point_step = 16
            cloud.row_step = 16 * int(pts.shape[0])
            cloud.is_dense = True
            cloud.data = buf.tobytes()
            static_map_pub.publish(cloud)
            if static_map_viz_pub is not None:
                static_map_viz_pub.publish(cloud)
        except Exception as exc:  # noqa: BLE001
            rospy.logwarn("发布静态语义点云至 RViz 失败: %s", exc)

    # 回调只更新共享缓存，重量级解码/规划全部留在主循环，避免 rospy 回调
    # 线程与协同状态机并发访问。
    lock = threading.Lock()
    latest: dict[str, Any] = {
        "primary_pose": None,
        "primary_pose_wall": 0.0,
        "fallback_pose": None,
        "fallback_pose_wall": 0.0,
        "pose_source": "none",
        "scan": None,
        "map_msg": None,
        "map_seq": 0,
        "goal": None,
        "missions": [],
        "commands": [],
        "uav_status": None,
        "uav_status_wall": 0.0,
        "uav_pose_xy": None,
        "mb_status_code": None,
        "mb_status_goal_id": "",
        "mb_plan_xy": np.zeros((0, 2), dtype=np.float64),
        "mb_cmd_vel": (0.0, 0.0),
        "loc_stats": None,
    }

    def _on_pose(message: Any, source: str) -> None:
        parsed = _pose_xyyaw_from_msg(message)
        if parsed is None:
            return
        now_wall = time.monotonic()
        with lock:
            if source == "primary":
                latest["primary_pose"] = parsed
                latest["primary_pose_wall"] = now_wall
            else:
                latest["fallback_pose"] = parsed
                latest["fallback_pose_wall"] = now_wall

    def _on_primary_pose(message: Any) -> None:
        _on_pose(message, "primary")

    def _on_fallback_pose(message: Any) -> None:
        _on_pose(message, "fallback")

    def _on_scan(message: Any) -> None:
        with lock:
            latest["scan"] = message

    def _on_map(message: Any) -> None:
        with lock:
            latest["map_msg"] = message
            latest["map_seq"] = int(latest["map_seq"]) + 1

    def _on_goal(message: Any) -> None:
        parsed = _pose_xyyaw_from_msg(message)
        if parsed is None:
            return
        with lock:
            latest["goal"] = (float(parsed[0]), float(parsed[1]))

    def _on_mission(message: Any) -> None:
        text = _parse_mission_text(_msg_attr(message, "data", ""))
        if text is None:
            return
        with lock:
            latest["missions"].append(text)
            if len(latest["missions"]) > 16:
                del latest["missions"][:-16]

    def _on_command(message: Any) -> None:
        text = _parse_command_text(_msg_attr(message, "data", ""))
        if text is None:
            return
        with lock:
            latest["commands"].append(text)
            if len(latest["commands"]) > 16:
                del latest["commands"][:-16]

    def _on_uav_status(message: Any) -> None:
        status = _parse_uav_status(_msg_attr(message, "data", ""))
        with lock:
            latest["uav_status"] = status
            latest["uav_status_wall"] = time.monotonic()

    def _on_uav_pose(message: Any) -> None:
        parsed = _pose_xyyaw_from_msg(message)
        if parsed is None:
            return
        with lock:
            latest["uav_pose_xy"] = (float(parsed[0]), float(parsed[1]))

    def _on_mb_status(message: Any) -> None:
        status_list = list(_msg_attr(message, "status_list", ()) or ())
        if not status_list:
            return
        last = status_list[-1]
        code = int(_msg_attr(last, "status", 0))
        gid = str(_msg_attr(_msg_attr(last, "goal_id", None), "id", ""))
        with lock:
            latest["mb_status_code"] = code
            latest["mb_status_goal_id"] = gid

    def _on_mb_plan(message: Any) -> None:
        poses = list(_msg_attr(message, "poses", ()) or ())
        if not poses:
            return
        pts = []
        for ps in poses:
            pos = _msg_attr(_msg_attr(ps, "pose", None), "position", None)
            if pos is not None:
                pts.append((float(pos.x), float(pos.y)))
        if pts:
            with lock:
                latest["mb_plan_xy"] = np.asarray(pts, dtype=np.float64)

    def _on_observed_cmd_vel(message: Any) -> None:
        lin = _msg_attr(message, "linear", None)
        ang = _msg_attr(message, "angular", None)
        v = float(_msg_attr(lin, "x", 0.0)) if lin is not None else 0.0
        w = float(_msg_attr(ang, "z", 0.0)) if ang is not None else 0.0
        with lock:
            latest["mb_cmd_vel"] = (v, w)

    def _on_loc_stats(message: Any) -> None:
        parsed = _parse_uav_status(_msg_attr(message, "data", ""))
        if parsed:
            with lock:
                latest["loc_stats"] = parsed

    rospy.Subscriber(
        args.pose_topic,
        PoseStamped,
        _on_primary_pose,
        queue_size=1,
    )
    rospy.Subscriber(
        args.scan_topic,
        LaserScan,
        _on_scan,
        queue_size=1,
    )
    rospy.Subscriber(
        args.map_topic,
        PointCloud2,
        _on_map,
        queue_size=1,
        buff_size=2 ** 27,
    )
    rospy.Subscriber(
        args.goal_topic,
        PoseStamped,
        _on_goal,
        queue_size=1,
    )
    rospy.Subscriber(
        args.mission_topic,
        String,
        _on_mission,
        queue_size=10,
    )
    rospy.Subscriber(
        args.command_topic,
        String,
        _on_command,
        queue_size=10,
    )
    rospy.Subscriber(
        args.uav_status_topic,
        String,
        _on_uav_status,
        queue_size=10,
    )
    if getattr(args, "localization_stats_topic", ""):
        rospy.Subscriber(
            args.localization_stats_topic,
            String,
            _on_loc_stats,
            queue_size=5,
        )
    if use_move_base:
        rospy.Subscriber(
            "/callis/live/uav_pose",
            PoseStamped,
            _on_uav_pose,
            queue_size=2,
        )
        rospy.Subscriber(
            "/move_base/status",
            GoalStatusArray,
            _on_mb_status,
            queue_size=5,
        )
        rospy.Subscriber(
            "/move_base/GlobalPlanner/plan",
            Path,
            _on_mb_plan,
            queue_size=2,
        )
        rospy.Subscriber(
            args.cmd_vel_topic,
            Twist,
            _on_observed_cmd_vel,
            queue_size=5,
        )

    # `/callis/ugv/pose` 没有数据时回退订阅 `/odometry/filtered`。先查询话题
    # 类型，避免用错误的消息类订阅导致 rospy 反序列化告警。
    fallback_state: dict[str, Any] = {"subscriber": None, "attempts": 0}

    def _ensure_pose_fallback(event: Any) -> None:
        del event
        if fallback_state["subscriber"] is not None:
            return
        with lock:
            if latest["primary_pose"] is not None:
                return
        fallback_state["attempts"] = int(fallback_state["attempts"]) + 1
        topic_type = ""
        try:
            for topic, type_name in rospy.get_published_topics():
                if topic == "/odometry/filtered":
                    topic_type = str(type_name)
                    break
        except Exception:  # noqa: BLE001 - master 短暂不可用不应终止节点
            topic_type = ""
        message_class = Odometry
        if "PoseWithCovarianceStamped" in topic_type:
            message_class = PoseWithCovarianceStamped
        elif "PoseStamped" in topic_type:
            message_class = PoseStamped
        try:
            fallback_state["subscriber"] = rospy.Subscriber(
                "/odometry/filtered",
                message_class,
                _on_fallback_pose,
                queue_size=1,
            )
            rospy.loginfo(
                "主位姿话题 %s 暂无数据，已回退订阅 /odometry/filtered (%s)",
                args.pose_topic,
                getattr(message_class, "__name__", "Odometry"),
            )
        except Exception as exc:  # noqa: BLE001
            rospy.logwarn_throttle(10.0, "回退位姿订阅失败: %s", exc)

    fallback_timer = rospy.Timer(
        rospy.Duration(2.0), _ensure_pose_fallback, oneshot=False
    )

    def _publish_zero() -> None:
        try:
            if use_move_base and mb_cancel_pub is not None:
                mb_cancel_pub.publish(GoalID())
            elif cmd_vel_pub is not None:
                cmd_vel_pub.publish(Twist())
        except Exception:  # noqa: BLE001 - 退出阶段 publisher 可能已失效
            pass

    def _dispatch_move_base_goal(xyyaw: tuple[float, float, float]) -> None:
        if mb_goal_pub is None:
            return
        gx, gy, gyaw = float(xyyaw[0]), float(xyyaw[1]), float(xyyaw[2])
        msg = PoseStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "callis_map"
        msg.pose.position.x = gx
        msg.pose.position.y = gy
        msg.pose.position.z = 0.0
        half = 0.5 * gyaw
        msg.pose.orientation.z = math.sin(half)
        msg.pose.orientation.w = math.cos(half)
        mb_goal_pub.publish(msg)
        rospy.loginfo(
            "已向 /move_base_simple/goal 下发目标 (%.2f, %.2f, yaw=%.1f deg)",
            gx,
            gy,
            math.degrees(gyaw),
        )

    def _active_status_source() -> Any:
        if use_move_base and mb_bridge is not None:
            return mb_bridge
        return coordinator

    def _shutdown_hook() -> None:
        stop_event.set()
        _publish_zero()

    rospy.on_shutdown(_shutdown_hook)

    loop_period_s = 1.0 / max(1.0, float(args.rate_hz))
    started_wall = time.time()
    started_mono = time.monotonic()
    last_status_s = -math.inf
    last_map_publish_s = -math.inf
    last_png_s = -math.inf
    last_trajectory_s = -math.inf
    last_map_seq = 0
    last_path_key: tuple[Any, ...] | None = None
    planned_snapshot = 0
    trajectory_rows: list[tuple[Any, ...]] = []
    planned_path_rows: list[tuple[Any, ...]] = []
    pose_source = "none"
    last_state = "IDLE"
    last_mode = "IDLE"

    def _publish_costmap_and_path(
        grid: Any,
        path_xy: np.ndarray,
        goal_xy: tuple[float, float] | None,
    ) -> None:
        stamp = rospy.Time.now()
        if grid is not None:
            costmap = OccupancyGrid()
            costmap.header.stamp = stamp
            costmap.header.frame_id = "callis_map"
            costmap.info.resolution = float(grid.resolution_m)
            costmap.info.width = int(grid.width)
            costmap.info.height = int(grid.height)
            costmap.info.origin.position.x = float(grid.origin_x)
            costmap.info.origin.position.y = float(grid.origin_y)
            costmap.info.origin.position.z = 0.0
            costmap.info.origin.orientation.w = 1.0
            costmap.data = _occupancy_data(grid)
            costmap_pub.publish(costmap)

        path_message = Path()
        path_message.header.stamp = stamp
        path_message.header.frame_id = "callis_map"
        poses = []
        if path_xy is not None and path_xy.size:
            for point in np.asarray(path_xy, dtype=np.float64):
                if point.shape[0] < 2 or not np.isfinite(point[:2]).all():
                    continue
                pose_stamped = PoseStamped()
                pose_stamped.header.stamp = stamp
                pose_stamped.header.frame_id = "callis_map"
                pose_stamped.pose.position.x = float(point[0])
                pose_stamped.pose.position.y = float(point[1])
                pose_stamped.pose.position.z = 0.26
                pose_stamped.pose.orientation.w = 1.0
                poses.append(pose_stamped)
        path_message.poses = poses
        path_pub.publish(path_message)

        del goal_xy  # 目标由 coordinator 状态携带，路径消息本身不需要重复写入

    def _write_costmap_png(
        grid: Any,
        path_xy: np.ndarray,
        pose: tuple[float, float, float] | None,
        goal_xy: tuple[float, float] | None,
        uav_xy: tuple[float, float] | None,
    ) -> None:
        if not output_dir:
            return
        from PIL import Image

        render = getattr(trav_module, "render_costmap_rgb")
        image_array = render(
            grid,
            path_xy=path_xy if path_xy is not None and path_xy.size else None,
            ugv_pose=pose,
            goal_xy=goal_xy,
            uav_pose=uav_xy,
            scale=2,
        )
        image_array = np.asarray(image_array, dtype=np.uint8)
        target = os.path.join(output_dir, "ugv_costmap.png")
        fd, tmp_path = tempfile.mkstemp(
            prefix=".tmp_costmap_", suffix=".png", dir=output_dir
        )
        try:
            with os.fdopen(fd, "wb") as stream:
                Image.fromarray(image_array, mode="RGB").save(stream, format="PNG")
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(tmp_path, 0o644)
            os.replace(tmp_path, target)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _current_pose() -> tuple[tuple[float, float, float] | None, str]:
        with lock:
            primary = latest["primary_pose"]
            primary_wall = float(latest["primary_pose_wall"])
            fallback = latest["fallback_pose"]
            fallback_wall = float(latest["fallback_pose_wall"])
        now_wall = time.monotonic()
        # 主话题最近 2 s 内有数据就优先使用；否则退回 /odometry/filtered。
        # 两者都过期时返回 None，绝不用陈旧位姿驱动底盘。
        if primary is not None and now_wall - primary_wall <= 2.0:
            return primary, "primary"
        if fallback is not None and now_wall - fallback_wall <= 2.0:
            return fallback, "fallback"
        return None, "none"

    # Publish initial static semantic costmap immediately so SemanticCostmapLayer receives it on boot.
    if use_move_base and mb_grid is not None:
        try:
            _publish_costmap_and_path(mb_grid, np.zeros((0, 2), dtype=np.float64), initial_goal)
            last_map_publish_s = time.monotonic()
        except Exception as exc:  # noqa: BLE001
            rospy.logwarn("初始静态语义代价图发布失败: %s", exc)

    last_mb_status_pair: tuple[str, int] | None = None
    mb_goal_wait_ready_s = time.monotonic() + 2.5  # allow move_base costmaps to subscribe
    last_corridor_eval_s = -math.inf
    last_map_unpack_s = -math.inf
    astar_guide_xy = np.zeros((0, 2), dtype=np.float64)
    astar_guide_goal: tuple[float, float] | None = None
    sam_road_guide_xy = np.zeros((0, 2), dtype=np.float64)
    sam_road_guide_goal: tuple[float, float] | None = None
    sam_road_dispatched_goal: tuple[float, float] | None = None
    sam_road_dispatched_at_s: float = -math.inf
    uav_cruise_alt = float(getattr(args, "uav_cruise_altitude", 7.0))

    def _publish_sam_road_path(waypoints_xyzyaw: Sequence[Sequence[float]]) -> None:
        if not waypoints_xyzyaw:
            return
        stamp = rospy.Time.now()
        pmsg = Path()
        pmsg.header.stamp = stamp
        pmsg.header.frame_id = "callis_map"
        for wp in waypoints_xyzyaw:
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = "callis_map"
            ps.pose.position.x = float(wp[0])
            ps.pose.position.y = float(wp[1])
            ps.pose.position.z = float(wp[2]) if len(wp) >= 3 else uav_cruise_alt
            yaw = float(wp[3]) if len(wp) >= 4 else 0.0
            ps.pose.orientation.z = math.sin(0.5 * yaw)
            ps.pose.orientation.w = math.cos(0.5 * yaw)
            pmsg.poses.append(ps)
        sam_road_route_pub.publish(pmsg)

    def _publish_scout_request(
        request: dict[str, Any],
        uav_xy_opt: tuple[float, float] | None,
        ugv_pose_opt: tuple[float, float, float] | None,
        now_val: float,
        uav_status_opt: dict[str, Any] | None = None,
    ) -> None:
        nonlocal sam_road_guide_xy, sam_road_guide_goal, sam_road_dispatched_goal, sam_road_dispatched_at_s
        payload = dict(request)
        payload.setdefault("stamp", now_val)
        payload.setdefault("source", "callis_ugv_nav")
        target = payload.get("target_xy")
        req_mode = str(payload.get("mode", "corridor"))
        # Never preempt an in-flight SAM-Road global flight with a backward
        # corridor/flank_sweep reissue while the UAV is actively progressing
        # along the satellite road centerline (prevents violent mid-air 180-deg
        # reversals in narrow streets).
        if (
            req_mode in ("corridor", "flank_sweep")
            and sam_road_dispatched_goal is not None
            and isinstance(uav_status_opt, dict)
            and str(uav_status_opt.get("mode", "")) == "sam_road_global"
            and str(uav_status_opt.get("state", "")) in ("SCOUTING", "WAIT_BRIDGE", "RECOVERING")
            and (now_val - sam_road_dispatched_at_s) < 45.0
        ):
            rospy.loginfo_throttle(
                4.0,
                "UAV 正在沿 SAM-Road 全局航线前出 (%s)，暂不以 %s 抢占",
                uav_status_opt.get("state"),
                req_mode,
            )
            return
        if target is not None and "waypoints" not in payload:
            ugv_xy = (
                (float(ugv_pose_opt[0]), float(ugv_pose_opt[1]))
                if ugv_pose_opt is not None
                else tuple(float(v) for v in payload.get("ugv_xy", (0.0, 0.0))[:2])
            )
            uav_xy = uav_xy_opt if uav_xy_opt is not None else ugv_xy
            goal_raw = payload.get("goal_xy")
            goal_xy_t = (
                (float(goal_raw[0]), float(goal_raw[1]))
                if isinstance(goal_raw, (list, tuple)) and len(goal_raw) >= 2
                else None
            )
            used_sam_road = False
            if (
                req_mode == "corridor"
                and sam_road_planner is not None
                and goal_xy_t is not None
                and sam_road_dispatched_goal != goal_xy_t
            ):
                sr_res = sam_road_planner.plan_map(
                    uav_xy, goal_xy_t, altitude_m=uav_cruise_alt
                )
                if sr_res.ok and sr_res.used_graph and sr_res.waypoints_map:
                    payload["mode"] = "sam_road_global"
                    payload["target_xy"] = [float(goal_xy_t[0]), float(goal_xy_t[1])]
                    payload["waypoints"] = [
                        [
                            round(float(w[0]), 3),
                            round(float(w[1]), 3),
                            round(float(w[2]), 3),
                            round(float(w[3]), 4),
                        ]
                        for w in sr_res.waypoints_map
                    ]
                    payload["reason"] = (
                        f"sam_road_global_route ({sr_res.total_length_m:.1f}m, "
                        f"{len(sr_res.waypoints_map)} wps)"
                    )
                    sam_road_dispatched_goal = goal_xy_t
                    sam_road_dispatched_at_s = float(now_val)
                    if len(sr_res.polyline_map) >= 2:
                        sam_road_guide_xy = np.asarray(sr_res.polyline_map, dtype=np.float64)
                        sam_road_guide_goal = goal_xy_t
                    _publish_sam_road_path(sr_res.waypoints_map)
                    used_sam_road = True
            if not used_sam_road:
                wps = scout_planner_mod.plan_uav_scout_waypoints(
                    uav_xy=uav_xy,
                    ugv_xy=ugv_xy,
                    target_xy=(float(target[0]), float(target[1])),
                    goal_xy=goal_xy_t,
                    mode=req_mode,
                    cfg=scout_cfg,
                )
                payload["waypoints"] = [
                    [round(float(w[0]), 3), round(float(w[1]), 3), round(float(w[2]), 3), round(float(w[3]), 4)]
                    for w in wps
                ]
        uav_mission_pub.publish(
            String(data=json.dumps(_json_safe(payload), ensure_ascii=False))
        )
        rospy.loginfo(
            "已派发 UAV 前出探路任务 #%s (%s): target=%s wps=%d reason=%s",
            payload.get("mission_id"),
            payload.get("mode"),
            payload.get("target_xy"),
            len(payload.get("waypoints") or ()),
            payload.get("reason"),
        )

    rospy.loginfo(
        "callis_ugv_nav 已启动：backend=%s, rate=%.1f Hz, map=%s, pose=%s, cmd=%s",
        args.backend,
        float(args.rate_hz),
        args.map_topic,
        args.pose_topic,
        args.cmd_vel_topic,
    )

    try:
        while not stop_event.is_set() and not rospy.is_shutdown():
            now_s = time.monotonic()
            now_bridge_s = _bridge_now_s()
            elapsed_s = float(now_s - started_mono)
            pose, source = _current_pose()
            pose_source = source

            with lock:
                scan_message = latest["scan"]
                map_message = latest["map_msg"]
                map_seq = int(latest["map_seq"])
                goal = latest["goal"]
                latest["goal"] = None
                missions = list(latest["missions"])
                latest["missions"].clear()
                commands = list(latest["commands"])
                latest["commands"].clear()
                uav_status = latest["uav_status"]
                uav_pose_xy = latest["uav_pose_xy"]
                mb_status_code = latest["mb_status_code"]
                mb_status_gid = str(latest["mb_status_goal_id"])
                mb_plan_xy = latest["mb_plan_xy"]
                mb_obs_vw = latest["mb_cmd_vel"]

            # 1) 目标 / 任务 / 高层命令 / UAV 状态。
            if goal is not None:
                try:
                    if use_move_base and mb_bridge is not None:
                        mb_bridge.set_goal(goal, "ROS 目标话题", now_bridge_s)
                        with lock:
                            latest["mb_plan_xy"] = np.zeros((0, 2), dtype=np.float64)
                        mb_plan_xy = np.zeros((0, 2), dtype=np.float64)
                        last_corridor_eval_s = -math.inf
                        sam_road_dispatched_goal = None
                        sam_road_dispatched_at_s = -math.inf
                        sam_road_guide_goal = None
                        sam_road_guide_xy = np.zeros((0, 2), dtype=np.float64)
                    else:
                        coordinator.set_goal(goal, "ROS 目标话题", now_s)
                    rospy.loginfo("收到 UGV 目标 (%.2f, %.2f)", goal[0], goal[1])
                except Exception as exc:  # noqa: BLE001
                    rospy.logerr_throttle(2.0, "设置目标失败: %s", exc)

            for mission in missions:
                try:
                    if use_move_base and mb_bridge is not None:
                        parsed_xy = parse_goal_arg(mission)
                        if parsed_xy is not None:
                            mb_bridge.set_goal(parsed_xy, mission, now_bridge_s)
                            with lock:
                                latest["mb_plan_xy"] = np.zeros((0, 2), dtype=np.float64)
                            mb_plan_xy = np.zeros((0, 2), dtype=np.float64)
                            last_corridor_eval_s = -math.inf
                            rospy.loginfo("任务解析(move_base): goal=%s", parsed_xy)
                        elif mb_grid is not None:
                            resolved = coordinator_module.resolve_ugv_mission_goal(
                                mission, mb_grid, pose
                            )
                            if resolved.get("ok") and resolved.get("goal_xy"):
                                mb_bridge.set_goal(tuple(resolved["goal_xy"]), mission, now_bridge_s)
                                with lock:
                                    latest["mb_plan_xy"] = np.zeros((0, 2), dtype=np.float64)
                                mb_plan_xy = np.zeros((0, 2), dtype=np.float64)
                                last_corridor_eval_s = -math.inf
                            rospy.loginfo("任务解析(move_base): %s", resolved)
                    else:
                        response = coordinator.submit_mission(mission, now_s)
                        rospy.loginfo(
                            "任务解析: ok=%s goal=%s reason=%s",
                            response.get("ok"),
                            response.get("goal_xy"),
                            response.get("reason"),
                        )
                except Exception as exc:  # noqa: BLE001
                    rospy.logerr_throttle(2.0, "解析任务失败: %s", exc)

            for command in commands:
                try:
                    if use_move_base and mb_bridge is not None:
                        act = mb_bridge.handle_command(command, pose, now_bridge_s)
                        if act.cancel_goal and mb_cancel_pub is not None:
                            mb_cancel_pub.publish(GoalID())
                        if act.send_goal_xyyaw is not None:
                            _dispatch_move_base_goal(act.send_goal_xyyaw)
                        rospy.loginfo(
                            "命令(move_base) %r -> state=%s reason=%s",
                            command,
                            act.state,
                            act.reason,
                        )
                    else:
                        response = coordinator.handle_command(command, now_s)
                        rospy.loginfo(
                            "命令 %r -> state=%s reason=%s",
                            command,
                            response.get("state"),
                            response.get("reason"),
                        )
                except Exception as exc:  # noqa: BLE001
                    rospy.logerr_throttle(2.0, "处理命令失败: %s", exc)

            if uav_status is not None and not use_move_base:
                try:
                    coordinator.update_uav_status(uav_status, now_s)
                except Exception as exc:  # noqa: BLE001
                    rospy.logerr_throttle(5.0, "更新 UAV 状态失败: %s", exc)

            # 2) 在线语义地图：2 s 节流解码最新一帧，避免 20-40 MB 稠密点云阻塞主循环。
            map_updated_now = False
            if (
                map_message is not None
                and map_seq != last_map_seq
                and (now_s - last_map_unpack_s >= 2.0 or last_map_seq == 0)
            ):
                last_map_seq = map_seq
                last_map_unpack_s = now_s
                try:
                    xyz, labels = unpack_semantic_pointcloud2(map_message)
                    if xyz.shape[0] > 0:
                        if use_move_base and mb_bridge is not None:
                            # Filter out UAV aerial LiDAR returns hitting Husky's own chassis
                            # so the UGV never traps itself in its own aerial shadow.
                            if pose is not None:
                                dx_self = xyz[:, 0] - float(pose[0])
                                dy_self = xyz[:, 1] - float(pose[1])
                                keep_non_self = (dx_self * dx_self + dy_self * dy_self) > (0.85 * 0.85)
                                if np.any(keep_non_self):
                                    xyz = xyz[keep_non_self]
                                    labels = labels[keep_non_self]
                            mb_bounds = None
                            if (
                                mb_bridge.config.enable_uav_scout
                                and mb_bridge.goal_xy is not None
                            ):
                                pad = float(mb_trav_cfg.padding_m) + 2.0
                                xs = [float(np.min(xyz[:, 0])), float(np.max(xyz[:, 0])), float(mb_bridge.goal_xy[0])]
                                ys = [float(np.min(xyz[:, 1])), float(np.max(xyz[:, 1])), float(mb_bridge.goal_xy[1])]
                                if pose is not None:
                                    xs.append(float(pose[0]))
                                    ys.append(float(pose[1]))
                                mb_bounds = (
                                    min(xs) - pad,
                                    min(ys) - pad,
                                    max(xs) + pad,
                                    max(ys) + pad,
                                )
                            mb_grid = trav_module.build_traversability_grid(
                                xyz, labels, mb_trav_cfg, bounds=mb_bounds
                            )
                            if pose is not None:
                                pgx, pgy = mb_grid.world_to_grid(float(pose[0]), float(pose[1]))
                                r_cells = max(1, int(math.ceil(0.85 / mb_grid.resolution_m)))
                                y0 = max(0, pgy - r_cells)
                                y1 = min(mb_grid.height, pgy + r_cells + 1)
                                x0 = max(0, pgx - r_cells)
                                x1 = min(mb_grid.width, pgx + r_cells + 1)
                                if y0 < y1 and x0 < x1:
                                    mb_grid.cost[y0:y1, x0:x1] = np.minimum(
                                        mb_grid.cost[y0:y1, x0:x1], 1
                                    )
                                    # The ground directly beneath Husky's tires is known traversable.
                                    mb_grid.unknown_mask[y0:y1, x0:x1] = False
                                    zero_patch = mb_grid.semantic_id[y0:y1, x0:x1] == 0
                                    mb_grid.semantic_id[y0:y1, x0:x1][zero_patch] = 1
                            mb_map_revision += 1
                            road_cells = int(np.count_nonzero(mb_grid.semantic_id == 1))
                            known_cells = int(np.count_nonzero(~mb_grid.unknown_mask))
                            mb_bridge.update_map_summary(
                                road_cells, known_cells, mb_map_revision
                            )
                            map_updated_now = True
                        else:
                            coordinator.update_map(xyz, labels, now_s)
                    else:
                        rospy.logwarn_throttle(
                            5.0, "收到空语义点云，保留当前（静态）地图"
                        )
                except Exception as exc:  # noqa: BLE001
                    rospy.logerr_throttle(2.0, "解码语义点云失败: %s", exc)

            if pose is None:
                if not use_move_base:
                    _publish_zero()
                if now_s - last_status_s >= 1.0:
                    status = _active_status_source().get_status()
                    payload = dict(status)
                    payload.update(
                        {
                            "stamp": now_s,
                            "elapsed_s": elapsed_s,
                            "pose_source": "none",
                            "reason": "等待 /callis/ugv/pose 或 /odometry/filtered",
                        }
                    )
                    status_pub.publish(
                        String(
                            data=json.dumps(
                                _json_safe(payload), ensure_ascii=False
                            )
                        )
                    )
                    last_status_s = now_s
                stop_event.wait(loop_period_s)
                continue

            # 3) 后端分支：move_base + TEB 或 legacy 协调器。
            output = None
            cmd = None
            replanned = False
            if use_move_base and mb_bridge is not None:
                if isinstance(uav_status, Mapping):
                    mb_bridge.update_uav_scout_status(dict(uav_status), now_bridge_s)
                if mb_bridge.goal_xy is not None and (
                    map_updated_now or (now_s - last_corridor_eval_s >= 1.0)
                ):
                    try:
                        plan_for_corridor = None
                        if mb_plan_xy.shape[0] >= 2 and mb_bridge.state == "NAVIGATING":
                            end_dist = math.hypot(
                                float(mb_plan_xy[-1, 0]) - float(mb_bridge.goal_xy[0]),
                                float(mb_plan_xy[-1, 1]) - float(mb_bridge.goal_xy[1]),
                            )
                            if end_dist <= 3.0:
                                plan_for_corridor = mb_plan_xy
                        # When UGV is parked in WAITING_UAV_SCOUT (Paradigm A),
                        # prefer the SAM-Road satellite street corridor (if active
                        # for this goal) so corridor verification tracks the exact
                        # street path the UAV is mapping; otherwise fall back to
                        # obstacle-aware A* on mb_grid.
                        if (
                            plan_for_corridor is None
                            and sam_road_guide_goal == mb_bridge.goal_xy
                            and sam_road_guide_xy.shape[0] >= 2
                        ):
                            plan_for_corridor = sam_road_guide_xy
                        if (
                            plan_for_corridor is None
                            and mb_grid is not None
                            and mb_bridge.config.enable_uav_scout
                        ):
                            if (
                                map_updated_now
                                or astar_guide_goal != mb_bridge.goal_xy
                                or astar_guide_xy.shape[0] < 2
                            ):
                                plan_res = planner_mod.plan_semantic_path(
                                    mb_grid,
                                    (float(pose[0]), float(pose[1])),
                                    mb_bridge.goal_xy,
                                    scout_astar_cfg,
                                )
                                astar_guide_goal = mb_bridge.goal_xy
                                plan_pts = (
                                    plan_res.smooth_path_xy
                                    if getattr(plan_res, "smooth_path_xy", None) is not None
                                    and np.asarray(plan_res.smooth_path_xy).shape[0] >= 2
                                    else getattr(plan_res, "raw_path_xy", None)
                                )
                                if (
                                    getattr(plan_res, "success", False)
                                    and plan_pts is not None
                                    and np.asarray(plan_pts).shape[0] >= 2
                                ):
                                    astar_guide_xy = np.asarray(
                                        plan_pts, dtype=np.float64
                                    )
                                else:
                                    astar_guide_xy = np.zeros((0, 2), dtype=np.float64)
                            if astar_guide_xy.shape[0] >= 2:
                                plan_for_corridor = astar_guide_xy
                        assessment = scout_planner_mod.analyze_corridor(
                            mb_grid,
                            (float(pose[0]), float(pose[1])),
                            mb_bridge.goal_xy,
                            global_path_xy=plan_for_corridor,
                            cfg=scout_cfg,
                        )
                        mb_bridge.update_corridor_assessment(assessment, now_bridge_s)
                        last_corridor_eval_s = now_s
                    except Exception as exc:  # noqa: BLE001
                        rospy.logwarn_throttle(5.0, "走廊盲区分析失败: %s", exc)
                if mb_status_code is not None:
                    pair = (mb_status_gid, int(mb_status_code))
                    if pair != last_mb_status_pair:
                        last_mb_status_pair = pair
                        # Ignore stale status from before our first dispatch.
                        if mb_bridge.dispatch_count > 0:
                            mb_bridge.on_move_base_status(int(mb_status_code), now_bridge_s)
                if now_s >= mb_goal_wait_ready_s:
                    act = mb_bridge.step(pose, now_bridge_s)
                    if act.cancel_goal and mb_cancel_pub is not None:
                        mb_cancel_pub.publish(GoalID())
                    if act.send_goal_xyyaw is not None:
                        _dispatch_move_base_goal(act.send_goal_xyyaw)
                    if act.scout_request is not None:
                        uav_xy_now = uav_pose_xy or _uav_pose_from_status(uav_status)
                        _publish_scout_request(
                            act.scout_request,
                            uav_xy_now,
                            pose,
                            now_bridge_s,
                            uav_status_opt=uav_status,
                        )
                status = mb_bridge.get_status(pose)
                replanned = map_updated_now
                grid = mb_grid
                path_xy = (
                    mb_plan_xy
                    if mb_plan_xy.shape[0] >= 2 and mb_bridge.state == "NAVIGATING"
                    else astar_guide_xy
                )
                obs_v, obs_w = float(mb_obs_vw[0]), float(mb_obs_vw[1])
            else:
                scan_summary = None
                if scan_message is not None:
                    try:
                        scan_summary = modules["controller"].summarize_laser_scan(
                            scan_message.ranges,
                            scan_message.angle_min,
                            scan_message.angle_increment,
                            pose,
                            coordinator.ctrl_cfg,
                        )
                    except Exception as exc:  # noqa: BLE001
                        rospy.logerr_throttle(2.0, "解析 LaserScan 失败: %s", exc)

                try:
                    output = coordinator.step(pose, now_s, scan_summary)
                except Exception as exc:  # noqa: BLE001 - 单帧异常不应让底盘失控
                    rospy.logerr_throttle(2.0, "协调器 step 失败: %s", exc)
                    output = None

                if output is None:
                    _publish_zero()
                    cmd = None
                    status = coordinator.get_status()
                    replanned = False
                    obs_v, obs_w = 0.0, 0.0
                else:
                    cmd = output.cmd
                    status = output.status
                    replanned = bool(output.replanned)
                    obs_v, obs_w = float(cmd.linear_mps), float(cmd.angular_radps)
                    twist = Twist()
                    twist.linear.x = obs_v
                    twist.angular.z = obs_w
                    if cmd_vel_pub is not None:
                        cmd_vel_pub.publish(twist)
                grid = coordinator.get_latest_grid()
                path_xy = coordinator.get_latest_path()

            state = str(status.get("state", "IDLE"))
            mode = str(status.get("mode", "IDLE"))
            state_changed = state != last_state or mode != last_mode

            # 4) 轨迹采样（静止时降频，避免 CSV 无意义膨胀）。
            if (use_move_base or cmd is not None) and (
                now_s - last_trajectory_s >= 0.5
                or state_changed
            ):
                trajectory_rows.append(
                    (
                        _iso_now(),
                        elapsed_s,
                        float(pose[0]),
                        float(pose[1]),
                        0.45,
                        float(pose[2]),
                        float(obs_v),
                        float(obs_w),
                        state,
                        mode,
                    )
                )
                last_trajectory_s = now_s
            last_state, last_mode = state, mode

            # 5) 代价图/路径：重规划立即发布，否则每 2 s 发布一次。
            if replanned or now_s - last_map_publish_s >= 2.0:
                goal_for_render = status.get("goal_xy")
                goal_tuple: tuple[float, float] | None = None
                if isinstance(goal_for_render, (list, tuple)) and len(goal_for_render) >= 2:
                    try:
                        goal_tuple = (
                            float(goal_for_render[0]),
                            float(goal_for_render[1]),
                        )
                    except (TypeError, ValueError):
                        goal_tuple = None
                try:
                    _publish_costmap_and_path(grid, path_xy, goal_tuple)
                except Exception as exc:  # noqa: BLE001
                    rospy.logerr_throttle(2.0, "发布代价图/路径失败: %s", exc)
                last_map_publish_s = now_s

                if path_xy is not None and path_xy.shape[0] > 0:
                    path_key = (
                        int(path_xy.shape[0]),
                        round(float(path_xy[0, 0]), 3),
                        round(float(path_xy[0, 1]), 3),
                        round(float(path_xy[-1, 0]), 3),
                        round(float(path_xy[-1, 1]), 3),
                    )
                    if replanned or path_key != last_path_key:
                        planned_snapshot += 1
                        stamp_text = _iso_now()
                        for index, point in enumerate(
                            np.asarray(path_xy, dtype=np.float64)
                        ):
                            if point.shape[0] < 2 or not np.isfinite(point[:2]).all():
                                continue
                            planned_path_rows.append(
                                (
                                    stamp_text,
                                    planned_snapshot,
                                    index,
                                    float(point[0]),
                                    float(point[1]),
                                    0.45,
                                )
                            )
                        last_path_key = path_key

            # 6) Web 控制台代价图 PNG：每 2 s 原子替换一次。
            if output_dir and now_s - last_png_s >= 2.0 and grid is not None:
                goal_for_render = status.get("goal_xy")
                goal_tuple = None
                if isinstance(goal_for_render, (list, tuple)) and len(goal_for_render) >= 2:
                    try:
                        goal_tuple = (
                            float(goal_for_render[0]),
                            float(goal_for_render[1]),
                        )
                    except (TypeError, ValueError):
                        goal_tuple = None
                try:
                    _write_costmap_png(
                        grid,
                        path_xy,
                        pose,
                        goal_tuple,
                        _uav_pose_from_status(uav_status),
                    )
                except Exception as exc:  # noqa: BLE001
                    rospy.logerr_throttle(5.0, "写出 ugv_costmap.png 失败: %s", exc)
                last_png_s = now_s

            # 7) 状态 JSON：每 1 s 一次；到达目标时立即落盘摘要与轨迹 CSV。
            if output_dir and state == "ARRIVED" and state_changed:
                try:
                    _export_outputs(
                        output_dir,
                        _active_status_source(),
                        trajectory_rows,
                        planned_path_rows,
                        config_path=args.config,
                        static_map_path=args.static_map_npz,
                        started_wall=started_wall,
                        elapsed_s=elapsed_s,
                        pose_source=source,
                        rate_hz=float(args.rate_hz),
                        extra={
                            "backend": args.backend,
                            "last_state": state,
                            "last_mode": mode,
                            "localization": _summarize_localization_stats(
                                latest.get("loc_stats")
                            ),
                            "static_map_points": (
                                int(static_map_xyz.shape[0])
                                if static_map_xyz is not None
                                else 0
                            ),
                        },
                    )
                    if grid is not None:
                        _write_costmap_png(
                            grid,
                            path_xy,
                            pose,
                            goal_tuple if "goal_tuple" in locals() else None,
                            _uav_pose_from_status(uav_status),
                        )
                except Exception as exc:  # noqa: BLE001
                    rospy.logerr_throttle(5.0, "到达目标导出 UGV 产物失败: %s", exc)
            if now_s - last_status_s >= 1.0:
                payload = dict(status)
                payload.update(
                    {
                        "stamp": now_s,
                        "elapsed_s": elapsed_s,
                        "pose_source": source,
                        "pose_xyyaw": [float(v) for v in pose],
                        "cmd": (
                            {
                                "linear_mps": float(obs_v),
                                "angular_radps": float(obs_w),
                                "mode": str(mode),
                            }
                        ),
                    }
                )
                status_pub.publish(
                    String(
                        data=json.dumps(
                            _json_safe(payload), ensure_ascii=False
                        )
                    )
                )
                last_status_s = now_s

            # 8) UAV 补扫请求：协调器只在状态迁移时给出一次。
            if output is not None and output.scout_mission_request:
                request = dict(output.scout_mission_request)
                request.setdefault("stamp", now_s)
                request.setdefault("source", "callis_ugv_nav")
                uav_mission_pub.publish(
                    String(
                        data=json.dumps(
                            _json_safe(request), ensure_ascii=False
                        )
                    )
                )
                rospy.loginfo(
                    "已请求 UAV 主动补扫：target=%s budget=%.1fs",
                    request.get("target_xy"),
                    float(request.get("budget_s", 0.0)),
                )

            # Wall-clock sleep avoids hanging forever in rospy.Rate.sleep()
            # when Gazebo /clock stops before SIGTERM reaches this host node.
            elapsed_tick = time.monotonic() - now_s
            remaining = loop_period_s - elapsed_tick
            if remaining > 0.0:
                stop_event.wait(remaining)
    except Exception as exc:  # noqa: BLE001 - 顶层兜底，保证 finally 停车
        rospy.logfatal("UGV 导航主循环异常退出: %s", exc)
    finally:
        stop_event.set()
        try:
            fallback_timer.shutdown()
        except Exception:  # noqa: BLE001
            pass
        _publish_zero()
        if output_dir:
            try:
                files = _export_outputs(
                    output_dir,
                    _active_status_source(),
                    trajectory_rows,
                    planned_path_rows,
                    config_path=args.config,
                    static_map_path=args.static_map_npz,
                    started_wall=started_wall,
                    elapsed_s=float(time.monotonic() - started_mono),
                    pose_source=pose_source,
                    rate_hz=float(args.rate_hz),
                    extra={
                        "backend": args.backend,
                        "last_state": last_state,
                        "last_mode": last_mode,
                        "localization": _summarize_localization_stats(
                            latest.get("loc_stats")
                        ),
                        "static_map_points": (
                            int(static_map_xyz.shape[0])
                            if static_map_xyz is not None
                            else 0
                        ),
                    },
                )
                rospy.loginfo(
                    "已导出 UGV 导航产物: %s",
                    ", ".join(sorted(files.values())),
                )
            except Exception as exc:  # noqa: BLE001
                rospy.logerr("导出 UGV 导航产物失败: %s", exc)
        _publish_zero()
        try:
            rospy.signal_shutdown("callis_ugv_nav 正常退出")
        except Exception:  # noqa: BLE001
            pass

    return 0


if __name__ == "__main__":
    sys.exit(main())