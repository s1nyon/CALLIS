"""Pure-Python config, static NPZ map, PointCloud2, and artifact export I/O for UGV nav."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from datetime import datetime
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from callis_core.taxonomy import load_taxonomy

# PointField.datatype -> (numpy scalar format, byte size)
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
_PALETTE_CACHE: dict[str, Tuple[np.ndarray, np.ndarray]] = {}


def _msg_attr(message: Any, name: str, default: Any = None) -> Any:
    if isinstance(message, Mapping):
        return message.get(name, default)
    return getattr(message, name, default)


def _field_name(field: Any) -> str:
    return str(_msg_attr(field, "name", "")).strip().lower()


def load_yaml_config(path: str) -> dict:
    """读取 YAML 配置文件并返回顶层字典。"""

    if path is None:
        raise ValueError("config path 不能为空")
    config_path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    with open(config_path, "r", encoding="utf-8") as stream:
        text = stream.read()

    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("读取 YAML 配置需要 PyYAML（python3-yaml）") from exc

    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML 顶层必须是映射，得到 {type(data).__name__}")
    return data


def _find_npz_array(npz: Any, candidates: Sequence[str]) -> Any:
    names = list(getattr(npz, "files", ()) or ())
    lower_map = {str(name).lower(): name for name in names}
    for candidate in candidates:
        key = lower_map.get(str(candidate).lower())
        if key is not None:
            return npz[key]
    for name in names:
        lowered = str(name).lower()
        for candidate in candidates:
            if str(candidate).lower() in lowered:
                return npz[name]
    return None


def _points_to_array(array: Any) -> np.ndarray:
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
    if arr.shape[0] == 3 and arr.shape[1] != 3:
        arr = arr.T
    if arr.shape[1] < 3:
        raise ValueError(f"点数组需要形状 [N, 3]，得到 {arr.shape}")
    return np.asarray(arr[:, :3], dtype=np.float64)


def _labels_to_uint8(array: Any, expected: int) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    arr = arr.reshape(-1)
    if arr.size != expected:
        raise ValueError(f"标签数量 {arr.size} 与点数量 {expected} 不一致")

    if arr.dtype.kind in "fc":
        values = np.nan_to_num(
            arr.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0
        )
        values = np.rint(values).astype(np.int64, copy=False)
    else:
        values = arr.astype(np.int64, copy=False)

    values = np.where((values >= 0) & (values <= 8), values, 0)
    return np.ascontiguousarray(values, dtype=np.uint8)


def load_static_map_npz(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """加载 Callis 静态三维语义地图 ``.npz``，返回 ``(xyz float32 [N,3], labels uint8 [N])``。"""

    if path is None:
        raise ValueError("static map path 不能为空")
    map_path = os.path.abspath(os.path.expanduser(os.fspath(path)))
    with np.load(map_path, allow_pickle=False) as npz:
        points_raw = _find_npz_array(
            npz, ("points", "xyz", "coords", "coordinates", "vertices", "point_cloud")
        )
        if points_raw is None:
            raise KeyError(
                f"{map_path} 中找不到点云数组（支持 points/xyz/coords 等键名）"
            )
        labels_raw = _find_npz_array(
            npz, ("labels", "semantic_labels", "class_ids", "semantic_ids", "classes", "label")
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
                    f"静态地图标签数量 {raw_labels.size} 与点数量 {raw_points.shape[0]} 不一致"
                )

    finite = np.isfinite(raw_points).all(axis=1)
    xyz = np.ascontiguousarray(raw_points[finite], dtype=np.float32)
    if labels_raw is None:
        labels = np.zeros(xyz.shape[0], dtype=np.uint8)
    else:
        labels = _labels_to_uint8(raw_labels[finite], xyz.shape[0])
    return xyz, np.ascontiguousarray(labels, dtype=np.uint8)


def parse_goal_arg(raw: str) -> Optional[Tuple[float, float]]:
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


def _load_palette() -> Tuple[np.ndarray, np.ndarray]:
    """返回 ``(class_ids, rgb)``，统一来源于 ``callis_core.taxonomy``。"""

    override = os.environ.get(_SEMANTIC_COLOR_ENV, "").strip()
    cache_key = override or "__default__"
    cached = _PALETTE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        taxonomy = load_taxonomy(override if override else None)
    except (OSError, ValueError, TypeError):
        taxonomy = load_taxonomy()

    palette_ids = np.asarray([c.id for c in taxonomy.classes], dtype=np.uint8)
    palette_rgb = np.asarray([c.color_rgb for c in taxonomy.classes], dtype=np.uint8)
    palette_ids.setflags(write=False)
    palette_rgb.setflags(write=False)
    _PALETTE_CACHE[cache_key] = (palette_ids, palette_rgb)
    return palette_ids, palette_rgb


def _labels_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """兼容仅带 RGB 字段的旧点云：按 ``callis_core.taxonomy`` 色表映射为类别 id。"""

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
            ((int(key) >> 16) & 0xFF, (int(key) >> 8) & 0xFF, int(key) & 0xFF),
            dtype=np.int32,
        )
        delta = palette_i32 - color[None, :]
        nearest = int(np.argmin(np.sum(delta * delta, axis=1)))
        lookup[index] = np.uint8(palette_ids[nearest])
    labels[unmatched_idx] = lookup[inverse]
    return labels


def unpack_semantic_pointcloud2(msg: Any) -> Tuple[np.ndarray, np.ndarray]:
    """把语义 ``PointCloud2`` 解码为 ``(xyz float32 [N,3], labels uint8 [N])``。

    优先读取强类型 ``label`` 字段；仅在未提供 ``label`` 字段时才回退到 RGB 解码。
    """

    fields = list(_msg_attr(msg, "fields", ()) or ())
    if not fields:
        raise ValueError("PointCloud2 没有 fields")

    field_map: dict[str, Any] = {}
    for field in fields:
        name = _field_name(field)
        if name and name not in field_map:
            field_map[name] = field

    def _require(name: str) -> Any:
        if name in field_map:
            return field_map[name]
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
        return np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.uint8)

    width = int(_msg_attr(msg, "width", 0) or 0)
    height = int(_msg_attr(msg, "height", 0) or 0)
    row_step = int(_msg_attr(msg, "row_step", 0) or 0)
    point_step = int(_msg_attr(msg, "point_step", 0) or 0)
    little_endian = not bool(_msg_attr(msg, "is_bigendian", False))
    prefix = "<" if little_endian else ">"

    rgb_field = field_map.get("rgb") or field_map.get("rgba")
    label_field = None
    for name in ("label", "labels", "semantic_label", "semantic_labels", "class_id", "semantic_id", "class"):
        if name in field_map:
            label_field = field_map[name]
            break
    r_field, g_field, b_field = field_map.get("r"), field_map.get("g"), field_map.get("b")
    split_rgb = r_field is not None and g_field is not None and b_field is not None

    spec: list[Tuple[str, int, str]] = []
    max_offset = 0

    def _add(internal_name: str, field: Any, *, force_format: Optional[str] = None) -> None:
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

    if label_field is not None:
        _add("label", label_field)
    elif rgb_field is not None:
        rgb_datatype = int(_msg_attr(rgb_field, "datatype", 0) or 0)
        if rgb_datatype not in (5, 6, 7):
            raise ValueError(
                f"rgb 字段必须是 FLOAT32/UINT32/INT32 之一，得到 datatype={rgb_datatype}"
            )
        _add("rgb", rgb_field, force_format="u4")
    elif split_rgb:
        _add("r", r_field, force_format="u1")
        _add("g", g_field, force_format="u1")
        _add("b", b_field, force_format="u1")
    else:
        raise ValueError("PointCloud2 缺少 label（或 rgb / r,g,b）字段")

    point_step = max(point_step, max_offset) if point_step > 0 else max_offset
    dtype = np.dtype(
        {
            "names": [item[0] for item in spec],
            "formats": [item[2] for item in spec],
            "offsets": [item[1] for item in spec],
            "itemsize": point_step,
        }
    )

    count = width * height if width > 0 and height > 0 else 0
    count = (len(data) // point_step) if count <= 0 else min(count, len(data) // point_step)
    if count <= 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.uint8)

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
        labels = _labels_to_uint8(cloud["label"], count)
    elif rgb_field is not None:
        packed = np.asarray(cloud["rgb"]).astype(np.uint32, copy=False)
        rgb = np.stack(
            (
                ((packed >> 16) & 0xFF).astype(np.uint8),
                ((packed >> 8) & 0xFF).astype(np.uint8),
                (packed & 0xFF).astype(np.uint8),
            ),
            axis=1,
        )
        labels = _labels_from_rgb(rgb)
    else:
        rgb = np.stack(
            (
                np.asarray(cloud["r"], dtype=np.uint8),
                np.asarray(cloud["g"], dtype=np.uint8),
                np.asarray(cloud["b"], dtype=np.uint8),
            ),
            axis=1,
        )
        labels = _labels_from_rgb(rgb)

    finite = np.isfinite(xyz).all(axis=1)
    if not np.all(finite):
        xyz = xyz[finite]
        labels = labels[finite]
    return np.ascontiguousarray(xyz, dtype=np.float32), np.ascontiguousarray(labels, dtype=np.uint8)


def _json_safe(value: Any) -> Any:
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


def _export_outputs(
    output_dir: str,
    coordinator: Any,
    trajectory_rows: Sequence[Sequence[Any]],
    planned_path_rows: Sequence[Sequence[Any]],
    *,
    config_path: str,
    static_map_path: Optional[str],
    started_wall: float,
    elapsed_s: float,
    pose_source: str,
    rate_hz: float,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, str]:
    """原子写出摘要/轨迹/规划路径，返回文件路径。"""

    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "ugv_nav_summary.json")
    trajectory_path = os.path.join(output_dir, "ugv_trajectory.csv")
    planned_path_path = os.path.join(output_dir, "ugv_planned_path.csv")
    costmap_png_path = os.path.join(output_dir, "ugv_costmap.png")

    trajectory_length = 0.0
    previous: Optional[Tuple[float, float]] = None
    for row in trajectory_rows:
        try:
            x, y = float(row[2]), float(row[3])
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
            max((int(row[1]) for row in planned_path_rows if len(row) > 1), default=0)
        ),
        "files": files,
    }
    try:
        summary["status"] = coordinator.get_status()
    except Exception as exc:  # noqa: BLE001
        summary["status_error"] = str(exc)
    if extra:
        summary.update(dict(extra))

    _atomic_write_text(
        summary_path, json.dumps(_json_safe(summary), ensure_ascii=False, indent=2)
    )
    _atomic_write_csv(
        trajectory_path,
        ("stamp_iso", "elapsed_s", "x", "y", "z", "yaw", "linear_mps", "angular_radps", "state", "mode"),
        trajectory_rows,
    )
    _atomic_write_csv(
        planned_path_path,
        ("stamp_iso", "snapshot", "index", "x", "y", "z"),
        planned_path_rows,
    )
    return files
