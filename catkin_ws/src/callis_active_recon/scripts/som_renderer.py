#!/usr/bin/env python3
"""Render a compact Set-of-Mark (SoM) top-down map for Qwen / offline review.

The module is deliberately self-contained: it only depends on NumPy, Pillow and
the Python standard library.  It does not import ROS or matplotlib and can be
used directly by the active-recon node or from an offline ``.npz`` viewer.

World / image conventions
--------------------------
* World ``+X`` points right (East) and ``+Y`` points up (North).
* Image column is roughly ``(x - x_min) / span_x * width``.
* Image row is ``map_height - 1 - py`` so that North is up.
* Unknown (semantic id 0) is highlighted in bright magenta by default.

Candidate compatibility
-----------------------
Each item in ``candidates`` may be an object or a mapping.  The following
field aliases are accepted::

    candidate_id / id
    hole_centroid / hole_xyz
    viewpoint / view_xyz / viewpoint_xyz
    layer

``layer`` is used for the marker accent colour (ground / facade / roof) and is
also reported in the metadata for offline inspection.
"""

from __future__ import annotations

import io
import json
import math
import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PathLike = Union[str, Path]
RGB = Tuple[int, int, int]

DEFAULT_BACKGROUND_HEX = "#171D24"
DEFAULT_UNKNOWN_HIGHLIGHT_HEX = "#FF3DF0"
DEFAULT_UNKNOWN_NEUTRAL_HEX = "#64748B"

_LEGEND_HEIGHT = 44
_AUTO_BOUNDS_PAD_M = 5.0
_VIEWPOINT_CYAN: RGB = (103, 232, 249)
_UAV_GREEN: RGB = (57, 255, 136)
_AXIS_LIGHT: RGB = (203, 213, 225)
_INK: RGB = (5, 8, 12)

# The fallback palette is intentionally identical to semantic_classes_v1.json
# for ids 1..8.  Id 0 is overridden with the high-visibility Unknown colour so
# the renderer always makes unobserved space obvious to the VLM.
_BUILTIN_SEMANTIC_HEX: Dict[int, str] = {
    0: DEFAULT_UNKNOWN_NEUTRAL_HEX,
    1: "#3B82F6",  # Road
    2: "#E9A23B",  # Building
    3: "#16865D",  # Vegetation
    4: "#8BCB77",  # Grass
    5: "#A78BFA",  # Sidewalk
    6: "#A48365",  # Terrain
    7: "#EF6461",  # Vehicle
    8: "#CBD5E1",  # Other
}


def hex_to_rgb(color: str) -> Tuple[int, int, int]:
    """Convert ``#RRGGBB`` (or ``RRGGBB`` / ``#RGB``) to an RGB tuple."""

    if not isinstance(color, str):
        raise TypeError("color must be a hex string")
    text = color.strip()
    if text.startswith("#"):
        text = text[1:]
    elif text.lower().startswith("0x"):
        text = text[2:]
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        raise ValueError("invalid hex colour: {!r}".format(color))
    try:
        return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
    except ValueError as exc:
        raise ValueError("invalid hex colour: {!r}".format(color)) from exc


def _fallback_palette(unknown_highlight_hex: str) -> np.ndarray:
    """Build the built-in 256-entry semantic LUT."""

    lut = np.empty((256, 3), dtype=np.uint8)
    lut[:, :] = hex_to_rgb(DEFAULT_UNKNOWN_NEUTRAL_HEX)
    for class_id, hex_color in _BUILTIN_SEMANTIC_HEX.items():
        lut[int(class_id)] = hex_to_rgb(hex_color)
    # Unknown must always be the requested high-visibility colour.
    lut[0] = hex_to_rgb(unknown_highlight_hex)
    return lut


def load_semantic_palette(
    classes_config_path: Optional[Union[str, Path]] = None,
    unknown_highlight_hex: str = DEFAULT_UNKNOWN_HIGHLIGHT_HEX,
) -> np.ndarray:
    """Return a ``[256, 3]`` uint8 RGB lookup table.

    ``classes_config_path`` may point at ``semantic_classes_v1.json`` (or a
    compatible JSON document containing ``classes[*].id`` and
    ``classes[*].color``).  Missing/unreadable/malformed config files safely
    fall back to the built-in Callis palette.  Unknown (id 0) is always
    overridden with ``unknown_highlight_hex``.
    """

    lut = _fallback_palette(unknown_highlight_hex)
    if classes_config_path is None:
        return lut

    try:
        raw = Path(classes_config_path).read_text(encoding="utf-8")
        document = json.loads(raw)
    except (OSError, ValueError, TypeError):
        return lut

    if isinstance(document, Mapping):
        classes = document.get("classes")
    elif isinstance(document, list):
        classes = document
    else:
        classes = None
    if not isinstance(classes, list):
        return lut

    for entry in classes:
        if not isinstance(entry, Mapping):
            continue
        try:
            class_id = int(entry.get("id"))
        except (TypeError, ValueError):
            continue
        if class_id < 0 or class_id > 255:
            continue
        color = entry.get("color")
        if color is None:
            color = entry.get("color_hex")
        if color is None:
            color = entry.get("hex")
        if not isinstance(color, str):
            continue
        try:
            lut[class_id] = hex_to_rgb(color)
        except ValueError:
            continue

    # Even if the JSON documents the original grey Unknown, SoM must highlight
    # it so that unobserved voxels cannot be confused with grey scene classes.
    lut[0] = hex_to_rgb(unknown_highlight_hex)
    return lut


@lru_cache(maxsize=64)
def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Load DejaVu when available, otherwise use Pillow's default font."""

    size = max(6, int(size))
    names = []
    if bold:
        names.extend(
            (
                "DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
                "/usr/local/share/fonts/DejaVuSans-Bold.ttf",
            )
        )
    names.extend(
        (
            "DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/local/share/fonts/DejaVuSans.ttf",
        )
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            continue

    # Pillow >= 10.1 supports a size argument; older releases do not.
    try:
        return ImageFont.load_default(size=size)  # type: ignore[call-arg]
    except (TypeError, AttributeError):
        return ImageFont.load_default()


def _text_bbox(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont
) -> Tuple[int, int, int, int]:
    """Return a stable top-left-relative text bounding box."""

    try:
        return draw.textbbox((0, 0), text, font=font)
    except (AttributeError, ValueError):
        width, height = draw.textsize(text, font=font)  # type: ignore[attr-defined]
        return (0, 0, int(width), int(height))


def _text_size(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont
) -> Tuple[int, int]:
    bbox = _text_bbox(draw, text, font)
    return max(0, bbox[2] - bbox[0]), max(0, bbox[3] - bbox[1])


def _draw_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: RGB,
) -> None:
    """Draw text with its visible bounding box's top-left at ``(x, y)``."""

    bbox = _text_bbox(draw, text, font)
    draw.text((x - bbox[0], y - bbox[1]), text, font=font, fill=fill)


def _clamp(value: float, low: float, high: float) -> float:
    if high < low:
        return low
    return max(low, min(high, value))


def _rect_intersection_area(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float((x1 - x0) * (y1 - y0))


def _field(
    obj: Any, names: Sequence[str], default: Any = None
) -> Any:
    """Read the first present non-None field from a mapping or object."""

    for name in names:
        if isinstance(obj, Mapping):
            try:
                if name in obj:
                    value = obj[name]
                    if value is not None:
                        return value
            except Exception:
                continue
        else:
            try:
                if hasattr(obj, name):
                    value = getattr(obj, name)
                    if value is not None and not callable(value):
                        return value
            except Exception:
                continue
    return default


def _coerce_xy(value: Any) -> Optional[Tuple[float, float]]:
    """Convert an ``[x, y, ...]`` value (or x/y mapping) to finite ``(x, y)``."""

    if value is None:
        return None
    if isinstance(value, Mapping):
        if "x" in value and "y" in value:
            value = (value["x"], value["y"])
        else:
            return None
    elif not isinstance(value, (list, tuple, np.ndarray)):
        x = _field(value, ("x",))
        y = _field(value, ("y",))
        if x is None or y is None:
            return None
        value = (x, y)

    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size < 2:
        return None
    x, y = float(arr[0]), float(arr[1])
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return (x, y)


def _coerce_pose(
    pose: Optional[Sequence[float]],
) -> Tuple[Optional[Tuple[float, float]], Optional[float]]:
    """Parse ``(x, y, z[, yaw])``; yaw is optional and measured in radians."""

    if pose is None:
        return None, None
    try:
        arr = np.asarray(pose, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None, None
    if arr.size < 2:
        return None, None
    x, y = float(arr[0]), float(arr[1])
    if not math.isfinite(x) or not math.isfinite(y):
        return None, None
    yaw: Optional[float] = None
    if arr.size >= 4 and math.isfinite(float(arr[3])):
        yaw = float(arr[3])
    return (x, y), yaw


def _coerce_trajectory(value: Optional[np.ndarray]) -> np.ndarray:
    if value is None:
        return np.empty((0, 2), dtype=np.float64)
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return np.empty((0, 2), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    xy = arr[:, :2]
    mask = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
    return np.ascontiguousarray(xy[mask])


def _layer_text(layer: Any) -> Optional[str]:
    if layer is None:
        return None
    if isinstance(layer, str):
        text = layer.strip()
        return text or None
    for attr in ("name", "value"):
        try:
            value = getattr(layer, attr)
        except Exception:
            continue
        if isinstance(value, str):
            text = value.strip()
            if text:
                return text
    text = str(layer).strip()
    return text or None


def _layer_rgb(layer: Optional[str]) -> RGB:
    """Accent colour for a hole layer; all choices are high-contrast."""

    text = (layer or "").lower()
    if "ground" in text:
        return (253, 230, 138)  # amber
    if "fac" in text or "wall" in text:
        return (253, 186, 116)  # warm orange
    if "roof" in text or "top" in text:
        return (196, 181, 253)  # violet
    return (255, 209, 102)  # neutral amber


def _candidate_label(candidate_id: Any, ordinal: int) -> str:
    """Prefer an explicit H-number, otherwise use the enumeration order."""

    if isinstance(candidate_id, str):
        match = re.fullmatch(r"\s*[Hh]\s*[-_]?\s*(\d{1,3})\s*", candidate_id)
        if match:
            number = int(match.group(1))
            if number > 0:
                return "H{:02d}".format(number)
        if candidate_id.strip().isdigit():
            number = int(candidate_id.strip())
            if number > 0:
                return "H{:02d}".format(number)
    elif isinstance(candidate_id, (int, np.integer)) and not isinstance(
        candidate_id, bool
    ):
        number = int(candidate_id)
        if 0 < number < 100:
            return "H{:02d}".format(number)
    return "H{:02d}".format(ordinal)


def _json_safe_id(value: Any) -> Optional[Union[str, int, float]]:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        try:
            return value.item()
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def _prepare_candidates(candidates: Sequence[Any]) -> list:
    """Normalise candidate objects/mappings into simple render records."""

    records: list = []
    if candidates is None:
        return records
    try:
        iterator = iter(candidates)
    except TypeError:
        return records

    for item in iterator:
        hole = _coerce_xy(
            _field(item, ("hole_centroid", "hole_xyz", "hole_center", "centroid"))
        )
        view = _coerce_xy(
            _field(
                item,
                (
                    "viewpoint",
                    "view_xyz",
                    "viewpoint_xyz",
                    "camera_position",
                ),
            )
        )
        if hole is None and view is None:
            continue
        layer = _layer_text(_field(item, ("layer",)))
        candidate_id = _field(item, ("candidate_id", "id"))
        ordinal = len(records) + 1
        records.append(
            {
                "label": _candidate_label(candidate_id, ordinal),
                "candidate_id": _json_safe_id(candidate_id),
                "layer": layer,
                "hole": hole,
                "view": view,
            }
        )
    return records


def _prepare_points(
    xyz: np.ndarray, labels: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return rendered points, z-order, label ids, and all finite XY points.

    Returned tuple: ``(render_xy, render_z, render_labels, finite_xy)``.
    Invalid rows are dropped rather than raising, which keeps an empty or
    partially invalid map safe to visualise.
    """

    empty_xy = np.empty((0, 2), dtype=np.float64)
    empty_z = np.empty((0,), dtype=np.float64)
    empty_labels = np.empty((0,), dtype=np.int64)
    try:
        arr = np.asarray(xyz, dtype=np.float64)
    except (TypeError, ValueError):
        return empty_xy, empty_z, empty_labels, empty_xy
    if arr.ndim == 1 and arr.size >= 2:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        return empty_xy, empty_z, empty_labels, empty_xy

    xs = arr[:, 0]
    ys = arr[:, 1]
    if arr.shape[1] >= 3:
        zs = np.array(arr[:, 2], dtype=np.float64, copy=True)
        zs[~np.isfinite(zs)] = 0.0
    else:
        zs = np.zeros(arr.shape[0], dtype=np.float64)

    finite_xy = np.isfinite(xs) & np.isfinite(ys)
    all_xy = np.column_stack((xs[finite_xy], ys[finite_xy]))
    if all_xy.shape[0] == 0:
        return empty_xy, empty_z, empty_labels, empty_xy

    n = arr.shape[0]
    try:
        label_arr = np.asarray(labels, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        label_arr = np.empty((0,), dtype=np.float64)
    if label_arr.size < n:
        label_arr = np.pad(
            label_arr, (0, n - label_arr.size), constant_values=np.nan
        )
    label_arr = label_arr[:n]

    finite_label = np.isfinite(label_arr)
    in_range = (label_arr >= 0.0) & (label_arr <= 255.0)
    render_mask = finite_xy & finite_label & in_range

    render_xy = np.column_stack((xs[render_mask], ys[render_mask]))
    render_z = zs[render_mask]
    rounded = np.rint(label_arr[render_mask]).astype(np.int64, copy=False)
    render_labels = np.clip(rounded, 0, 255)
    return render_xy, render_z, render_labels, all_xy


def _compute_bounds(
    finite_xy: np.ndarray,
    records: Sequence[Mapping[str, Any]],
    uav_xy: Optional[Tuple[float, float]],
    trajectory_xy: np.ndarray,
    bounds_xy: Optional[Tuple[float, float, float, float]],
) -> Tuple[float, float, float, float]:
    """Compute effective ``(min_x, min_y, max_x, max_y)`` bounds."""

    if bounds_xy is not None:
        try:
            values = [float(value) for value in bounds_xy]
        except (TypeError, ValueError) as exc:
            raise ValueError("bounds_xy must contain four finite numbers") from exc
        if len(values) != 4 or not all(math.isfinite(value) for value in values):
            raise ValueError("bounds_xy must contain four finite numbers")
        min_x, min_y, max_x, max_y = values
        if max_x <= min_x:
            center = 0.5 * (min_x + max_x)
            min_x, max_x = center - 0.5, center + 0.5
        if max_y <= min_y:
            center = 0.5 * (min_y + max_y)
            min_y, max_y = center - 0.5, center + 0.5
        return (min_x, min_y, max_x, max_y)

    arrays = []
    if finite_xy.size:
        arrays.append(finite_xy[:, :2])
    for record in records:
        for key in ("hole", "view"):
            point = record.get(key)
            if point is not None:
                arrays.append(np.asarray([point], dtype=np.float64))
    if uav_xy is not None:
        arrays.append(np.asarray([uav_xy], dtype=np.float64))
    if trajectory_xy.size:
        arrays.append(trajectory_xy[:, :2])

    if not arrays:
        return (-20.0, -20.0, 20.0, 20.0)

    stacked = np.vstack(arrays)
    min_x = float(np.min(stacked[:, 0])) - _AUTO_BOUNDS_PAD_M
    min_y = float(np.min(stacked[:, 1])) - _AUTO_BOUNDS_PAD_M
    max_x = float(np.max(stacked[:, 0])) + _AUTO_BOUNDS_PAD_M
    max_y = float(np.max(stacked[:, 1])) + _AUTO_BOUNDS_PAD_M
    return (min_x, min_y, max_x, max_y)


def _world_to_px(
    x: float,
    y: float,
    bounds: Tuple[float, float, float, float],
    width: int,
    map_height: int,
) -> Tuple[float, float]:
    min_x, min_y, max_x, max_y = bounds
    span_x = max(1e-12, max_x - min_x)
    span_y = max(1e-12, max_y - min_y)
    col = (x - min_x) / span_x * float(width) - 0.5
    row = float(map_height) - 0.5 - (y - min_y) / span_y * float(map_height)
    return col, row


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: Tuple[float, float],
    end: Tuple[float, float],
    fill: RGB,
    width: int = 2,
    head: float = 8.0,
) -> None:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 2.0:
        return
    ux, uy = dx / length, dy / length
    head = max(4.0, min(head, length * 0.7))
    base = (end[0] - ux * head, end[1] - uy * head)
    px, py = -uy, ux
    half = head * 0.55

    draw.line([start, end], fill=_INK, width=max(2, width + 2))
    draw.line([start, base], fill=fill, width=max(1, width))
    triangle = [
        (end[0], end[1]),
        (base[0] + px * half, base[1] + py * half),
        (base[0] - px * half, base[1] - py * half),
    ]
    draw.polygon(triangle, fill=fill, outline=_INK)


def _choose_label_rect(
    cx: float,
    cy: float,
    width: int,
    height: int,
    radius: int,
    occupied: Sequence[Tuple[float, float, float, float]],
    image_width: int,
    image_height: int,
    margin: int = 3,
) -> Tuple[int, int, int, int]:
    """Pick a nearby label box with minimal overlap against occupied boxes."""

    max_x = max(float(margin), float(image_width - width - margin))
    max_y = max(float(margin), float(image_height - height - margin))

    positions = []
    gap = radius + 7.0
    # Preferred cardinal positions.
    positions.extend(
        (
            (cx + gap, cy - height / 2.0),
            (cx - width - gap, cy - height / 2.0),
            (cx - width / 2.0, cy - radius - height - 6.0),
            (cx - width / 2.0, cy + radius + 6.0),
            (cx + gap * 0.85, cy - height - radius - 5.0),
            (cx - width - gap * 0.85, cy - height - radius - 5.0),
            (cx + gap * 0.85, cy + radius + 5.0),
            (cx - width - gap * 0.85, cy + radius + 5.0),
        )
    )
    # A simple radial fallback handles dense candidate clusters.
    radial = radius + 0.55 * max(width, height) + 5.0
    for degrees in range(0, 360, 30):
        angle = math.radians(degrees)
        positions.append(
            (
                cx + math.cos(angle) * radial - width / 2.0,
                cy + math.sin(angle) * radial - height / 2.0,
            )
        )

    best_rect: Optional[Tuple[int, int, int, int]] = None
    best_score: Optional[Tuple[float, float]] = None
    for left, top in positions:
        x0 = int(round(_clamp(left, margin, max_x)))
        y0 = int(round(_clamp(top, margin, max_y)))
        rect = (x0, y0, x0 + width, y0 + height)
        overlap = sum(_rect_intersection_area(rect, other) for other in occupied)
        center_x = x0 + width / 2.0
        center_y = y0 + height / 2.0
        distance = math.hypot(center_x - cx, center_y - cy)
        if overlap <= 0.0:
            return rect
        score = (overlap, distance)
        if best_score is None or score < best_score:
            best_score = score
            best_rect = rect
    return best_rect if best_rect is not None else (margin, margin, margin + width, margin + height)


def _draw_leader(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: int,
    rect: Tuple[int, int, int, int],
    color: RGB,
) -> None:
    x0, y0, x1, y1 = rect
    target_x = _clamp(cx, x0, x1)
    target_y = _clamp(cy, y0, y1)
    dx = target_x - cx
    dy = target_y - cy
    distance = math.hypot(dx, dy)
    if distance < radius + 3:
        return
    ux, uy = dx / distance, dy / distance
    start = (cx + ux * (radius + 2), cy + uy * (radius + 2))
    if math.hypot(target_x - start[0], target_y - start[1]) < 2.0:
        return
    draw.line([start, (target_x, target_y)], fill=_INK, width=3)
    draw.line([start, (target_x, target_y)], fill=color, width=1)


def _nice_scale_length(raw_meters: float) -> float:
    """Return the largest 1/2/5 * 10^n value not exceeding ``raw_meters``."""

    if not math.isfinite(raw_meters) or raw_meters <= 0.0:
        return 1.0
    exponent = math.floor(math.log10(raw_meters))
    base = 10.0 ** exponent
    for multiplier in (5.0, 2.0, 1.0):
        value = multiplier * base
        if value <= raw_meters * 1.0000001:
            return value
    return base


def _format_scale(value: float) -> str:
    if value >= 1.0:
        if abs(value - round(value)) < 1e-9:
            return "{} m".format(int(round(value)))
        return "{:g} m".format(value)
    if value >= 0.01:
        return "{:g} cm".format(value * 100.0)
    return "{:g} mm".format(value * 1000.0)


def _pack_legend_items(
    items: Sequence[Dict[str, Any]], available_width: float
) -> list:
    rows: list = []
    current: list = []
    current_width = 0.0
    for item in items:
        item_width = 13.0 + float(item["text_width"])
        needed = item_width if not current else 9.0 + item_width
        if current and current_width + needed > available_width:
            rows.append(current)
            current = [item]
            current_width = item_width
        else:
            current.append(item)
            current_width += needed
    if current:
        rows.append(current)
    return rows


def _draw_legend(
    canvas: Image.Image,
    map_height: int,
    palette: np.ndarray,
    meters_per_pixel_x: float,
    max_size_px: int,
) -> None:
    width, total_height = canvas.size
    draw = ImageDraw.Draw(canvas)
    bar_top = map_height

    draw.rectangle((0, bar_top, width - 1, total_height - 1), fill=(16, 22, 29))
    draw.line((0, bar_top, width - 1, bar_top), fill=(55, 65, 81), width=1)

    base_size = max(7, min(11, int(round(max_size_px * 0.0135))))
    scale_width = 128 if width >= 430 else max(66, int(width * 0.30))
    available_width = max(44.0, float(width - scale_width - 20))

    entries = [
        ("Unknown", tuple(int(c) for c in palette[0]), "square"),
        ("Road", tuple(int(c) for c in palette[1]), "square"),
        ("Building", tuple(int(c) for c in palette[2]), "square"),
        ("Vegetation", tuple(int(c) for c in palette[3]), "square"),
        ("Viewpoint", _VIEWPOINT_CYAN, "circle"),
        ("UAV", _UAV_GREEN, "circle"),
    ]

    chosen_font = _load_font(base_size)
    chosen_rows: list = []
    chosen_text_height = 0
    for size in range(base_size, 6, -1):
        font = _load_font(size)
        prepared = []
        for text, color, shape in entries:
            text_width, text_height = _text_size(draw, text, font)
            prepared.append(
                {
                    "text": text,
                    "color": color,
                    "shape": shape,
                    "text_width": text_width,
                    "text_height": text_height,
                }
            )
        rows = _pack_legend_items(prepared, available_width)
        row_height = max(1, max(item["text_height"] for item in prepared)) + 3
        if len(rows) <= 3 and len(rows) * row_height <= _LEGEND_HEIGHT - 4:
            chosen_font = font
            chosen_rows = rows
            chosen_text_height = max(item["text_height"] for item in prepared)
            break
    else:
        # Pathological tiny canvases: keep all labels but accept clipping.
        prepared = []
        for text, color, shape in entries:
            text_width, text_height = _text_size(draw, text, chosen_font)
            prepared.append(
                {
                    "text": text,
                    "color": color,
                    "shape": shape,
                    "text_width": text_width,
                    "text_height": text_height,
                }
            )
        chosen_rows = _pack_legend_items(prepared, available_width)
        chosen_text_height = max(item["text_height"] for item in prepared)

    row_height = chosen_text_height + 3
    y_start = bar_top + max(2, (_LEGEND_HEIGHT - len(chosen_rows) * row_height) // 2)
    for row_index, row in enumerate(chosen_rows):
        row_center_y = y_start + row_index * row_height + row_height / 2.0
        x = 9.0
        for item in row:
            icon_top = row_center_y - 4.5
            if item["shape"] == "circle":
                draw.ellipse(
                    (x, icon_top, x + 9, icon_top + 9),
                    fill=item["color"],
                    outline=_INK,
                )
            else:
                draw.rectangle(
                    (x, icon_top, x + 9, icon_top + 9),
                    fill=item["color"],
                    outline=_INK,
                )
            _draw_text(
                draw,
                x + 13.0,
                row_center_y - item["text_height"] / 2.0,
                item["text"],
                chosen_font,
                (226, 232, 240),
            )
            x += 13.0 + item["text_width"] + 9.0

    # Scale bar at the far right of the footer.
    max_bar_px = max(18.0, min(110.0, float(scale_width - 22)))
    target_px = max(18.0, min(max_bar_px, width * 0.14))
    nice_meters = _nice_scale_length(target_px * max(1e-12, meters_per_pixel_x))
    bar_px = nice_meters / max(1e-12, meters_per_pixel_x)
    if bar_px > max_bar_px:
        nice_meters = _nice_scale_length(max_bar_px * meters_per_pixel_x * 0.999)
        bar_px = nice_meters / max(1e-12, meters_per_pixel_x)
    bar_px = float(_clamp(bar_px, 5.0, max_bar_px))

    bar_x2 = float(width - 11)
    bar_x1 = bar_x2 - bar_px
    bar_y = float(bar_top + 30)
    draw.line((bar_x1, bar_y, bar_x2, bar_y), fill=_INK, width=4)
    draw.line((bar_x1, bar_y, bar_x2, bar_y), fill=(241, 245, 249), width=2)
    draw.line((bar_x1, bar_y - 4, bar_x1, bar_y + 4), fill=(241, 245, 249), width=2)
    draw.line((bar_x2, bar_y - 4, bar_x2, bar_y + 4), fill=(241, 245, 249), width=2)

    scale_text = _format_scale(nice_meters)
    scale_width_px, scale_height_px = _text_size(draw, scale_text, chosen_font)
    _draw_text(
        draw,
        (bar_x1 + bar_x2) / 2.0 - scale_width_px / 2.0,
        bar_top + 8.0,
        scale_text,
        chosen_font,
        (241, 245, 249),
    )


def render_som_topdown(
    xyz: np.ndarray,
    labels: np.ndarray,
    candidates: Sequence[Any],
    uav_pose: Optional[Sequence[float]] = None,
    trajectory_xy: Optional[np.ndarray] = None,
    classes_config_path: Optional[Union[str, Path]] = None,
    max_size_px: int = 768,
    background_hex: str = DEFAULT_BACKGROUND_HEX,
    unknown_highlight_hex: str = DEFAULT_UNKNOWN_HIGHLIGHT_HEX,
    bounds_xy: Optional[Tuple[float, float, float, float]] = None,
    title: Optional[str] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Render a top-down SoM PNG and return ``(png_bytes, metadata)``.

    Parameters
    ----------
    xyz:
        ``[N, 2]`` or ``[N, 3]`` world coordinates.  Missing Z is treated as 0.
    labels:
        Semantic ids (0 = Unknown, 1..8 = Callis classes).  Invalid rows are
        ignored safely.
    candidates:
        ViewpointCandidate-like objects or mappings.  See module docstring.
    uav_pose:
        Optional ``(x, y, z[, yaw])`` in radians.  If yaw is omitted, the
        heading hint is drawn toward world +X.
    trajectory_xy:
        Optional ``[T, 2]`` (or wider) trajectory polyline.
    classes_config_path:
        Optional semantic class JSON; falls back to the built-in palette.
    max_size_px:
        Hard upper bound for both PNG width and height.
    background_hex:
        Map background colour.
    unknown_highlight_hex:
        Semantic id 0 highlight colour.
    bounds_xy:
        Optional fixed ``(min_x, min_y, max_x, max_y)``.  If omitted, bounds
        are fit to valid voxels/candidate coordinates plus a 5 m margin.
    title:
        Optional short title overlay.
    output_path:
        Optional PNG path; parent directories are created automatically.

    Returns
    -------
    (png_bytes, meta_dict)
        ``meta_dict`` contains at least ``width``, ``height``, ``bounds_xy``,
        ``meters_per_pixel`` and ``candidate_count``.
    """

    max_px = int(max_size_px)
    if max_px <= _LEGEND_HEIGHT:
        raise ValueError("max_size_px must be greater than the 44 px legend")
    background = hex_to_rgb(background_hex)
    palette = load_semantic_palette(
        classes_config_path=classes_config_path,
        unknown_highlight_hex=unknown_highlight_hex,
    )

    uav_xy, uav_yaw = _coerce_pose(uav_pose)
    trajectory = _coerce_trajectory(trajectory_xy)
    records = _prepare_candidates(candidates)
    render_xy, render_z, render_labels, finite_xy = _prepare_points(xyz, labels)
    bounds = _compute_bounds(
        finite_xy, records, uav_xy, trajectory, bounds_xy
    )

    min_x, min_y, max_x, max_y = bounds
    span_x = max(1e-12, max_x - min_x)
    span_y = max(1e-12, max_y - min_y)
    max_map_height = max_px - _LEGEND_HEIGHT
    scale = min(float(max_px) / span_x, float(max_map_height) / span_y)
    width = max(1, min(max_px, int(math.floor(span_x * scale + 1e-9))))
    map_height = max(
        1, min(max_map_height, int(math.floor(span_y * scale + 1e-9)))
    )
    meters_per_pixel_x = span_x / float(width)
    meters_per_pixel_y = span_y / float(map_height)
    meters_per_pixel = max(meters_per_pixel_x, meters_per_pixel_y)

    map_rgb = np.empty((map_height, width, 3), dtype=np.uint8)
    map_rgb[:, :] = background

    inside_count = 0
    if render_xy.shape[0] > 0:
        inside = (
            (render_xy[:, 0] >= min_x)
            & (render_xy[:, 0] <= max_x)
            & (render_xy[:, 1] >= min_y)
            & (render_xy[:, 1] <= max_y)
        )
        inside_count = int(np.count_nonzero(inside))
        if inside_count:
            xs = render_xy[inside, 0]
            ys = render_xy[inside, 1]
            zs = render_z[inside]
            ids = render_labels[inside]

            cols = np.floor((xs - min_x) / span_x * width).astype(np.intp)
            rows_y = np.floor((ys - min_y) / span_y * map_height).astype(np.intp)
            np.clip(cols, 0, width - 1, out=cols)
            np.clip(rows_y, 0, map_height - 1, out=rows_y)
            rows = map_height - 1 - rows_y
            flat_indices = rows.astype(np.int64) * int(width) + cols.astype(np.int64)

            # Primary key: pixel index. Secondary key: Z ascending.  The last
            # occurrence at each pixel is therefore the highest voxel.
            order = np.lexsort((zs, flat_indices))
            sorted_indices = flat_indices[order]
            sorted_colors = palette[ids[order]]
            if sorted_indices.size:
                keep = np.empty(sorted_indices.size, dtype=bool)
                keep[-1] = True
                keep[:-1] = sorted_indices[1:] != sorted_indices[:-1]
                flat_map = map_rgb.reshape(-1, 3)
                flat_map[sorted_indices[keep]] = sorted_colors[keep]

    map_image = Image.fromarray(map_rgb, mode="RGB")
    draw = ImageDraw.Draw(map_image)

    # Font sizes scale gently with the requested canvas size.
    title_size = max(9, min(18, int(round(max_px * 0.022))))
    hole_font = _load_font(max(8, min(15, int(round(max_px * 0.019)))), bold=True)
    small_bold = _load_font(max(7, min(12, int(round(max_px * 0.014)))), bold=True)
    axis_font = _load_font(max(7, min(10, int(round(max_px * 0.0125)))))
    title_font = _load_font(title_size, bold=True)
    hole_radius = max(4, min(12, int(round(min(width, map_height) * 0.018))))
    view_radius = max(3, min(6, hole_radius // 2 + 1))

    # Trajectory first so candidate markers and labels stay readable.
    if trajectory.shape[0] > 0:
        points = [
            _world_to_px(float(x), float(y), bounds, width, map_height)
            for x, y in trajectory
        ]
        if len(points) >= 2:
            draw.line(points, fill=_INK, width=4, joint="curve")
            draw.line(points, fill=(165, 243, 252), width=2, joint="curve")
        else:
            cx, cy = points[0]
            draw.ellipse(
                (cx - 2, cy - 2, cx + 2, cy + 2), fill=(165, 243, 252), outline=_INK
            )

    # Marker circles and viewpoint-to-hole arrows.
    marker_specs = []
    occupied: list = []
    for record in records:
        hole_px = None
        view_px = None
        if record["hole"] is not None:
            hole_px = _world_to_px(
                record["hole"][0],
                record["hole"][1],
                bounds,
                width,
                map_height,
            )
        if record["view"] is not None:
            view_px = _world_to_px(
                record["view"][0],
                record["view"][1],
                bounds,
                width,
                map_height,
            )
        accent = _layer_rgb(record["layer"])
        marker_specs.append(
            {
                "record": record,
                "hole_px": hole_px,
                "view_px": view_px,
                "accent": accent,
            }
        )
        if hole_px is not None:
            occupied.append(
                (
                    hole_px[0] - hole_radius - 3,
                    hole_px[1] - hole_radius - 3,
                    hole_px[0] + hole_radius + 3,
                    hole_px[1] + hole_radius + 3,
                )
            )
        if view_px is not None:
            occupied.append(
                (
                    view_px[0] - view_radius - 3,
                    view_px[1] - view_radius - 3,
                    view_px[0] + view_radius + 3,
                    view_px[1] + view_radius + 3,
                )
            )

        if hole_px is not None and view_px is not None:
            dx = hole_px[0] - view_px[0]
            dy = hole_px[1] - view_px[1]
            distance = math.hypot(dx, dy)
            if distance > hole_radius + view_radius + 9:
                ux, uy = dx / distance, dy / distance
                start = (
                    view_px[0] + ux * (view_radius + 2),
                    view_px[1] + uy * (view_radius + 2),
                )
                end = (
                    hole_px[0] - ux * (hole_radius + 3),
                    hole_px[1] - uy * (hole_radius + 3),
                )
                _draw_arrow(draw, start, end, _VIEWPOINT_CYAN, width=2, head=8)

    # Candidate hole rings and viewpoint dots.
    for spec in marker_specs:
        hole_px = spec["hole_px"]
        view_px = spec["view_px"]
        accent = spec["accent"]
        if hole_px is not None:
            draw.ellipse(
                (
                    hole_px[0] - hole_radius - 2,
                    hole_px[1] - hole_radius - 2,
                    hole_px[0] + hole_radius + 2,
                    hole_px[1] + hole_radius + 2,
                ),
                outline=_INK,
                width=4,
            )
            draw.ellipse(
                (
                    hole_px[0] - hole_radius,
                    hole_px[1] - hole_radius,
                    hole_px[0] + hole_radius,
                    hole_px[1] + hole_radius,
                ),
                outline=accent,
                width=2,
            )
        if view_px is not None:
            draw.ellipse(
                (
                    view_px[0] - view_radius - 2,
                    view_px[1] - view_radius - 2,
                    view_px[0] + view_radius + 2,
                    view_px[1] + view_radius + 2,
                ),
                fill=_INK,
            )
            draw.ellipse(
                (
                    view_px[0] - view_radius,
                    view_px[1] - view_radius,
                    view_px[0] + view_radius,
                    view_px[1] + view_radius,
                ),
                fill=_VIEWPOINT_CYAN,
            )

    # UAV marker and heading.  A missing yaw defaults to world +X (+E).
    uav_px = None
    if uav_xy is not None:
        uav_px = _world_to_px(uav_xy[0], uav_xy[1], bounds, width, map_height)
        yaw = float(uav_yaw) if uav_yaw is not None else 0.0
        uav_radius = max(4, min(8, hole_radius - 2))
        heading_len = max(14.0, float(uav_radius) * 3.0)
        end = (
            uav_px[0] + math.cos(yaw) * (uav_radius + heading_len),
            uav_px[1] - math.sin(yaw) * (uav_radius + heading_len),
        )
        _draw_arrow(draw, uav_px, end, _UAV_GREEN, width=3, head=9)
        draw.ellipse(
            (
                uav_px[0] - uav_radius - 2,
                uav_px[1] - uav_radius - 2,
                uav_px[0] + uav_radius + 2,
                uav_px[1] + uav_radius + 2,
            ),
            fill=_INK,
        )
        draw.ellipse(
            (
                uav_px[0] - uav_radius,
                uav_px[1] - uav_radius,
                uav_px[0] + uav_radius,
                uav_px[1] + uav_radius,
            ),
            fill=_UAV_GREEN,
        )
        occupied.append(
            (
                uav_px[0] - uav_radius - 3,
                uav_px[1] - uav_radius - 3,
                uav_px[0] + uav_radius + 3,
                uav_px[1] + uav_radius + 3,
            )
        )

    def _draw_rounded_rect(rect, radius, fill, outline, width=1):
        if hasattr(draw, "rounded_rectangle"):
            draw.rounded_rectangle(
                rect, radius=radius, fill=fill, outline=outline, width=width
            )
        else:
            draw.rectangle(rect, fill=fill, outline=outline, width=width)

    # Title overlay (top-left).
    if title and map_height >= 30 and width >= 50:
        title_text = str(title).strip()
        max_title_width = width - 24 - (118 if (width >= 120 and map_height >= 60) else 0)
        max_title_width = max(24, max_title_width)
        text_width, text_height = _text_size(draw, title_text, title_font)
        while text_width > max_title_width and len(title_text) > 4:
            title_text = title_text[:-2] + "..."
            text_width, text_height = _text_size(draw, title_text, title_font)
        title_rect = (
            8,
            8,
            8 + text_width + 12,
            8 + text_height + 8,
        )
        _draw_rounded_rect(
            title_rect, radius=3, fill=(12, 17, 23), outline=(71, 85, 105)
        )
        _draw_text(
            draw,
            title_rect[0] + 6,
            title_rect[1] + 4,
            title_text,
            title_font,
            (241, 245, 249),
        )
        occupied.append(title_rect)

    # Compact +X E / +Y N axis rose (top-right).
    if width >= 120 and map_height >= 60:
        box_width = min(108, width - 16)
        box_height = 48
        ax0 = width - 8 - box_width
        ay0 = 8
        if ay0 + box_height > map_height - 3:
            ay0 = max(2, map_height - box_height - 3)
        ax1 = ax0 + box_width
        ay1 = ay0 + box_height
        _draw_rounded_rect(
            (ax0, ay0, ax1, ay1),
            radius=4,
            fill=(13, 18, 24),
            outline=(71, 85, 105),
        )
        origin = (ax0 + 23.0, ay1 - 12.0)
        up_end = (origin[0], max(float(ay0 + 14), origin[1] - 18.0))
        right_end = (min(float(ax1 - 9), origin[0] + 24.0), origin[1])
        _draw_arrow(draw, origin, up_end, _AXIS_LIGHT, width=1, head=5)
        _draw_arrow(draw, origin, right_end, _AXIS_LIGHT, width=1, head=5)
        _draw_text(
            draw,
            ax0 + 30.0,
            ay0 + 4.0,
            "+Y N",
            axis_font,
            (226, 232, 240),
        )
        _draw_text(
            draw,
            ax0 + 50.0,
            origin[1] - 7.0,
            "+X E",
            axis_font,
            (226, 232, 240),
        )
        occupied.append((ax0, ay0, ax1, ay1))

    # Candidate label plates, with simple collision avoidance.
    label_specs = []
    for spec in marker_specs:
        record = spec["record"]
        anchor = spec["hole_px"] if spec["hole_px"] is not None else spec["view_px"]
        if anchor is None:
            continue
        text = record["label"]
        text_width, text_height = _text_size(draw, text, hole_font)
        plate_width = text_width + 10
        plate_height = text_height + 8
        anchor_radius = hole_radius if spec["hole_px"] is not None else view_radius
        rect = _choose_label_rect(
            anchor[0],
            anchor[1],
            plate_width,
            plate_height,
            anchor_radius,
            occupied,
            width,
            map_height,
        )
        occupied.append(rect)
        label_specs.append(
            {
                "text": text,
                "rect": rect,
                "anchor": anchor,
                "radius": anchor_radius,
                "accent": spec["accent"],
            }
        )

    # UAV label box, placed after candidate plates so it can avoid them.
    uav_label_rect = None
    if uav_px is not None:
        text_width, text_height = _text_size(draw, "UAV", small_bold)
        plate_width = text_width + 10
        plate_height = text_height + 8
        uav_radius = max(4, min(8, hole_radius - 2))
        uav_label_rect = _choose_label_rect(
            uav_px[0],
            uav_px[1],
            plate_width,
            plate_height,
            uav_radius,
            occupied,
            width,
            map_height,
        )
        occupied.append(uav_label_rect)

    # Leader lines first, then opaque label plates on top.
    for spec in label_specs:
        _draw_leader(
            draw,
            spec["anchor"][0],
            spec["anchor"][1],
            spec["radius"],
            spec["rect"],
            spec["accent"],
        )
    for spec in label_specs:
        x0, y0, x1, y1 = spec["rect"]
        _draw_rounded_rect(
            (x0, y0, x1, y1),
            radius=4,
            fill=(6, 9, 13),
            outline=spec["accent"],
            width=2,
        )
        _draw_text(
            draw,
            x0 + 5,
            y0 + 4,
            spec["text"],
            hole_font,
            (255, 255, 255),
        )

    if uav_px is not None and uav_label_rect is not None:
        x0, y0, x1, y1 = uav_label_rect
        _draw_rounded_rect(
            (x0, y0, x1, y1),
            radius=4,
            fill=(6, 9, 13),
            outline=_UAV_GREEN,
            width=2,
        )
        _draw_text(
            draw,
            x0 + 5,
            y0 + 4,
            "UAV",
            small_bold,
            (255, 255, 255),
        )

    # Compose the map above a fixed 44 px footer.
    total_height = map_height + _LEGEND_HEIGHT
    canvas = Image.new("RGB", (width, total_height), background)
    canvas.paste(map_image, (0, 0))
    _draw_legend(
        canvas,
        map_height,
        palette,
        meters_per_pixel_x,
        max_px,
    )

    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    png_bytes = buffer.getvalue()

    resolved_output: Optional[str] = None
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(png_bytes)
        resolved_output = str(output)

    meta: Dict[str, Any] = {
        "width": int(width),
        "height": int(total_height),
        "bounds_xy": (
            float(min_x),
            float(min_y),
            float(max_x),
            float(max_y),
        ),
        "meters_per_pixel": float(meters_per_pixel),
        "candidate_count": int(len(records)),
        "point_count": int(finite_xy.shape[0]),
        "rendered_point_count": int(inside_count),
        "map_size_px": (int(width), int(map_height)),
        "candidate_labels": [record["label"] for record in records],
        "candidate_layers": [record["layer"] for record in records],
        "empty": bool(inside_count == 0),
    }
    if resolved_output is not None:
        meta["output_path"] = resolved_output
    return png_bytes, meta


__all__ = ["hex_to_rgb", "load_semantic_palette", "render_som_topdown"]