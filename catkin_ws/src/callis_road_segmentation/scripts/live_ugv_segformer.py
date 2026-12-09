#!/usr/bin/env python3
"""ROS 1 online ground-view semantic segmentation for the Callis UGV.

The inference core in this module is deliberately ROS-free so that it can be
unit-tested and reused outside a ROS master.  ``rospy`` and the sensor message
classes are imported lazily inside :func:`main`.

Model loading is strictly offline: the HuggingFace processor and model are
always loaded with ``local_files_only=True``.  The model therefore has to be
present either in the HuggingFace cache or in the directory passed through
``--checkpoint``.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
DEFAULT_CLASSES_CONFIG = PACKAGE_ROOT / "config" / "semantic_classes_v1.json"
IGNORE_ID = 255
NUM_CITYSCAPES_CLASSES = 19


# Cityscapes train IDs:
# 0 road, 1 sidewalk, 2 building, 3 wall, 4 fence, 5 pole, 6 traffic light,
# 7 traffic sign, 8 vegetation, 9 terrain, 10 sky, 11 person, 12 rider,
# 13 car, 14 truck, 15 bus, 16 train, 17 motorcycle, 18 bicycle.
#
# Callis v1 IDs:
# 1 road, 2 building, 3 vegetation, 5 sidewalk, 6 terrain, 7 vehicle,
# 8 other, 255 ignore.
_DEFAULT_CITYSCAPES_TO_CALLIS = np.asarray(
    [
        1,    # 0 road
        5,    # 1 sidewalk
        2,    # 2 building
        2,    # 3 wall -> building
        8,    # 4 fence -> other
        8,    # 5 pole -> other
        8,    # 6 traffic light -> other
        8,    # 7 traffic sign -> other
        3,    # 8 vegetation
        6,    # 9 terrain
        255,  # 10 sky -> ignore
        8,    # 11 person -> other
        8,    # 12 rider -> other
        7,    # 13 car -> vehicle
        7,    # 14 truck -> vehicle
        7,    # 15 bus -> vehicle
        7,    # 16 train -> vehicle
        7,    # 17 motorcycle -> vehicle
        7,    # 18 bicycle -> vehicle
    ],
    dtype=np.uint8,
)

_CITYSCAPES_NAME_TO_INDEX: Dict[str, int] = {
    "road": 0,
    "sidewalk": 1,
    "building": 2,
    "wall": 3,
    "fence": 4,
    "pole": 5,
    "traffic light": 6,
    "traffic_light": 6,
    "trafficlight": 6,
    "traffic sign": 7,
    "traffic_sign": 7,
    "trafficsign": 7,
    "vegetation": 8,
    "terrain": 9,
    "sky": 10,
    "person": 11,
    "rider": 12,
    "car": 13,
    "truck": 14,
    "bus": 15,
    "train": 16,
    "motorcycle": 17,
    "bicycle": 18,
}

_CALLIS_NAME_TO_ID: Dict[str, int] = {
    "road": 1,
    "building": 2,
    "vegetation": 3,
    "sidewalk": 5,
    "terrain": 6,
    "vehicle": 7,
    "other": 8,
    "ignore": 255,
    "ignored": 255,
    "void": 255,
    "sky": 255,
    "background": 0,
    "unlabeled": 0,
    "unlabelled": 0,
}

_DEFAULT_CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (128, 64, 128),     # road
    2: (70, 70, 70),       # building
    3: (107, 142, 35),     # vegetation
    5: (244, 35, 232),     # sidewalk
    6: (152, 251, 152),    # terrain
    7: (0, 0, 142),        # vehicle
    8: (119, 11, 32),      # other
    255: (0, 0, 0),        # ignore (kept as original RGB in overlays)
}


# ---------------------------------------------------------------------------
# Configuration and colour helpers
# ---------------------------------------------------------------------------


def _is_integer_key(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, np.integer)):
        return True
    if isinstance(value, str):
        try:
            int(value.strip())
            return True
        except ValueError:
            return False
    return False


def _looks_like_color(value: Any) -> bool:
    if isinstance(value, str):
        text = value.strip()
        return text.startswith("#") or text.lower().startswith("rgb(")
    if isinstance(value, Mapping):
        keys = {str(key).lower() for key in value}
        return bool(keys & {"r", "g", "b", "red", "green", "blue"})
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) < 3:
            return False
        try:
            [float(item) for item in value[:3]]
            return True
        except (TypeError, ValueError):
            return False
    return False


def _coerce_color(value: Any) -> Optional[Tuple[int, int, int]]:
    """Convert common JSON colour representations to an RGB tuple."""
    if value is None:
        return None

    if isinstance(value, np.ndarray):
        value = value.tolist()

    text: Optional[str] = None
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("#"):
            digits = text[1:]
            if len(digits) == 3:
                digits = "".join(ch * 2 for ch in digits)
            if len(digits) == 6:
                try:
                    return tuple(int(digits[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
                except ValueError:
                    return None
            return None
        if text.lower().startswith("rgb(") and text.endswith(")"):
            text = text[4:-1]
        if "," in text:
            parts: Any = [part.strip() for part in text.split(",")]
        elif " " in text:
            parts = text.split()
        else:
            return None
        value = parts

    if isinstance(value, Mapping):
        lowered = {str(key).lower(): item for key, item in value.items()}
        try:
            return _coerce_color(
                [
                    lowered.get("r", lowered.get("red")),
                    lowered.get("g", lowered.get("green")),
                    lowered.get("b", lowered.get("blue")),
                ]
            )
        except (TypeError, ValueError):
            return None

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) < 3:
            return None
        raw = list(value[:3])
        if any(item is None for item in raw):
            return None
        try:
            numbers = [float(item) for item in raw]
        except (TypeError, ValueError):
            return None
        # Support normalized colours such as [0.5, 0.2, 0.1].
        if all(0.0 <= number <= 1.0 for number in numbers) and any(
            isinstance(item, float) for item in raw
        ):
            numbers = [number * 255.0 for number in numbers]
        return tuple(int(min(255.0, max(0.0, number)) + 0.5) for number in numbers)  # type: ignore[return-value]

    return None


def _iter_class_entries(classes: Any) -> Iterable[Dict[str, Any]]:
    """Yield normalized class dictionaries from several plausible JSON shapes."""
    if classes is None:
        return
    if isinstance(classes, np.ndarray):
        classes = classes.tolist()

    if isinstance(classes, Mapping):
        for key, value in classes.items():
            if isinstance(value, Mapping):
                entry = dict(value)
                if "id" not in entry and "class_id" not in entry:
                    if _is_integer_key(key):
                        entry["id"] = int(str(key))
                    elif "name" not in entry:
                        entry["name"] = str(key)
                yield entry
            elif _looks_like_color(value):
                if _is_integer_key(key):
                    yield {"id": int(str(key)), "color": value}
                else:
                    yield {"name": str(key), "color": value}
            elif isinstance(value, str):
                if _is_integer_key(key):
                    yield {"id": int(str(key)), "name": value}
                else:
                    yield {"name": str(key), "color": value}
            elif value is None:
                if _is_integer_key(key):
                    yield {"id": int(str(key))}
        return

    if isinstance(classes, Sequence) and not isinstance(classes, (str, bytes, bytearray)):
        for index, value in enumerate(classes):
            if isinstance(value, Mapping):
                entry = dict(value)
                if "id" not in entry and "class_id" not in entry:
                    entry["id"] = index
                yield entry
            elif _looks_like_color(value):
                yield {"id": index, "color": value}
            elif isinstance(value, str):
                yield {"id": index, "name": value}


def _coerce_callis_id(value: Any, name_to_id: Optional[Mapping[str, int]] = None) -> int:
    """Coerce a mapping value to a Callis v1 class ID."""
    if value is None:
        return IGNORE_ID

    if isinstance(value, bool):
        raise ValueError(f"Invalid boolean class ID: {value!r}")

    if isinstance(value, (int, np.integer)):
        result = int(value)
    elif isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"Non-integral class ID: {value!r}")
        result = int(value)
    elif isinstance(value, str):
        text = value.strip()
        try:
            result = int(text)
        except ValueError:
            names = dict(_CALLIS_NAME_TO_ID)
            if name_to_id:
                names.update({str(key).lower(): int(item) for key, item in name_to_id.items()})
            key = text.lower().replace("-", " ")
            if key in names:
                result = int(names[key])
            elif key.replace("_", " ") in names:
                result = int(names[key.replace("_", " ")])
            else:
                raise ValueError(f"Unknown Callis class name: {value!r}")
    elif isinstance(value, Mapping):
        for key in ("id", "class_id", "target_id", "value"):
            if key in value:
                return _coerce_callis_id(value[key], name_to_id)
        for key in ("name", "class", "label", "target"):
            if key in value:
                return _coerce_callis_id(value[key], name_to_id)
        raise ValueError(f"Class mapping entry has no ID/name: {value!r}")
    else:
        raise ValueError(f"Unsupported class ID value: {value!r}")

    if not 0 <= result <= 255:
        raise ValueError(f"Class ID out of uint8 range: {result}")
    return result


def _coerce_cityscapes_index(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Invalid Cityscapes class key: {value!r}")
    if isinstance(value, (int, np.integer)):
        index = int(value)
    elif isinstance(value, str):
        text = value.strip()
        try:
            index = int(text)
        except ValueError:
            key = text.lower().replace("-", " ")
            if key not in _CITYSCAPES_NAME_TO_INDEX:
                key = key.replace("_", " ")
            if key not in _CITYSCAPES_NAME_TO_INDEX:
                raise ValueError(f"Unknown Cityscapes class name: {value!r}")
            index = _CITYSCAPES_NAME_TO_INDEX[key]
    else:
        raise ValueError(f"Unsupported Cityscapes class key: {value!r}")

    if not 0 <= index < NUM_CITYSCAPES_CLASSES:
        raise ValueError(f"Cityscapes class index out of range: {index}")
    return index


def build_cityscapes_lut(
    mapping: Optional[Any] = None,
    *,
    name_to_id: Optional[Mapping[str, int]] = None,
) -> np.ndarray:
    """Build the Cityscapes-19 -> Callis-v1 lookup table.

    ``mapping`` may be a length-19 sequence, or a mapping keyed by Cityscapes
    ID/name.  Missing mapping rows fall back to the built-in Callis mapping.
    Sky (Cityscapes ID 10) is always forced to ignore (255) so it can never
    leak into road/building probabilities.
    """
    lut = _DEFAULT_CITYSCAPES_TO_CALLIS.copy()

    if isinstance(mapping, np.ndarray):
        mapping = mapping.tolist()

    if mapping is not None:
        if isinstance(mapping, Mapping):
            # Support both:
            #  (a) Callis schema: {"road": [0], "building": [2, 3], "ignore": [10, 255]}
            #  (b) Direct mapping: {0: 1, "sky": 255}
            is_inverted = any(
                isinstance(v, (list, tuple)) for v in mapping.values()
            )
            if is_inverted:
                for callis_key, cs_list in mapping.items():
                    if not isinstance(cs_list, (list, tuple)):
                        continue
                    target_id = _coerce_callis_id(callis_key, name_to_id)
                    for cs_item in cs_list:
                        try:
                            cs_idx = _coerce_cityscapes_index(cs_item)
                        except ValueError:
                            # Skip sentinel entries like 19 or 255 outside 0..18.
                            continue
                        lut[cs_idx] = target_id
            else:
                for key, value in mapping.items():
                    index = _coerce_cityscapes_index(key)
                    lut[index] = _coerce_callis_id(value, name_to_id)
        elif isinstance(mapping, Sequence) and not isinstance(
            mapping, (str, bytes, bytearray)
        ):
            if len(mapping) != NUM_CITYSCAPES_CLASSES:
                raise ValueError(
                    "A Cityscapes mapping sequence must have exactly 19 entries, "
                    f"got {len(mapping)}"
                )
            for index, value in enumerate(mapping):
                lut[index] = _coerce_callis_id(value, name_to_id)
        else:
            raise TypeError(f"Unsupported mapping type: {type(mapping)!r}")

    # The ignore guarantee is intentional: sky is a candidate target class
    # during aggregation, but it must resolve to 255, never to building/road.
    lut[10] = IGNORE_ID
    return np.asarray(lut, dtype=np.uint8)


def build_palette(classes: Optional[Any] = None, *, size: int = 256) -> np.ndarray:
    """Build a ``(size, 3)`` uint8 Callis colour palette.

    ``classes`` accepts either a list of class dictionaries or a mapping.  If
    omitted, the built-in Callis v1 colours are returned.
    """
    if size <= 0:
        raise ValueError("Palette size must be positive")

    palette = np.zeros((size, 3), dtype=np.uint8)
    for class_id, color in _DEFAULT_CLASS_COLORS.items():
        if 0 <= class_id < size:
            palette[class_id] = color

    if classes is None:
        return palette

    entries = list(_iter_class_entries(classes))

    names = dict(_CALLIS_NAME_TO_ID)
    for entry in entries:
        class_id = entry.get("id", entry.get("class_id"))
        name = entry.get("name", entry.get("class", entry.get("label")))
        if class_id is not None and name:
            try:
                names[str(name).strip().lower()] = _coerce_callis_id(class_id, names)
            except ValueError:
                continue

    for entry in entries:
        class_id = entry.get("id", entry.get("class_id"))
        name = entry.get("name", entry.get("class", entry.get("label")))
        if class_id is None and name is not None:
            key = str(name).strip().lower()
            class_id = names.get(key)
        if class_id is None:
            continue
        try:
            class_id = _coerce_callis_id(class_id, names)
        except ValueError:
            continue

        color = None
        for key in ("color", "colour", "rgb", "color_rgb", "palette"):
            if key in entry:
                color = _coerce_color(entry[key])
                if color is not None:
                    break
        if color is None:
            continue
        if 0 <= class_id < size:
            palette[class_id] = color

    return palette


def load_semantic_classes_config(path: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Read the Callis class mapping and palette from a JSON config file.

    Returns ``(cityscapes_lut, palette)``.
    """
    config_path = Path(path).expanduser()
    with config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Class config must contain a JSON object: {config_path}")

    classes_payload = payload.get(
        "classes",
        payload.get("class_definitions", payload.get("labels")),
    )
    if classes_payload is None and "palette" in payload:
        classes_payload = payload.get("palette")

    palette = build_palette(classes_payload)

    names = dict(_CALLIS_NAME_TO_ID)
    for entry in _iter_class_entries(classes_payload):
        class_id = entry.get("id", entry.get("class_id"))
        if class_id is None:
            continue
        for field in ("key", "name", "name_en", "class", "label"):
            name = entry.get(field)
            if name:
                try:
                    names[str(name).strip().lower()] = _coerce_callis_id(class_id, names)
                except ValueError:
                    continue

    mapping_payload = payload.get(
        "segformer_cityscapes_mapping",
        payload.get("cityscapes_mapping", payload.get("segformer_mapping")),
    )
    lut = build_cityscapes_lut(mapping_payload, name_to_id=names)
    return lut, palette


# ---------------------------------------------------------------------------
# ROS-image decoding (duck-typed, no ROS imports)
# ---------------------------------------------------------------------------


def _message_data_to_array(data: Any) -> np.ndarray:
    if isinstance(data, np.ndarray):
        return np.asarray(data, dtype=np.uint8).reshape(-1)
    if isinstance(data, (bytes, bytearray, memoryview)):
        return np.frombuffer(data, dtype=np.uint8)
    return np.frombuffer(bytes(data), dtype=np.uint8)


def _decode_raw_image(message: Any) -> np.ndarray:
    height = int(message.height)
    width = int(message.width)
    encoding = str(message.encoding).lower()
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid raw image size: {height}x{width}")

    if encoding in ("rgb8", "bgr8"):
        channels = 3
    elif encoding in ("rgba8", "bgra8"):
        channels = 4
    elif encoding in ("mono8", "8uc1"):
        channels = 1
    else:
        raise ValueError(f"Unsupported raw image encoding: {message.encoding!r}")

    row_bytes = width * channels
    step = int(getattr(message, "step", 0) or row_bytes)
    if step < row_bytes:
        raise ValueError(
            f"Image step {step} is smaller than one row ({row_bytes} bytes)"
        )

    buffer = _message_data_to_array(message.data)
    required = (height - 1) * step + row_bytes
    if buffer.size < required:
        raise ValueError(
            f"Raw image buffer too small: {buffer.size} < {required} bytes"
        )

    rows = buffer[: height * step].reshape(height, step)
    pixels = rows[:, :row_bytes].reshape(height, width, channels)

    if encoding in ("rgb8", "rgba8"):
        rgb = pixels[..., :3]
    elif encoding in ("bgr8", "bgra8"):
        rgb = cv2.cvtColor(np.ascontiguousarray(pixels[..., :3]), cv2.COLOR_BGR2RGB)
    else:  # mono8
        rgb = cv2.cvtColor(np.ascontiguousarray(pixels[..., 0]), cv2.COLOR_GRAY2RGB)

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _decode_compressed_image(message: Any) -> np.ndarray:
    buffer = _message_data_to_array(message.data)
    if buffer.size == 0:
        raise ValueError("Compressed image message has no data")
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError(
            f"Failed to decode compressed image (format={getattr(message, 'format', None)!r})"
        )
    # cv2.imdecode returns BGR for colour images, matching ROS compressed
    # image convention.
    return np.ascontiguousarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def decode_ros_image(message: Any) -> np.ndarray:
    """Decode a ROS ``Image`` or ``CompressedImage``-like object to RGB uint8.

    The function is intentionally duck-typed so this module remains importable
    without ROS.  It returns an ``[H, W, 3]`` uint8 RGB array.
    """
    if message is None:
        raise ValueError("Cannot decode a None image message")

    if all(hasattr(message, attr) for attr in ("height", "width", "encoding")):
        return _decode_raw_image(message)

    if hasattr(message, "data"):
        return _decode_compressed_image(message)

    raise TypeError(f"Unsupported image message type: {type(message)!r}")


# ---------------------------------------------------------------------------
# Inference engine
# ---------------------------------------------------------------------------


def resolve_device(device: str) -> torch.device:
    requested = str(device).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return torch.device(requested)


class _SegformerOverlapPatchEmbeddings(nn.Module):
    def __init__(self, patch_size: int, stride: int, num_channels: int, hidden_size: int):
        super().__init__()
        self.proj = nn.Conv2d(
            num_channels, hidden_size,
            kernel_size=patch_size, stride=stride, padding=patch_size // 2,
        )
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        embeddings = self.proj(pixel_values)
        _, _, height, width = embeddings.shape
        embeddings = embeddings.flatten(2).transpose(1, 2)
        embeddings = self.layer_norm(embeddings)
        return embeddings, height, width


class _SegformerEfficientSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, sr_ratio: int):
        super().__init__()
        self.num_attention_heads = num_heads
        self.attention_head_size = hidden_size // num_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(hidden_size, hidden_size, kernel_size=sr_ratio, stride=sr_ratio)
            self.layer_norm = nn.LayerNorm(hidden_size)

    def _transpose_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        return x.view(*new_shape).permute(0, 2, 1, 3)

    def forward(self, hidden_states: torch.Tensor, height: int, width: int) -> torch.Tensor:
        query_layer = self._transpose_scores(self.query(hidden_states))
        if self.sr_ratio > 1:
            batch_size, _, channels = hidden_states.shape
            kv_in = hidden_states.permute(0, 2, 1).reshape(batch_size, channels, height, width)
            kv_in = self.sr(kv_in).reshape(batch_size, channels, -1).permute(0, 2, 1)
            kv_in = self.layer_norm(kv_in)
        else:
            kv_in = hidden_states
        key_layer = self._transpose_scores(self.key(kv_in))
        value_layer = self._transpose_scores(self.value(kv_in))
        scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) / (self.attention_head_size ** 0.5)
        probs = torch.softmax(scores, dim=-1)
        context = torch.matmul(probs, value_layer).permute(0, 2, 1, 3).contiguous()
        return context.view(context.size()[:-2] + (self.all_head_size,))


class _SegformerSelfOutput(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.dense(hidden_states)


class _SegformerAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, sr_ratio: int):
        super().__init__()
        self.self = _SegformerEfficientSelfAttention(hidden_size, num_heads, sr_ratio)
        self.output = _SegformerSelfOutput(hidden_size)

    def forward(self, hidden_states: torch.Tensor, height: int, width: int) -> torch.Tensor:
        return self.output(self.self(hidden_states, height, width))


class _SegformerDWConv(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, groups=dim)

    def forward(self, hidden_states: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch_size, _, num_channels = hidden_states.shape
        x = hidden_states.transpose(1, 2).view(batch_size, num_channels, height, width)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


class _SegformerMixFFN(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.dense1 = nn.Linear(in_features, hidden_features)
        self.dwconv = _SegformerDWConv(hidden_features)
        self.dense2 = nn.Linear(hidden_features, in_features)

    def forward(self, hidden_states: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = self.dense1(hidden_states)
        x = self.dwconv(x, height, width)
        x = F.gelu(x)
        return self.dense2(x)


class _SegformerLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, sr_ratio: int, mlp_ratio: int, ln_eps: float):
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(hidden_size, eps=ln_eps)
        self.attention = _SegformerAttention(hidden_size, num_heads, sr_ratio)
        self.layer_norm_2 = nn.LayerNorm(hidden_size, eps=ln_eps)
        self.mlp = _SegformerMixFFN(hidden_size, hidden_size * mlp_ratio)

    def forward(self, hidden_states: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = hidden_states + self.attention(self.layer_norm_1(hidden_states), height, width)
        return x + self.mlp(self.layer_norm_2(x), height, width)


class _SegformerEncoder(nn.Module):
    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__()
        hidden_sizes = list(cfg["hidden_sizes"])
        patch_sizes = list(cfg["patch_sizes"])
        strides = list(cfg["strides"])
        depths = list(cfg["depths"])
        num_heads = list(cfg["num_attention_heads"])
        sr_ratios = list(cfg["sr_ratios"])
        mlp_ratios = list(cfg["mlp_ratios"])
        ln_eps = float(cfg.get("layer_norm_eps", 1e-6))
        in_channels = [int(cfg.get("num_channels", 3))] + hidden_sizes[:-1]

        self.patch_embeddings = nn.ModuleList([
            _SegformerOverlapPatchEmbeddings(patch_sizes[i], strides[i], in_channels[i], hidden_sizes[i])
            for i in range(len(hidden_sizes))
        ])
        self.block = nn.ModuleList([
            nn.ModuleList([
                _SegformerLayer(hidden_sizes[i], num_heads[i], sr_ratios[i], mlp_ratios[i], ln_eps)
                for _ in range(depths[i])
            ])
            for i in range(len(hidden_sizes))
        ])
        self.layer_norm = nn.ModuleList([
            nn.LayerNorm(hidden_sizes[i], eps=ln_eps) for i in range(len(hidden_sizes))
        ])

    def forward(self, pixel_values: torch.Tensor) -> List[torch.Tensor]:
        all_hidden_states: List[torch.Tensor] = []
        hidden_states = pixel_values
        batch_size = pixel_values.shape[0]
        for embeddings, layers, norm in zip(self.patch_embeddings, self.block, self.layer_norm):
            hidden_states, height, width = embeddings(hidden_states)
            for layer in layers:
                hidden_states = layer(hidden_states, height, width)
            hidden_states = norm(hidden_states)
            hidden_states = hidden_states.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2).contiguous()
            all_hidden_states.append(hidden_states)
        return all_hidden_states


class _SegformerBackboneWrapper(nn.Module):
    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__()
        self.encoder = _SegformerEncoder(cfg)


class _SegformerMLP(nn.Module):
    def __init__(self, input_dim: int, decoder_hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, decoder_hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states.flatten(2).transpose(1, 2))


class _SegformerDecodeHead(nn.Module):
    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__()
        hidden_sizes = list(cfg["hidden_sizes"])
        decoder_hidden_size = int(cfg["decoder_hidden_size"])
        num_labels = len(cfg.get("id2label", {})) or NUM_CITYSCAPES_CLASSES
        self.linear_c = nn.ModuleList([_SegformerMLP(dim, decoder_hidden_size) for dim in hidden_sizes])
        self.linear_fuse = nn.Conv2d(decoder_hidden_size * len(hidden_sizes), decoder_hidden_size, kernel_size=1, bias=False)
        self.batch_norm = nn.BatchNorm2d(decoder_hidden_size)
        self.classifier = nn.Conv2d(decoder_hidden_size, num_labels, kernel_size=1)

    def forward(self, encoder_hidden_states: List[torch.Tensor]) -> torch.Tensor:
        batch_size = encoder_hidden_states[-1].shape[0]
        target_size = encoder_hidden_states[0].shape[2:]
        projected = []
        for feat, mlp in zip(encoder_hidden_states, self.linear_c):
            h, w = feat.shape[2], feat.shape[3]
            y = mlp(feat).permute(0, 2, 1).reshape(batch_size, -1, h, w)
            if (h, w) != target_size:
                y = F.interpolate(y, size=target_size, mode="bilinear", align_corners=False)
            projected.append(y)
        fused = F.relu(self.batch_norm(self.linear_fuse(torch.cat(projected[::-1], dim=1))))
        return self.classifier(fused)


class _PureTorchSegformerOutput:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class _PureTorchSegformer(nn.Module):
    """Exact HuggingFace SegFormer architecture in pure PyTorch (zero transformers dependency)."""

    def __init__(self, cfg: Mapping[str, Any]):
        super().__init__()
        self.segformer = _SegformerBackboneWrapper(cfg)
        self.decode_head = _SegformerDecodeHead(cfg)

    def forward(self, pixel_values: torch.Tensor) -> _PureTorchSegformerOutput:
        feats = self.segformer.encoder(pixel_values)
        return _PureTorchSegformerOutput(self.decode_head(feats))


class _LocalImageProcessor:
    """Minimal ImageNet-normalized processor matching SegformerImageProcessor(do_resize=False)."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]):
        self.do_resize = False
        self._mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self._std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)

    def __call__(self, images: np.ndarray, return_tensors: str = "pt") -> Dict[str, torch.Tensor]:
        arr = np.asarray(images, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        normed = (chw - self._mean) / self._std
        return {"pixel_values": torch.from_numpy(np.ascontiguousarray(normed)).unsqueeze(0)}


def _resolve_local_hf_snapshot(source: str) -> Path:
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    cache_name = "models--" + source.replace("/", "--")
    hub_root = Path.home() / ".cache" / "huggingface" / "hub" / cache_name / "snapshots"
    if hub_root.is_dir():
        snapshots = sorted([p for p in hub_root.iterdir() if p.is_dir()])
        for snap in reversed(snapshots):
            if (snap / "config.json").is_file() and (snap / "pytorch_model.bin").is_file():
                return snap
    raise FileNotFoundError(
        f"Local SegFormer snapshot not found for '{source}' under {hub_root}"
    )


def _load_segformer_offline(source: str) -> Tuple[Any, Any]:
    """Load SegFormer offline, using transformers when installed or pure-PyTorch fallback."""
    try:
        from transformers import (  # type: ignore
            SegformerForSemanticSegmentation,
            SegformerImageProcessor,
        )

        processor = SegformerImageProcessor.from_pretrained(
            source,
            local_files_only=True,
            do_reduce_labels=False,
        )
        model = SegformerForSemanticSegmentation.from_pretrained(
            source,
            local_files_only=True,
        )
        processor.do_resize = False
        return model, processor
    except ImportError:
        snap = _resolve_local_hf_snapshot(source)
        cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        preproc_path = snap / "preprocessor_config.json"
        if preproc_path.is_file():
            preproc = json.loads(preproc_path.read_text(encoding="utf-8"))
        else:
            preproc = {}
        mean = preproc.get("image_mean", [0.485, 0.456, 0.406])
        std = preproc.get("image_std", [0.229, 0.224, 0.225])
        model = _PureTorchSegformer(cfg)
        state = torch.load(snap / "pytorch_model.bin", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        return model, _LocalImageProcessor(mean=mean, std=std)


def suppress_flat_dark_sky(
    rgb_array: np.ndarray,
    class_ids: np.ndarray,
    *,
    upper_frac: float = 0.55,
    max_grad: float = 12.0,
    max_sat: float = 20.0,
) -> np.ndarray:
    """Suppress flat low-texture, low-saturation dark Gazebo sky mislabeled as building.

    Only pixels in the upper sky region that are 4-connected to the top border
    of the image, have near-zero local gradient (after 5x5 denoising blur) and
    near-zero color saturation, and were predicted as building/other (ID 2/8)
    are converted to ``IGNORE_ID`` (255).  Textured facades remain untouched.
    """
    h, w = class_ids.shape
    if h < 8 or w < 8:
        return class_ids
    max_row = max(1, int(round(h * upper_frac)))
    top_rgb = rgb_array[:max_row]
    sat = top_rgb.max(axis=2).astype(np.float32) - top_rgb.min(axis=2).astype(np.float32)
    gray = cv2.GaussianBlur(
        cv2.cvtColor(top_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (5, 5), 0
    )
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.blur(np.hypot(gx, gy), (5, 5))

    # Candidate sky-like pixels: already ignore/sky OR flat-gray mislabeled building/other
    flat_gray = (sat <= max_sat) & (grad <= max_grad)
    top_cls = class_ids[:max_row]
    sky_or_flat_bldg = (top_cls == IGNORE_ID) | (
        flat_gray & np.isin(top_cls, (2, 8))
    )
    if not np.any(sky_or_flat_bldg[0]):
        return class_ids

    num_labels, comp = cv2.connectedComponents(
        sky_or_flat_bldg.astype(np.uint8), connectivity=4
    )
    if num_labels <= 1:
        return class_ids
    top_border_labels = np.unique(comp[0])
    top_border_labels = top_border_labels[top_border_labels > 0]
    if top_border_labels.size == 0:
        return class_ids
    connected_sky = np.isin(comp, top_border_labels) & flat_gray & np.isin(top_cls, (2, 8))
    if not np.any(connected_sky):
        return class_ids
    out = class_ids.copy()
    out[:max_row][connected_sky] = IGNORE_ID
    return out


class SegFormerSegmentationEngine:
    """ROS-free SegFormer Cityscapes -> Callis v1 inference engine.

    Class probabilities are aggregated over target Callis IDs *before* the
    argmax.  In particular, Cityscapes ``building`` and ``wall`` probabilities
    are summed into Callis ``building``, and ``sky`` remains a separate ignore
    candidate (ID 255) so it cannot leak into building/road.
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        processor: Optional[Any] = None,
        *,
        device: str = "cpu",
        lut: Optional[Any] = None,
        palette: Optional[Any] = None,
        infer_height: int = 384,
        infer_width: int = 512,
    ) -> None:
        self._device = resolve_device(device)
        self.model = model
        self.processor = processor

        if infer_height <= 0 or infer_width <= 0:
            raise ValueError("Inference height/width must be positive")
        self.infer_height = int(infer_height)
        self.infer_width = int(infer_width)

        self.lut = build_cityscapes_lut(lut)
        if len(self.lut) != NUM_CITYSCAPES_CLASSES:
            raise ValueError("Cityscapes LUT must contain 19 entries")

        if palette is None:
            self.palette = build_palette()
        else:
            palette_array = np.asarray(palette)
            if palette_array.shape == (256, 3):
                self.palette = np.ascontiguousarray(palette_array, dtype=np.uint8)
            else:
                self.palette = build_palette(palette)

        target_ids = np.unique(self.lut)
        if target_ids.size == 0:
            raise ValueError("Cityscapes LUT contains no target classes")
        target_inverse = np.searchsorted(target_ids, self.lut)
        self._target_ids_np = np.asarray(target_ids, dtype=np.uint8)
        self._target_ids = torch.as_tensor(
            self._target_ids_np.astype(np.int64), dtype=torch.long, device=self._device
        )
        self._target_inverse = torch.as_tensor(
            target_inverse.astype(np.int64), dtype=torch.long, device=self._device
        )
        self._num_targets = int(target_ids.size)

        if model is not None:
            self.model = model.to(self._device)
            self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Optional[Any] = None,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        device: str = "auto",
        threads: int = 4,
        infer_height: int = 384,
        infer_width: int = 512,
        classes_config: Optional[Any] = None,
        lut: Optional[Any] = None,
        palette: Optional[Any] = None,
    ) -> "SegFormerSegmentationEngine":
        """Load a local checkpoint/HF cache snapshot with ``local_files_only``."""
        thread_count = max(1, int(threads))
        torch.set_num_threads(thread_count)

        if checkpoint is not None and str(checkpoint).strip():
            checkpoint_path = Path(checkpoint).expanduser()
            if not checkpoint_path.is_dir():
                raise FileNotFoundError(
                    f"--checkpoint must be an existing local directory: {checkpoint_path}"
                )
            source = str(checkpoint_path)
        else:
            source = str(model_id)

        model, processor = _load_segformer_offline(source)

        if lut is None or palette is None:
            if classes_config is None:
                classes_config = DEFAULT_CLASSES_CONFIG
            config_lut, config_palette = load_semantic_classes_config(classes_config)
            if lut is None:
                lut = config_lut
            if palette is None:
                palette = config_palette

        return cls(
            model=model,
            processor=processor,
            device=device,
            lut=lut,
            palette=palette,
            infer_height=infer_height,
            infer_width=infer_width,
        )

    def _logits_to_class_confidence(
        self, logits: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Aggregate 19 Cityscapes probabilities into Callis IDs/confidence."""
        if isinstance(logits, np.ndarray):
            logits = torch.from_numpy(logits)
        if not isinstance(logits, torch.Tensor):
            raise TypeError(f"logits must be a torch.Tensor or numpy array, got {type(logits)!r}")

        if logits.dim() == 3:
            logits = logits.unsqueeze(0)
        if logits.dim() != 4:
            raise ValueError(f"Expected logits [B, 19, H, W], got {tuple(logits.shape)}")
        if logits.shape[0] != 1:
            raise ValueError("Only batch size 1 is supported")
        if logits.shape[1] != NUM_CITYSCAPES_CLASSES:
            raise ValueError(
                f"Expected 19 Cityscapes logits, got {logits.shape[1]} channels"
            )

        logits = logits.to(device=self._device, dtype=torch.float32)
        with torch.inference_mode():
            probabilities = torch.softmax(logits, dim=1)
            batch, channels, height, width = probabilities.shape

            # Scatter-add the 19 Cityscapes probabilities into the compact
            # target-class dimension.  Building + wall are therefore summed
            # before argmax, as are car/truck/bus/train/motorcycle/bicycle.
            aggregated = probabilities.new_zeros(
                (batch, self._num_targets, height, width)
            )
            index = self._target_inverse.view(1, channels, 1, 1).expand(
                batch, channels, height, width
            )
            aggregated.scatter_add_(1, index, probabilities)

            confidence, best = aggregated.max(dim=1)
            class_ids = self._target_ids[best]

            confidence_u8 = torch.round(confidence.clamp(0.0, 1.0) * 255.0).to(
                torch.uint8
            )
            class_ids_u8 = class_ids.to(torch.uint8)

        return (
            class_ids_u8.squeeze(0).cpu().numpy(),
            confidence_u8.squeeze(0).cpu().numpy(),
        )

    def render_overlay(self, rgb: Any, class_ids: Any) -> np.ndarray:
        """Render a 50/50 RGB/palette blend, preserving ignore pixels."""
        rgb_array = np.asarray(rgb, dtype=np.uint8)
        id_array = np.asarray(class_ids, dtype=np.uint8)
        if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
            raise ValueError(f"rgb must have shape [H, W, 3], got {rgb_array.shape}")
        if id_array.shape != rgb_array.shape[:2]:
            raise ValueError(
                f"class_ids shape {id_array.shape} does not match rgb {rgb_array.shape[:2]}"
            )

        palette_rgb = self.palette[id_array]
        blended = np.rint(
            0.5 * rgb_array.astype(np.float32) + 0.5 * palette_rgb.astype(np.float32)
        ).astype(np.uint8)
        blended[id_array == IGNORE_ID] = rgb_array[id_array == IGNORE_ID]
        return np.ascontiguousarray(blended, dtype=np.uint8)

    def segment(self, rgb: Any) -> Dict[str, Any]:
        """Run one RGB frame through SegFormer and return Callis outputs."""
        if self.model is None or self.processor is None:
            raise RuntimeError("SegFormer model/processor are not loaded")

        rgb_array = np.asarray(rgb)
        if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
            raise ValueError(f"Expected RGB image [H, W, 3], got {rgb_array.shape}")
        if rgb_array.dtype != np.uint8:
            rgb_array = np.clip(rgb_array, 0, 255).astype(np.uint8)
        rgb_array = np.ascontiguousarray(rgb_array)
        original_height, original_width = rgb_array.shape[:2]
        if original_height == 0 or original_width == 0:
            raise ValueError("Empty input image")

        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        started_at = time.perf_counter()

        if (original_height, original_width) != (self.infer_height, self.infer_width):
            resized = cv2.resize(
                rgb_array,
                (self.infer_width, self.infer_height),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            resized = rgb_array

        processed = self.processor(images=resized, return_tensors="pt")
        pixel_values = processed["pixel_values"].to(self._device)

        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self._device.type == "cuda"
            else nullcontext()
        )
        with torch.inference_mode(), autocast_context:
            outputs = self.model(pixel_values=pixel_values)
            logits = outputs.logits
            logits = F.interpolate(
                logits.float(),
                size=(original_height, original_width),
                mode="bilinear",
                align_corners=False,
            )
            class_ids, confidence = self._logits_to_class_confidence(logits)

        if getattr(self, "sky_guard", True):
            class_ids = suppress_flat_dark_sky(rgb_array, class_ids)

        overlay = self.render_overlay(rgb_array, class_ids)

        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        latency_ms = (time.perf_counter() - started_at) * 1000.0

        return {
            "class_ids": class_ids.astype(np.uint8, copy=False),
            "confidence": confidence.astype(np.uint8, copy=False),
            "overlay": overlay,
            "latency_ms": float(latency_ms),
        }


# ---------------------------------------------------------------------------
# ROS 1 node helpers (no ROS imports at module import time)
# ---------------------------------------------------------------------------


class LatestFrameMailbox:
    """Single-slot mailbox that always keeps only the newest frame."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._slot: Optional[Any] = None
        self._closed = False

    def put(self, frame: Any) -> None:
        with self._condition:
            if self._closed:
                return
            self._slot = frame
            self._condition.notify()

    def get(self, timeout: Optional[float] = None) -> Optional[Any]:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._condition:
            while self._slot is None and not self._closed:
                if deadline is None:
                    self._condition.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._condition.wait(remaining)
            if self._slot is None:
                return None
            frame = self._slot
            self._slot = None
            return frame

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._slot = None
            self._condition.notify_all()


def _topic_looks_compressed(topic: str) -> bool:
    normalized = str(topic).strip().rstrip("/").lower()
    return normalized.endswith("/compressed") or normalized.endswith("compressed")


def _normalize_output_ns(namespace: str) -> str:
    normalized = str(namespace).strip()
    if not normalized:
        return ""
    return "/" + normalized.strip("/")


def _make_image_message(image_class: Any, array: Any, encoding: str, header: Any) -> Any:
    contiguous = np.ascontiguousarray(array, dtype=np.uint8)
    if contiguous.dtype != np.uint8:
        raise ValueError("Image message data must be uint8")
    if encoding == "mono8":
        if contiguous.ndim != 2:
            raise ValueError(f"mono8 image must be 2-D, got {contiguous.shape}")
    elif encoding in ("rgb8", "bgr8"):
        if contiguous.ndim != 3 or contiguous.shape[2] != 3:
            raise ValueError(f"{encoding} image must be [H, W, 3], got {contiguous.shape}")
    else:
        raise ValueError(f"Unsupported output encoding: {encoding}")

    message = image_class()
    message.header = copy.deepcopy(header)
    message.height = int(contiguous.shape[0])
    message.width = int(contiguous.shape[1])
    message.encoding = encoding
    message.is_bigendian = 0
    message.step = int(contiguous.shape[1] * contiguous.shape[2]) if contiguous.ndim == 3 else int(contiguous.shape[1])
    message.data = contiguous.tobytes()
    return message


def _touch_ready_file(path: Optional[str]) -> None:
    if not path:
        return
    ready_path = Path(path).expanduser()
    ready_path.parent.mkdir(parents=True, exist_ok=True)
    ready_path.touch()


def _remove_stale_ready_file(path: Optional[str]) -> None:
    if not path:
        return
    ready_path = Path(path).expanduser()
    try:
        if ready_path.exists():
            ready_path.unlink()
    except OSError:
        pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ROS 1 online SegFormer Cityscapes segmentation for the Callis UGV"
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="HuggingFace model ID resolved strictly from the local cache",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Local checkpoint directory (overrides --model-id)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device (default: auto)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Torch CPU thread count (default: 4)",
    )
    parser.add_argument(
        "--infer-height",
        type=int,
        default=384,
        help="SegFormer input height (default: 384)",
    )
    parser.add_argument(
        "--infer-width",
        type=int,
        default=512,
        help="SegFormer input width (default: 512)",
    )
    parser.add_argument(
        "--max-rate-hz",
        type=float,
        default=5.0,
        help="Maximum processing/publish rate in Hz (default: 5.0)",
    )
    parser.add_argument(
        "--camera-topic",
        default="/ugv/rgb/image_raw/compressed",
        help="Camera topic; compressed vs raw is auto-detected from the name",
    )
    parser.add_argument(
        "--raw-camera-topic",
        default=None,
        help="Optional sensor_msgs/Image fallback topic",
    )
    parser.add_argument(
        "--output-ns",
        default="/ugv/semantic_segmentation",
        help="Namespace for class_id/confidence/overlay topics",
    )
    overlay_group = parser.add_mutually_exclusive_group()
    overlay_group.add_argument(
        "--publish-overlay",
        dest="publish_overlay",
        action="store_true",
        help="Publish the colour overlay (default)",
    )
    overlay_group.add_argument(
        "--no-publish-overlay",
        dest="publish_overlay",
        action="store_false",
        help="Do not publish the colour overlay",
    )
    parser.set_defaults(publish_overlay=True)
    parser.add_argument(
        "--classes-config",
        default=str(DEFAULT_CLASSES_CONFIG),
        help="Path to semantic_classes_v1.json",
    )
    parser.add_argument(
        "--ready-file",
        default=None,
        help="File touched after the first published frame",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the ROS 1 node.  ROS imports live only inside this function."""
    parser = build_arg_parser()
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    if any(arg in ("-h", "--help") for arg in raw_argv):
        parser.parse_args(raw_argv)

    try:
        import rospy  # type: ignore
        from sensor_msgs.msg import CompressedImage, Image  # type: ignore
    except ImportError as exc:  # pragma: no cover - only in non-ROS environments
        raise SystemExit(
            "ROS 1 Python packages are required to run this node: " + str(exc)
        )

    args = parser.parse_args(rospy.myargv()[1:] if argv is None else list(argv))
    if args.max_rate_hz <= 0.0:
        raise SystemExit("--max-rate-hz must be greater than zero")
    if args.infer_height <= 0 or args.infer_width <= 0:
        raise SystemExit("--infer-height and --infer-width must be positive")

    _remove_stale_ready_file(args.ready_file)

    classes_config = Path(args.classes_config).expanduser()
    if not classes_config.is_file():
        raise SystemExit(f"Classes config not found: {classes_config}")
    lut, palette = load_semantic_classes_config(classes_config)

    rospy.init_node("live_ugv_segformer", anonymous=False)
    rospy.loginfo(
        "Loading SegFormer offline from %s (device=%s, input=%dx%d)",
        args.checkpoint or args.model_id,
        args.device,
        args.infer_width,
        args.infer_height,
    )
    engine = SegFormerSegmentationEngine.from_checkpoint(
        checkpoint=args.checkpoint,
        model_id=args.model_id,
        device=args.device,
        threads=args.threads,
        infer_height=args.infer_height,
        infer_width=args.infer_width,
        lut=lut,
        palette=palette,
    )
    rospy.loginfo("SegFormer ready on %s", engine._device)

    mailbox = LatestFrameMailbox()
    rospy.on_shutdown(mailbox.close)

    output_ns = _normalize_output_ns(args.output_ns)
    class_pub = rospy.Publisher(
        f"{output_ns}/class_id", Image, queue_size=1
    )
    confidence_pub = rospy.Publisher(
        f"{output_ns}/confidence", Image, queue_size=1
    )
    overlay_pub = (
        rospy.Publisher(f"{output_ns}/overlay", Image, queue_size=1)
        if args.publish_overlay
        else None
    )

    primary_is_compressed = _topic_looks_compressed(args.camera_topic)
    last_compressed_at = 0.0

    def compressed_callback(message: Any) -> None:
        nonlocal last_compressed_at
        last_compressed_at = time.monotonic()
        mailbox.put(message)

    def raw_callback(message: Any) -> None:
        # If a compressed primary is configured and healthy, prefer it.  The
        # raw topic is a fallback, not a second full-rate source.
        if primary_is_compressed and (time.monotonic() - last_compressed_at) < 1.0:
            return
        mailbox.put(message)

    if primary_is_compressed:
        rospy.Subscriber(
            args.camera_topic,
            CompressedImage,
            compressed_callback,
            queue_size=1,
            buff_size=2 ** 24,
        )
        rospy.loginfo("Subscribed CompressedImage: %s", args.camera_topic)
    else:
        rospy.Subscriber(
            args.camera_topic,
            Image,
            raw_callback,
            queue_size=1,
            buff_size=2 ** 24,
        )
        rospy.loginfo("Subscribed Image: %s", args.camera_topic)

    if args.raw_camera_topic and args.raw_camera_topic != args.camera_topic:
        rospy.Subscriber(
            args.raw_camera_topic,
            Image,
            raw_callback,
            queue_size=1,
            buff_size=2 ** 24,
        )
        rospy.loginfo("Subscribed raw fallback Image: %s", args.raw_camera_topic)

    rospy.loginfo(
        "Publishing %s/{class_id,confidence%s}",
        output_ns,
        ",overlay" if args.publish_overlay else "",
    )

    period_s = 1.0 / float(args.max_rate_hz)
    ready_touched = False
    frames_published = 0
    last_log = time.monotonic()

    try:
        while not rospy.is_shutdown():
            cycle_started = time.monotonic()
            frame = mailbox.get(timeout=0.5)
            if frame is None:
                continue

            try:
                rgb = decode_ros_image(frame)
                result = engine.segment(rgb)
            except Exception as exc:  # keep the node alive on malformed frames
                rospy.logwarn_throttle(5.0, "Skipping frame: %s", exc)
                continue

            header = frame.header
            class_pub.publish(
                _make_image_message(Image, result["class_ids"], "mono8", header)
            )
            confidence_pub.publish(
                _make_image_message(Image, result["confidence"], "mono8", header)
            )
            if overlay_pub is not None:
                overlay_pub.publish(
                    _make_image_message(Image, result["overlay"], "rgb8", header)
                )

            frames_published += 1
            if not ready_touched and args.ready_file:
                _touch_ready_file(args.ready_file)
                ready_touched = True
                rospy.loginfo("First frame published; ready file touched")

            now = time.monotonic()
            if now - last_log >= 10.0:
                rospy.loginfo(
                    "Published %d frames (last inference %.1f ms)",
                    frames_published,
                    result["latency_ms"],
                )
                last_log = now

            remaining = period_s - (time.monotonic() - cycle_started)
            if remaining > 0.0:
                time.sleep(min(remaining, 0.5))
    except rospy.ROSInterruptException:
        pass
    finally:
        mailbox.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())