#!/usr/bin/env python3
"""Open-vocabulary ConvNeXt-FPN inference, export, and free-text query verification.

This is the deployment-side companion of ``open_vocab_convnext_fpn.py``.  It runs a
(frozen) OpenCLIP ConvNeXt trunk plus the trained FPN decoder -- or the raw
zero-shot decoder -- over every frame of a ``frames_manifest.json`` and produces
artefacts that the C++ 3D semantic fusion node understands:

    <out>/
        class_id/class_id_00000.png     mono8 semantic class ids (DEFAULT_CALLIS_OPEN_PROMPTS)
        confidence/conf_00000.png       mono8 confidence 0..255
        overlay/overlay_00000.png       colour overlay (every N frames)
        features/feat_00000.npy         float16 (640, 32, 32), L2-normalised along dim 0
        manifest.json                   host paths (repo root preserved)
        manifest_container.json         same schema, host root rewritten to /workspace
        open_vocab_query_gallery.png    zero-shot free-text heatmap verification grid
        inference_report.json           latency / 10 Hz status / optional exact mIoU

The feature maps are the key output for open-vocabulary 3D region fusion: because
the decoder keeps the native CLIP embedding manifold, *arbitrary* free-text
queries can be scored against ``features/feat_*.npy`` without retraining a head.

Example (trained decoder)::

    python3 infer_open_vocab_convnext.py \
        --frames-manifest artifacts/.../frames_manifest.json \
        --classes .../config/semantic_classes_v1.json \
        --out artifacts/.../open_vocab_infer \
        --checkpoint artifacts/models/open_vocab_convnext_fpn.pt \
        --gt-manifest artifacts/.../frames_manifest_val.json \
        --input-size 512 --out-size 1024 --save-features

Example (zero-shot, no checkpoint)::

    python3 infer_open_vocab_convnext.py \
        --frames-manifest ... --classes ... --out ... --out-size 1024
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import torch  # noqa: E402  (imported after sys.path handling for clarity)

from open_vocab_convnext_fpn import (  # noqa: E402
    DEFAULT_CALLIS_OPEN_PROMPTS,
    OpenVocabAerialSegmenter,
)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

DEFAULT_QUERIES: Tuple[str, ...] = (
    "red gas station canopy",
    "parked white car or truck",
    "asphalt road intersection",
    "dense green trees",
    "ocean coastline water",
)

FEATURE_GRID: Tuple[int, int] = (32, 32)

# Cityscapes-style fallback colours for the built-in Callis prompts.
FALLBACK_COLORS: Dict[int, Tuple[int, int, int]] = {
    1: (128, 64, 128),
    2: (70, 70, 70),
    3: (107, 142, 35),
    5: (244, 35, 232),
    6: (152, 251, 152),
    7: (0, 0, 142),
    8: (255, 255, 255),
}

IMAGE_KEYS = ("image_path", "rgb_path", "image", "path", "file", "filepath", "rgb")
STAMP_KEYS = ("stamp_s", "timestamp_s", "stamp", "timestamp", "time_s", "time")
GT_KEYS = (
    "gt_path",
    "mask_path",
    "label_path",
    "gt_class_id_path",
    "semantic_path",
    "gt",
)

_VIRIDIS = np.asarray(
    [
        (68, 1, 84),
        (72, 40, 120),
        (62, 74, 137),
        (49, 104, 142),
        (38, 130, 142),
        (31, 158, 137),
        (53, 183, 121),
        (109, 205, 89),
        (180, 222, 44),
        (253, 231, 37),
    ],
    dtype=np.float32,
)

GALLERY_CELL = 208
_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
_BICUBIC = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
_NEAREST = getattr(getattr(Image, "Resampling", Image), "NEAREST")


# --------------------------------------------------------------------------- #
# Small generic helpers
# --------------------------------------------------------------------------- #


def log(message: str) -> None:
    print(f"[open-vocab-infer] {message}", flush=True)


def _jsonable(value: Any) -> Any:
    """Recursively convert NumPy / Path / tuple objects to plain JSON types."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _first(mapping: Dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return default


def _extract_stamp(value: Any) -> Optional[float]:
    """Normalise seconds / ROS stamp dicts / ns, us, ms integers to seconds."""
    if value is None:
        return None
    if isinstance(value, dict):
        if "sec" in value or "secs" in value:
            sec = float(value.get("sec", value.get("secs", 0)) or 0.0)
            nsec = value.get("nanosec", value.get("nsec", value.get("nsecs", 0)))
            return sec + float(nsec or 0) * 1e-9
        for key in ("stamp_s", "timestamp_s", "time_s", "seconds"):
            if key in value:
                return _extract_stamp(value[key])
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        if val >= 1e16:
            return val * 1e-9
        if val >= 1e13:
            return val * 1e-6
        if val >= 1e11:
            return val * 1e-3
        return val
    if isinstance(value, str):
        try:
            return _extract_stamp(float(value))
        except ValueError:
            return None
    return None


def _stamp_from_name(raw: Any) -> Optional[float]:
    stem = Path(str(raw)).stem
    match = re.search(r"(\d+(?:\.\d+)?)\s*$", stem)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _swap_root(path: Path, src: Path, dst: Path) -> Optional[Path]:
    try:
        return dst / path.relative_to(src)
    except ValueError:
        return None


def resolve_input_path(
    raw: Any,
    manifest_dir: Path,
    host_root: Path,
    container_root: Path,
) -> Path:
    """Resolve manifest paths that may be host-absolute, container-absolute or relative."""
    path = Path(str(raw)).expanduser()
    candidates: List[Path] = []
    if path.is_absolute():
        candidates.append(path)
        for src, dst in ((container_root, host_root), (host_root, container_root)):
            swapped = _swap_root(path, src, dst)
            if swapped is not None:
                candidates.append(swapped)
    else:
        candidates.extend([manifest_dir / path, host_root / path, Path.cwd() / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def to_container_path(path: Any, host_root: str, container_root: str) -> str:
    """Rewrite a host path under ``host_root`` to the Docker mount under ``container_root``."""
    absolute = Path(os.path.abspath(str(path)))
    host_abs = Path(os.path.abspath(str(host_root)))
    try:
        rel = absolute.relative_to(host_abs)
    except ValueError:
        return absolute.as_posix()
    return (Path(container_root) / rel).as_posix()


def pick_device(requested: str) -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Manifest / palette loading
# --------------------------------------------------------------------------- #


def load_manifest(
    path: Path,
    host_root: Path,
    container_root: Path,
    require_image: bool = True,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Load a frames manifest tolerantly and resolve its paths."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    manifest_dir = path.resolve().parent

    camera_info: Optional[Dict[str, Any]] = None
    if isinstance(data, dict):
        camera_info = (
            data.get("camera_info")
            or data.get("camera")
            or data.get("camera_info_msg")
        )
        frames = data.get("frames")
        if frames is None:
            frames = data.get("images") or data.get("items") or data.get("data")
        if frames is None:
            raise ValueError(f"manifest {path} has no 'frames'/'images' list")
        if isinstance(frames, dict):
            converted: List[Dict[str, Any]] = []
            for key, value in frames.items():
                if isinstance(value, dict):
                    item = dict(value)
                    item.setdefault("frame_key", key)
                else:
                    item = {"image_path": value, "frame_key": key}
                converted.append(item)
            frames = converted
    elif isinstance(data, list):
        frames = data
    else:
        raise ValueError(f"unsupported manifest layout in {path}")

    records: List[Dict[str, Any]] = []
    for index, frame in enumerate(frames):
        if isinstance(frame, str):
            frame = {"image_path": frame}
        if not isinstance(frame, dict):
            raise ValueError(f"frame {index} in {path} is not an object")

        image_raw = _first(frame, IMAGE_KEYS)
        gt_raw = _first(frame, GT_KEYS)
        if image_raw is None and require_image:
            raise ValueError(f"frame {index} in {path} has no image path")

        stamp = _extract_stamp(_first(frame, STAMP_KEYS))
        if stamp is None:
            stamp = _extract_stamp(frame.get("frame_key"))
        if stamp is None:
            stamp = _stamp_from_name(image_raw if image_raw is not None else gt_raw)
        if stamp is None:
            stamp = float(index)

        records.append(
            {
                "index": index,
                "image_path": (
                    resolve_input_path(
                        image_raw, manifest_dir, host_root, container_root
                    )
                    if image_raw is not None
                    else None
                ),
                "gt_path": (
                    resolve_input_path(gt_raw, manifest_dir, host_root, container_root)
                    if gt_raw is not None
                    else None
                ),
                "stamp_s": float(stamp),
                "raw": frame,
            }
        )
    return records, camera_info


def build_gt_lookup(
    gt_records: List[Dict[str, Any]],
) -> Tuple[Dict[str, Path], Dict[int, Path]]:
    """Index GT masks by image stem / path and by frame index."""
    by_key: Dict[str, Path] = {}
    by_index: Dict[int, Path] = {}
    for record in gt_records:
        gt_path = record.get("gt_path")
        if gt_path is None:
            continue
        by_index[int(record["index"])] = gt_path
        keys = [gt_path.stem, gt_path.name]
        image_path = record.get("image_path")
        if image_path is not None:
            keys.extend([str(image_path), image_path.stem, image_path.name])
        for key in keys:
            by_key.setdefault(str(key).lower(), gt_path)
    return by_key, by_index


def _parse_color(value: Any) -> Optional[Tuple[int, int, int]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            return tuple(int(round(float(c))) for c in value[:3])  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    if isinstance(value, str):
        token = value.strip().lstrip("#")
        if len(token) == 6:
            try:
                return tuple(int(token[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
            except ValueError:
                return None
    if isinstance(value, dict):
        for key in ("rgb", "color", "colour", "value"):
            parsed = _parse_color(value.get(key))
            if parsed is not None:
                return parsed
    return None


def load_palette(path: Path) -> Dict[int, Dict[str, Any]]:
    """Read a class palette (semantic_classes_v1.json) with a Callis fallback."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("classes", "palette", "semantic_classes", "labels", "class_definitions"):
            if key in data:
                data = data[key]
                break

    entries: List[Any]
    if isinstance(data, dict):
        entries = []
        for key, value in data.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("id", key)
                entries.append(item)
            elif isinstance(value, (list, tuple)) and len(value) >= 3:
                entries.append({"id": key, "color": value})
            elif isinstance(value, str):
                entries.append({"id": key, "name": value})
    elif isinstance(data, list):
        entries = list(data)
    else:
        entries = []

    palette: Dict[int, Dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        class_id = _first(entry, ("id", "class_id", "label", "index", "value", "cls"))
        if class_id is None:
            continue
        try:
            class_id = int(class_id)
        except (TypeError, ValueError):
            continue
        default_name = DEFAULT_CALLIS_OPEN_PROMPTS.get(
            class_id, (f"class_{class_id}", [])
        )[0]
        name = str(
            _first(entry, ("name", "class_name", "label_name", "title"), default_name)
        )
        color = _parse_color(
            _first(entry, ("color", "colour", "rgb", "palette", "color_rgb"))
        )
        if color is None:
            color = FALLBACK_COLORS.get(class_id, (200, 200, 200))
        palette[class_id] = {"name": name, "color": color}

    for class_id, (name, _prompts) in DEFAULT_CALLIS_OPEN_PROMPTS.items():
        palette.setdefault(
            class_id,
            {"name": name, "color": FALLBACK_COLORS.get(class_id, (200, 200, 200))},
        )
    return palette


# --------------------------------------------------------------------------- #
# Camera info
# --------------------------------------------------------------------------- #


def _flatten_matrix(value: Any, expected: int) -> Optional[List[float]]:
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("data", value.get("values"))
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != expected:
        return None
    return [float(v) for v in array]


def build_camera_info(source: Any, out_size: int) -> Dict[str, Any]:
    """Build a ROS-style CameraInfo dict matching the exported 1024x1024 PNGs."""
    size = int(out_size)
    src: Dict[str, Any] = dict(source) if isinstance(source, dict) else {}

    width = src.get("width") or src.get("image_width")
    height = src.get("height") or src.get("image_height")
    try:
        width = float(width) if width else None
        height = float(height) if height else None
    except (TypeError, ValueError):
        width = height = None

    fx = fy = 0.8 * size
    cx = cy = (size - 1) * 0.5

    k = _flatten_matrix(
        src.get("K") or src.get("k") or src.get("camera_matrix"), 9
    )
    if k is not None:
        fx, cx = k[0], k[2]
        fy, cy = k[4], k[5]
        if width:
            scale_x = size / width
            fx *= scale_x
            cx *= scale_x
        if height:
            scale_y = size / height
            fy *= scale_y
            cy *= scale_y

    K = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    P = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]

    d = _flatten_matrix(src.get("D") or src.get("d"), 5)
    if d is None:
        d = _flatten_matrix(src.get("D") or src.get("d"), 4)
    if d is None:
        d = [0.0, 0.0, 0.0, 0.0, 0.0]

    r = _flatten_matrix(src.get("R") or src.get("r"), 9)
    if r is None:
        r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    header = src.get("header") if isinstance(src.get("header"), dict) else {}
    return {
        "width": size,
        "height": size,
        "distortion_model": str(src.get("distortion_model") or "plumb_bob"),
        "D": d,
        "K": K,
        "R": r,
        "P": P,
        "frame_id": str(
            src.get("frame_id")
            or header.get("frame_id")
            or "camera_optical_frame"
        ),
    }


# --------------------------------------------------------------------------- #
# Image / mask IO
# --------------------------------------------------------------------------- #


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def save_u8_png(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(array, dtype=np.uint8)).save(path)


def load_gt_ids(
    path: Path, out_size: int, palette: Dict[int, Dict[str, Any]]
) -> np.ndarray:
    """Load a class-id GT mask, supporting mono8, palette and colour-coded GT."""
    with Image.open(path) as image:
        if image.mode in ("L", "P", "I;16", "I"):
            array = np.asarray(image.convert("L"), dtype=np.uint8)
        else:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(
                rgb[..., 1], rgb[..., 2]
            ):
                array = rgb[..., 0].copy()
            else:
                array = _map_rgb_to_ids(rgb, palette)

    if array.shape != (int(out_size), int(out_size)):
        array = np.asarray(
            Image.fromarray(array).resize(
                (int(out_size), int(out_size)), _NEAREST
            ),
            dtype=np.uint8,
        )
    return array


def _map_rgb_to_ids(
    rgb: np.ndarray, palette: Dict[int, Dict[str, Any]]
) -> np.ndarray:
    class_ids = list(palette.keys())
    palette_rgb = [palette[class_id]["color"] for class_id in class_ids]
    # Colour-coded GT normally paints background black; expose id 0 so it is not
    # silently snapped onto a semantic class (id 0 is ignored by the evaluator).
    if 0 not in palette:
        class_ids.insert(0, 0)
        palette_rgb.insert(0, (0, 0, 0))
    palette_rgb_array = np.asarray(palette_rgb, dtype=np.float32)
    flat = rgb.reshape(-1, 3)
    colors, inverse = np.unique(flat, axis=0, return_inverse=True)
    dist = (
        (colors[:, None, :].astype(np.float32) - palette_rgb_array[None, :, :]) ** 2
    ).sum(axis=-1)
    nearest = np.asarray(class_ids, dtype=np.int64)[dist.argmin(axis=1)]
    return nearest[inverse.reshape(-1)].reshape(rgb.shape[:2]).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Rendering: overlays and the free-text query gallery
# --------------------------------------------------------------------------- #


def _font_paths() -> List[str]:
    return [
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]


def _font(size: int) -> ImageFont.FreeTypeFont:
    for name in _font_paths():
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def render_overlay(
    rgb: np.ndarray,
    class_map: np.ndarray,
    confidence: np.ndarray,
    palette: Dict[int, Dict[str, Any]],
) -> np.ndarray:
    """Alpha-blend the semantic class colours over the RGB frame."""
    if rgb.shape[:2] != class_map.shape[:2]:
        rgb = np.asarray(
            Image.fromarray(rgb).resize(
                (class_map.shape[1], class_map.shape[0]), _BILINEAR
            )
        )
    colors = np.zeros_like(rgb)
    for class_id, spec in palette.items():
        mask = class_map == int(class_id)
        if mask.any():
            colors[mask] = spec["color"]
    base = rgb.astype(np.float32)
    overlay = 0.42 * base + 0.58 * colors.astype(np.float32)
    if confidence.shape == class_map.shape:
        overlay *= 0.65 + 0.35 * confidence[..., None]
    return np.clip(overlay, 0.0, 255.0).astype(np.uint8)


def _annotate(image: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    font = _font(15)
    draw.text((9, pil.height - 27), text, font=font, fill=(0, 0, 0))
    draw.text((8, pil.height - 28), text, font=font, fill=(255, 255, 255))
    return np.asarray(pil)


def _colormap(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    position = values * (len(_VIRIDIS) - 1)
    lower = np.floor(position).astype(np.int32)
    upper = np.clip(lower + 1, 0, len(_VIRIDIS) - 1)
    weight = (position - lower)[..., None]
    rgb = _VIRIDIS[lower] * (1.0 - weight) + _VIRIDIS[upper] * weight
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _wrap_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int
) -> List[str]:
    lines: List[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def build_query_gallery(
    samples: Sequence[Dict[str, Any]],
    queries: Sequence[str],
    query_prototypes: np.ndarray,
    out_path: Path,
    title: str,
    subtitle: str,
) -> Optional[Dict[str, Any]]:
    """Render RGB + per-query cosine-similarity heatmaps into one verification grid."""
    if not samples or not queries:
        return None

    cell = GALLERY_CELL
    gap = 8
    left = 214
    frame_label_h = 24
    header_h = 62
    colorbar_w = 14
    colorbar_label_w = 48

    num_frames = len(samples)
    num_queries = len(queries)
    grid_w = num_frames * (cell + gap)
    grid_h = cell + gap + num_queries * (cell + gap)
    width = max(
        left + gap + grid_w + 14 + colorbar_w + colorbar_label_w,
        760,
    )

    f_title = _font(21)
    f_sub = _font(13)
    f_label = _font(14)
    f_small = _font(12)

    note_one = (
        "Heatmap = cosine similarity between the frozen OpenCLIP text embedding and the "
        "640-d dense open-vocabulary feature map, per-frame normalised (2-98%)."
    )
    note_two = (
        "Free-text prompts are unseen by the decoder; no classifier head is involved, so "
        "the same dense features stay queryable for 3D open-vocabulary region fusion."
    )
    scratch = ImageDraw.Draw(Image.new("RGB", (width, 8), (13, 17, 23)))
    note_one_lines = _wrap_text(scratch, note_one, f_sub, width - 32)
    note_two_lines = _wrap_text(scratch, note_two, f_small, width - 32)
    footer_h = 12 + 17 * len(note_one_lines) + 16 * len(note_two_lines) + 10

    height = header_h + frame_label_h + grid_h + footer_h
    canvas = Image.new("RGB", (width, height), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)

    draw.text((16, 11), title, font=f_title, fill=(230, 237, 243))
    draw.text((16, 39), subtitle, font=f_sub, fill=(139, 148, 158))

    y0 = header_h + frame_label_h
    x0 = left + gap
    thumbs: List[np.ndarray] = []

    for column, sample in enumerate(samples):
        x = x0 + column * (cell + gap)
        label = f"frame {int(sample['index']):05d}  {float(sample['stamp_s']):.2f}s"
        text_w = draw.textlength(label, font=f_small)
        draw.text(
            (x + (cell - text_w) / 2.0, header_h + 5),
            label,
            font=f_small,
            fill=(139, 148, 158),
        )
        thumb = np.asarray(sample["rgb"], dtype=np.uint8)
        if thumb.shape[:2] != (cell, cell):
            thumb = np.asarray(Image.fromarray(thumb).resize((cell, cell), _LANCZOS))
        thumbs.append(thumb)
        canvas.paste(Image.fromarray(thumb), (x, y0))
        draw.rectangle(
            [x, y0, x + cell - 1, y0 + cell - 1], outline=(48, 54, 61)
        )

    draw.text((16, y0 + cell / 2 - 9), "RGB", font=f_label, fill=(201, 209, 217))
    draw.text((16, y0 + 14), "free-text", font=f_small, fill=(110, 118, 129))
    draw.text((16, y0 + 30), "queries", font=f_small, fill=(110, 118, 129))

    stats: Dict[str, Any] = {}
    for query_index, (query, prototype) in enumerate(
        zip(queries, query_prototypes)
    ):
        y = y0 + cell + gap + query_index * (cell + gap)
        wrapped = _wrap_text(draw, query, f_label, left - 30)[:3]
        for line_index, line in enumerate(wrapped):
            draw.text(
                (16, y + 10 + line_index * 18),
                line,
                font=f_label,
                fill=(230, 237, 243),
            )
        draw.text(
            (16, y + 12 + 3 * 18),
            f"Q{query_index + 1}",
            font=f_small,
            fill=(88, 166, 255),
        )

        peaks: List[float] = []
        for column, sample in enumerate(samples):
            x = x0 + column * (cell + gap)
            feature = np.asarray(sample["feat"], dtype=np.float32)
            proto = np.asarray(prototype, dtype=np.float32)
            similarity = np.einsum("dhw,d->hw", feature, proto)
            low = float(np.percentile(similarity, 2.0))
            high = float(np.percentile(similarity, 98.0))
            if high - low < 1e-4:
                high = low + 1e-4
            normalized = np.clip((similarity - low) / (high - low), 0.0, 1.0)
            upsampled = np.asarray(
                Image.fromarray(normalized.astype(np.float32)).resize(
                    (cell, cell), _BICUBIC
                ),
                dtype=np.float32,
            )
            heat = _colormap(upsampled)
            blend = np.clip(
                0.34 * thumbs[column].astype(np.float32)
                + 0.66 * heat.astype(np.float32),
                0.0,
                255.0,
            ).astype(np.uint8)
            canvas.paste(Image.fromarray(blend), (x, y))
            draw.rectangle(
                [x, y, x + cell - 1, y + cell - 1], outline=(48, 54, 61)
            )
            peaks.append(float(similarity.max()))

        stats[query] = {
            "peak_cosine_per_frame": [round(v, 5) for v in peaks],
            "peak_cosine_max": round(max(peaks), 5) if peaks else None,
        }

    # Vertical similarity colour bar spanning every heatmap row.
    colorbar_x = x0 + grid_w + 14
    gradient = np.linspace(1.0, 0.0, 256).reshape(256, 1)
    bar = np.repeat(_colormap(gradient), colorbar_w, axis=1)
    canvas.paste(
        Image.fromarray(bar).resize((colorbar_w, grid_h), _BILINEAR),
        (colorbar_x, y0),
    )
    draw.rectangle(
        [colorbar_x, y0, colorbar_x + colorbar_w - 1, y0 + grid_h - 1],
        outline=(48, 54, 61),
    )
    draw.text((colorbar_x + colorbar_w + 5, y0 - 3), "sim", font=f_small, fill=(139, 148, 158))
    draw.text((colorbar_x + colorbar_w + 5, y0 + 12), "1", font=f_small, fill=(201, 209, 217))
    draw.text(
        (colorbar_x + colorbar_w + 5, y0 + grid_h - 26),
        "0",
        font=f_small,
        fill=(201, 209, 217),
    )
    draw.text(
        (colorbar_x + colorbar_w + 4, y0 + grid_h / 2 - 6),
        "cos",
        font=f_small,
        fill=(139, 148, 158),
    )

    note_one = (
        "Heatmap = cosine similarity between the frozen OpenCLIP text embedding and the "
        "640-d dense open-vocabulary feature map; per-frame normalised (2-98%)."
    )
    note_two = (
        "No trained classifier head is involved: arbitrary free-text prompts are scored "
        "directly against the same dense features used for 3D region fusion."
    )
    text_y = height - footer_h + 8
    for line in note_one_lines:
        draw.text((16, text_y), line, font=f_sub, fill=(139, 148, 158))
        text_y += 17
    for line in note_two_lines:
        draw.text((16, text_y), line, font=f_small, fill=(110, 118, 129))
        text_y += 16

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return stats


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #


def build_segmenter(
    checkpoint: Optional[Path], input_size: int, device: torch.device
) -> Tuple[OpenVocabAerialSegmenter, Optional[Dict[str, Any]]]:
    """Instantiate the segmenter, optionally restoring decoder weights."""
    model_name = "convnext_base_w"
    pretrained = "laion2b_s13b_b82k_augreg"
    fpn_dim = 256
    metadata: Optional[Dict[str, Any]] = None

    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        payload = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )
        if not isinstance(payload, dict) or "decoder" not in payload:
            raise ValueError(f"checkpoint {checkpoint} has no 'decoder' state dict")
        model_name = str(payload.get("model_name", model_name))
        pretrained = str(payload.get("pretrained", pretrained))
        fpn_dim = int(payload.get("fpn_dim", fpn_dim))
        metadata = payload.get("metadata") or {}

    segmenter = OpenVocabAerialSegmenter(
        model_name=model_name,
        pretrained=pretrained,
        fpn_dim=fpn_dim,
        device=device,
        input_size=int(input_size),
    )
    if checkpoint is not None:
        segmenter.load_decoder_checkpoint(checkpoint)
    segmenter.eval()
    segmenter.requires_grad_(False)
    return segmenter, metadata


# --------------------------------------------------------------------------- #
# Report helpers
# --------------------------------------------------------------------------- #


def latency_summary(latencies_ms: Sequence[float]) -> Dict[str, Any]:
    if not latencies_ms:
        return {
            "count": 0,
            "mean": None,
            "p50": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    values = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "count": int(values.size),
        "mean": round(float(values.mean()), 3),
        "p50": round(float(np.percentile(values, 50)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "min": round(float(values.min()), 3),
        "max": round(float(values.max()), 3),
    }


def _gallery_indices(total: int, wanted: int) -> List[int]:
    wanted = max(1, min(int(wanted), total))
    if total <= wanted:
        return list(range(total))
    return sorted({int(round(v)) for v in np.linspace(0, total - 1, wanted)})


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run OpenVocabAerialSegmenter over a frames manifest, export class/confidence/"
            "feature maps, render a free-text query gallery, and optionally score mIoU."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--frames-manifest",
        type=Path,
        required=True,
        help="JSON manifest with the RGB frames to run inference on",
    )
    parser.add_argument(
        "--classes",
        type=Path,
        required=True,
        help="semantic_classes_v1.json (class id -> name/colour palette)",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="output directory"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="trained FPN decoder checkpoint; omit for zero-shot CLIP",
    )
    parser.add_argument(
        "--gt-manifest",
        type=Path,
        default=None,
        help="optional GT manifest to compute exact mIoU on all/val frames",
    )
    parser.add_argument(
        "--input-size", type=int, default=512, help="network input resolution"
    )
    parser.add_argument(
        "--out-size",
        type=int,
        default=1024,
        help="class_id/confidence PNG size (1024 matches the RGB CameraInfo)",
    )
    parser.add_argument(
        "--save-features",
        action="store_true",
        default=True,
        help=(
            "write per-frame features/feat_XXXXX.npy (640x32x32 float16, L2-normalised); "
            "enabled by default because 3D open-vocabulary fusion needs them"
        ),
    )
    parser.add_argument(
        "--no-save-features",
        dest="save_features",
        action="store_false",
        help="skip writing dense feature maps (feature_path becomes null)",
    )
    parser.add_argument(
        "--host-root",
        type=str,
        default="/home/s1nyon/code/callis",
        help="host repository root rewritten inside manifest_container.json",
    )
    parser.add_argument(
        "--container-root",
        type=str,
        default="/workspace",
        help="container mount point used by the C++ fusion node",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="torch device: auto, cuda, cuda:0, mps or cpu",
    )
    parser.add_argument(
        "--overlay-every",
        type=int,
        default=10,
        help="render a colour overlay PNG every N frames (0 disables overlays)",
    )
    parser.add_argument(
        "--gallery-frames",
        type=int,
        default=4,
        help="number of sample frames used in the free-text query gallery",
    )
    parser.add_argument(
        "--gallery-queries",
        nargs="*",
        default=None,
        help="override the default unseen fine-grained query probes",
    )
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.out_size <= 0 or args.input_size <= 0:
        raise SystemExit("--input-size and --out-size must be positive")
    if not args.frames_manifest.exists():
        raise SystemExit(f"--frames-manifest not found: {args.frames_manifest}")
    if not args.classes.exists():
        raise SystemExit(f"--classes not found: {args.classes}")
    if args.checkpoint is not None and not args.checkpoint.exists():
        raise SystemExit(f"--checkpoint not found: {args.checkpoint}")

    host_root = Path(args.host_root)
    container_root = Path(args.container_root)
    out_dir = Path(args.out).expanduser().resolve()
    class_dir = out_dir / "class_id"
    confidence_dir = out_dir / "confidence"
    overlay_dir = out_dir / "overlay"
    feature_dir = out_dir / "features"
    for directory in (class_dir, confidence_dir, overlay_dir, feature_dir):
        directory.mkdir(parents=True, exist_ok=True)

    palette = load_palette(args.classes)
    log(f"palette: {len(palette)} classes from {args.classes}")

    frames, camera_source = load_manifest(
        args.frames_manifest, host_root, container_root
    )
    if not frames:
        raise SystemExit(f"no frames found in {args.frames_manifest}")
    log(f"frames: {len(frames)} from {args.frames_manifest}")

    gt_by_key: Dict[str, Path] = {}
    gt_by_index: Dict[int, Path] = {}
    if args.gt_manifest is not None:
        if not args.gt_manifest.exists():
            raise SystemExit(f"--gt-manifest not found: {args.gt_manifest}")
        gt_records, _ = load_manifest(
            args.gt_manifest, host_root, container_root, require_image=False
        )
        gt_by_key, gt_by_index = build_gt_lookup(gt_records)
        log(f"GT frames indexed: {len(gt_by_index)} from {args.gt_manifest}")

    device = pick_device(args.device)
    log(f"device: {device}")

    segmenter, checkpoint_metadata = build_segmenter(
        args.checkpoint, int(args.input_size), device
    )
    mode = "zero_shot" if args.checkpoint is None else "finetuned_decoder"
    log(
        "mode: "
        + ("zero-shot OpenCLIP (no decoder checkpoint)" if args.checkpoint is None
           else f"trained decoder ({args.checkpoint})")
    )

    class_ids, class_names, text_prototypes = segmenter.encode_prompt_bank(
        DEFAULT_CALLIS_OPEN_PROMPTS
    )
    class_ids = np.asarray(class_ids, dtype=np.int64)
    log(f"prompt bank: {class_ids.tolist()} -> {class_names}")

    queries = (
        [str(q) for q in args.gallery_queries]
        if args.gallery_queries
        else list(DEFAULT_QUERIES)
    )
    query_prototypes: Optional[np.ndarray] = None
    if queries:
        query_prototypes_t = segmenter.encode_text_queries(
            queries, use_aerial_templates=True
        )
        query_prototypes = (
            query_prototypes_t.detach().cpu().numpy().astype(np.float32)
        )
        log(f"free-text query probes: {len(queries)}")

    # Warm-up so the reported latency is steady-state (excluded from the report).
    try:
        warmup_rgb = load_rgb(frames[0]["image_path"])
        for _ in range(2):
            segmenter.predict_rgb(
                warmup_rgb,
                text_prototypes,
                class_ids,
                out_hw=(int(args.out_size), int(args.out_size)),
                feat_grid_hw=FEATURE_GRID,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    except Exception as exc:  # a bad first frame must not abort the whole run
        log(f"warm-up skipped: {type(exc).__name__}: {exc}")

    gallery_indices = set(_gallery_indices(len(frames), args.gallery_frames))
    gallery_samples: List[Dict[str, Any]] = []

    eval_ids = np.asarray(sorted(DEFAULT_CALLIS_OPEN_PROMPTS.keys()), dtype=np.int64)
    num_eval = int(eval_ids.size)
    confusion = np.zeros((num_eval, num_eval), dtype=np.int64)
    evaluated_frames = 0
    missing_gt_frames = 0

    export_frames: List[Dict[str, Any]] = []
    latencies: List[float] = []
    failures: List[Dict[str, Any]] = []
    norm_error_max = 0.0
    feature_shape: Optional[Tuple[int, int, int]] = None
    started = time.perf_counter()

    for position, frame in enumerate(frames):
        index = int(frame["index"])
        image_path = frame["image_path"]
        stem = f"{index:05d}"
        try:
            rgb = load_rgb(image_path)
            prediction = segmenter.predict_rgb(
                rgb,
                text_prototypes,
                class_ids,
                out_hw=(int(args.out_size), int(args.out_size)),
                feat_grid_hw=FEATURE_GRID,
            )
        except Exception as exc:  # keep going on a single bad frame
            failures.append(
                {
                    "index": index,
                    "image_path": str(image_path),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            log(f"frame {stem} FAILED: {type(exc).__name__}: {exc}")
            continue

        class_map = np.asarray(prediction["class_id"], dtype=np.uint8)
        confidence = np.asarray(prediction["confidence"], dtype=np.float32)
        dense_feat = np.asarray(prediction["dense_feat"])
        latency_ms = float(prediction["infer_ms"])
        latencies.append(latency_ms)

        if dense_feat.ndim != 3:
            raise ValueError(f"unexpected feature shape {dense_feat.shape}")
        feature_shape = tuple(int(v) for v in dense_feat.shape)  # type: ignore[assignment]
        if dense_feat.shape[1:] != FEATURE_GRID:
            raise ValueError(
                f"feature grid {dense_feat.shape[1:]} != expected {FEATURE_GRID}"
            )
        norms = np.linalg.norm(dense_feat.astype(np.float32), axis=0)
        norm_error_max = max(
            norm_error_max, float(np.abs(norms - 1.0).max())
        )

        class_png = class_dir / f"class_id_{stem}.png"
        conf_png = confidence_dir / f"conf_{stem}.png"
        save_u8_png(class_map, class_png)
        save_u8_png(
            np.clip(np.rint(confidence * 255.0), 0.0, 255.0), conf_png
        )

        overlay_png: Optional[Path] = None
        if args.overlay_every > 0 and index % int(args.overlay_every) == 0:
            overlay = render_overlay(rgb, class_map, confidence, palette)
            overlay = _annotate(
                overlay,
                f"frame {stem} | mean conf {float(confidence.mean()):.3f}",
            )
            overlay_png = overlay_dir / f"overlay_{stem}.png"
            overlay_png.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(overlay).save(overlay_png)

        feature_path: Optional[Path] = None
        if args.save_features:
            feature_path = feature_dir / f"feat_{stem}.npy"
            np.save(feature_path, dense_feat.astype(np.float16, copy=False))

        export_frames.append(
            {
                "index": index,
                "stamp_s": float(frame["stamp_s"]),
                "image_path": Path(image_path),
                "class_id_path": class_png,
                "confidence_path": conf_png,
                "feature_path": feature_path,
                "overlay_path": overlay_png,
                "mean_confidence": float(confidence.mean()),
            }
        )

        if index in gallery_indices:
            thumb = Image.fromarray(rgb).resize(
                (GALLERY_CELL, GALLERY_CELL), _LANCZOS
            )
            gallery_samples.append(
                {
                    "index": index,
                    "stamp_s": float(frame["stamp_s"]),
                    "rgb": np.asarray(thumb, dtype=np.uint8),
                    "feat": dense_feat.astype(np.float32),
                }
            )

        if args.gt_manifest is not None:
            gt_path = gt_by_key.get(str(image_path).lower())
            if gt_path is None:
                gt_path = gt_by_key.get(image_path.stem.lower())
            if gt_path is None:
                gt_path = gt_by_key.get(image_path.name.lower())
            if gt_path is None and len(gt_by_index) == len(frames):
                gt_path = gt_by_index.get(index)
            if gt_path is None:
                missing_gt_frames += 1
            else:
                gt_ids = load_gt_ids(gt_path, int(args.out_size), palette)
                valid = np.isin(gt_ids, eval_ids)
                if valid.any():
                    gt_index = np.searchsorted(eval_ids, gt_ids[valid].astype(np.int64))
                    pred_index = np.searchsorted(
                        eval_ids, class_map[valid].astype(np.int64)
                    )
                    keep = (pred_index >= 0) & (pred_index < num_eval)
                    flat = gt_index[keep] * num_eval + pred_index[keep]
                    confusion += np.bincount(
                        flat, minlength=num_eval * num_eval
                    ).reshape(num_eval, num_eval)
                evaluated_frames += 1

        if (position + 1) % 25 == 0 or position + 1 == len(frames):
            log(
                f"processed {position + 1}/{len(frames)} frames "
                f"({latency_ms:.1f} ms last)"
            )

    if not export_frames:
        raise SystemExit("all frames failed; nothing exported")

    if args.save_features and feature_shape is not None and feature_shape[0] != 640:
        log(
            f"WARNING: dense feature dim is {feature_shape[0]}, expected 640 "
            "(check the OpenCLIP backbone)"
        )

    gallery_path = out_dir / "open_vocab_query_gallery.png"
    gallery_stats: Optional[Dict[str, Any]] = None
    if queries and gallery_samples and query_prototypes is not None:
        checkpoint_name = (
            Path(args.checkpoint).name if args.checkpoint is not None else "zero-shot"
        )
        title = "Open-vocabulary zero-shot free-text query probes"
        subtitle = (
            f"decoder={checkpoint_name} | {int(args.input_size)}px -> "
            f"{FEATURE_GRID[0]}x{FEATURE_GRID[1]} grid "
            f"({feature_shape[0] if feature_shape else 640}-d) | unseen free-text prompts"
        )
        gallery_stats = build_query_gallery(
            gallery_samples,
            queries,
            query_prototypes,
            gallery_path,
            title,
            subtitle,
        )
        if gallery_stats is not None:
            log(f"query gallery: {gallery_path}")
    else:
        log("query gallery skipped (no samples/queries)")

    # ---------------------------------------------------------------- manifests
    camera_info = build_camera_info(camera_source, int(args.out_size))

    host_manifest = out_dir / "manifest.json"
    container_manifest = out_dir / "manifest_container.json"

    def convert_path(path: Optional[Path], use_container: bool) -> Optional[str]:
        if path is None:
            return None
        if use_container:
            return to_container_path(path, args.host_root, args.container_root)
        return Path(os.path.abspath(str(path))).as_posix()

    for target, use_container in (
        (host_manifest, False),
        (container_manifest, True),
    ):
        entries = [
            {
                "stamp_s": float(frame["stamp_s"]),
                "image_path": convert_path(frame["image_path"], use_container),
                "class_id_path": convert_path(frame["class_id_path"], use_container),
                "confidence_path": convert_path(
                    frame["confidence_path"], use_container
                ),
                "feature_path": convert_path(frame["feature_path"], use_container),
            }
            for frame in export_frames
        ]
        payload = {"camera_info": camera_info, "frames": entries}
        target.write_text(
            json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    log(f"manifests: {host_manifest} and {container_manifest}")

    # ------------------------------------------------------------------- report
    latency = latency_summary(latencies)
    mean_ms = latency.get("mean")
    fps_mean = round(1000.0 / mean_ms, 3) if mean_ms else None
    meets_10hz = bool(mean_ms is not None and float(mean_ms) <= 100.0)
    pass_status = "PASS" if meets_10hz else "FAIL"

    evaluation: Optional[Dict[str, Any]] = None
    if args.gt_manifest is not None:
        tp = np.diag(confusion).astype(np.float64)
        gt_count = confusion.sum(axis=1).astype(np.float64)
        pred_count = confusion.sum(axis=0).astype(np.float64)
        denominator = gt_count + pred_count - tp
        ious = np.where(denominator > 0, tp / np.maximum(denominator, 1e-9), np.nan)
        miou = float(np.nanmean(ious)) if np.isfinite(ious).any() else None
        total_pixels = float(confusion.sum())
        pixel_accuracy = float(tp.sum() / total_pixels) if total_pixels > 0 else None

        per_class_list = []
        per_class_map: Dict[str, Any] = {}
        for class_index, class_id in enumerate(eval_ids.tolist()):
            iou_value = (
                None if not np.isfinite(ious[class_index]) else float(ious[class_index])
            )
            class_name = palette.get(int(class_id), {}).get(
                "name",
                DEFAULT_CALLIS_OPEN_PROMPTS.get(
                    int(class_id), (f"class_{class_id}", [])
                )[0],
            )
            record = {
                "class_id": int(class_id),
                "name": str(class_name),
                "iou": None if iou_value is None else round(iou_value, 6),
                "gt_pixels": int(gt_count[class_index]),
                "pred_pixels": int(pred_count[class_index]),
                "intersection": int(tp[class_index]),
            }
            per_class_list.append(record)
            per_class_map[str(class_id)] = record

        evaluation = {
            "gt_manifest": str(args.gt_manifest),
            "evaluated_frames": int(evaluated_frames),
            "missing_gt_frames": int(missing_gt_frames),
            "ignored_gt_ids_note": (
                "GT pixels whose value is not in "
                f"{eval_ids.tolist()} (e.g. background 0 or ignore 255) are excluded"
            ),
            "miou": None if miou is None else round(miou, 6),
            "miou_percent": None if miou is None else round(miou * 100.0, 4),
            "pixel_accuracy": (
                None if pixel_accuracy is None else round(pixel_accuracy, 6)
            ),
            "iou_per_class": per_class_map,
            "per_class": per_class_list,
            "confusion_matrix": {
                "rows": "gt",
                "cols": "pred",
                "class_ids": [int(v) for v in eval_ids.tolist()],
                "matrix": confusion.tolist(),
            },
        }
        if per_class_list:
            log(
                "mIoU: "
                + (
                    "n/a"
                    if miou is None
                    else f"{miou * 100.0:.2f}% over {evaluated_frames} frames"
                )
            )

    checkpoint_display = (
        str(args.checkpoint) if args.checkpoint is not None else None
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "zero_shot": args.checkpoint is None,
        "checkpoint": checkpoint_display,
        "checkpoint_metadata": _jsonable(checkpoint_metadata),
        "frames_manifest": str(args.frames_manifest),
        "gt_manifest": str(args.gt_manifest) if args.gt_manifest else None,
        "out_dir": str(out_dir),
        "device": str(device),
        "input_size": int(args.input_size),
        "out_size": int(args.out_size),
        "num_frames": len(frames),
        "num_exported": len(export_frames),
        "failed_frames": failures,
        "classes": {
            str(int(class_id)): {
                "name": str(name),
                "color": list(palette.get(int(class_id), {}).get("color", (200, 200, 200))),
            }
            for class_id, name in zip(class_ids.tolist(), class_names)
        },
        "features": {
            "enabled": bool(args.save_features),
            "path_template": "features/feat_XXXXX.npy",
            "grid_hw": list(FEATURE_GRID),
            "shape": list(feature_shape) if feature_shape else None,
            "dtype": "float16",
            "l2_normalized": True,
            "max_l2_norm_error": round(float(norm_error_max), 8),
        },
        "latency_ms": latency,
        "latency_scope": "model forward only (RGB decode/resize excluded), steady-state",
        "throughput_hz": {
            "mean_fps": fps_mean,
            "p95_fps": (
                round(1000.0 / float(latency["p95"]), 3)
                if latency.get("p95")
                else None
            ),
        },
        "target_hz": 10.0,
        "target_latency_ms": 100.0,
        "meets_10hz": meets_10hz,
        "pass_status": pass_status,
        "wall_time_s": round(float(time.perf_counter() - started), 3),
        "evaluation": evaluation,
        "gallery": (
            {
                "image": "open_vocab_query_gallery.png",
                "queries": list(queries),
                "sample_frames": [int(s["index"]) for s in gallery_samples],
                "similarity": "cosine(text_embedding, dense_feature)",
                "normalization": "per-frame 2-98 percentile",
                "per_query": gallery_stats,
            }
            if gallery_stats is not None
            else None
        ),
        "artifacts": {
            "class_id_dir": "class_id",
            "confidence_dir": "confidence",
            "overlay_dir": "overlay",
            "feature_dir": "features",
            "manifest": "manifest.json",
            "manifest_container": "manifest_container.json",
            "gallery": "open_vocab_query_gallery.png" if gallery_stats else None,
        },
    }

    report_path = out_dir / "inference_report.json"
    report_path.write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    log(
        f"latency mean {latency['mean']} ms / p95 {latency['p95']} ms "
        f"-> {fps_mean} FPS ({pass_status} >=10 Hz)"
    )
    log(f"report: {report_path}")
    log(f"done: {len(export_frames)}/{len(frames)} frames exported to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())