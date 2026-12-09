"""Satellite / top-down orthophoto loading, georeferencing, and resampling helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image

from .schema import GeoTransform


def load_satellite_image(
    image_path: Path,
    georef_path: Path | None = None,
) -> Tuple[np.ndarray, GeoTransform, Dict[str, Any]]:
    """Load an RGB uint8 satellite image together with its GeoTransform JSON."""
    image_path = Path(image_path)
    if georef_path is None:
        georef_path = image_path.with_suffix(".georef.json")
    georef_path = Path(georef_path)

    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

    meta = json.loads(georef_path.read_text(encoding="utf-8"))
    geo = GeoTransform.from_dict(meta["geotransform"])
    if geo.width_px != rgb.shape[1] or geo.height_px != rgb.shape[0]:
        raise ValueError(
            f"GeoTransform size ({geo.width_px}x{geo.height_px}) does not match "
            f"image size ({rgb.shape[1]}x{rgb.shape[0]})."
        )
    return rgb, geo, meta


def save_satellite_image(
    rgb: np.ndarray,
    geotransform: GeoTransform,
    image_path: Path,
    metadata: Dict[str, Any] | None = None,
) -> Tuple[Path, Path]:
    """Save an RGB uint8 image and companion .georef.json sidecar."""
    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(image_path)

    georef_path = image_path.with_suffix(".georef.json")
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "image_file": image_path.name,
        "geotransform": geotransform.to_dict(),
        "bounds_m": {
            "x_min": geotransform.bounds_m[0],
            "x_max": geotransform.bounds_m[1],
            "y_min": geotransform.bounds_m[2],
            "y_max": geotransform.bounds_m[3],
        },
        "metadata": dict(metadata or {}),
    }
    georef_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return image_path, georef_path


def resample_to_gsd(
    rgb: np.ndarray,
    geotransform: GeoTransform,
    target_gsd_m: float,
) -> Tuple[np.ndarray, GeoTransform]:
    """Resample an image to a target ground sampling distance (metres/pixel)."""
    if target_gsd_m <= 0:
        raise ValueError("target_gsd_m must be positive")
    x_min, x_max, y_min, y_max = geotransform.bounds_m
    new_w = max(16, int(round((x_max - x_min) / target_gsd_m)))
    new_h = max(16, int(round((y_max - y_min) / target_gsd_m)))
    if new_w == geotransform.width_px and new_h == geotransform.height_px:
        return rgb.copy(), geotransform

    resample = getattr(Image, "Resampling", Image).BILINEAR
    resized = np.asarray(
        Image.fromarray(rgb, mode="RGB").resize((new_w, new_h), resample),
        dtype=np.uint8,
    )
    new_geo = GeoTransform(
        origin_x_m=geotransform.origin_x_m,
        origin_y_m=geotransform.origin_y_m,
        pixel_size_x_m=(x_max - x_min) / new_w,
        pixel_size_y_m=(y_max - y_min) / new_h,
        width_px=new_w,
        height_px=new_h,
        frame_id=geotransform.frame_id,
    )
    return resized, new_geo


def build_topdown_camera_geotransform(
    center_x_m: float,
    center_y_m: float,
    altitude_m: float,
    horizontal_fov_rad: float,
    width_px: int,
    height_px: int,
    frame_id: str = "callis_map",
) -> GeoTransform:
    """Compute exact ground-plane (z=0) GeoTransform for a nadir camera at (cx, cy, alt)."""
    import math

    ground_w = 2.0 * float(altitude_m) * math.tan(0.5 * float(horizontal_fov_rad))
    pixel_size = ground_w / float(width_px)
    ground_h = pixel_size * float(height_px)
    return GeoTransform(
        origin_x_m=float(center_x_m) - 0.5 * ground_w,
        origin_y_m=float(center_y_m) + 0.5 * ground_h,
        pixel_size_x_m=pixel_size,
        pixel_size_y_m=pixel_size,
        width_px=int(width_px),
        height_px=int(height_px),
        frame_id=frame_id,
    )
