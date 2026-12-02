"""Offline quality checks against Gazebo world <road> ground truth.

This module is evaluation-only: extraction never reads Gazebo world files.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from .schema import ExtractionResult, GeoTransform, RoadGraph

_SAMPLE_STEP_M = 0.5


def load_world_roads(
    world_path: Path, exclude_names: tuple = ("sandy_path",)
) -> List[Dict[str, Any]]:
    """Return [{name, width_m, points_xy_m}] for each Gazebo <road> element."""
    root = ET.parse(Path(world_path)).getroot()
    excluded = {str(n).strip().lower() for n in exclude_names}
    roads: List[Dict[str, Any]] = []
    for elem in root.iter("road"):
        name = str(elem.get("name", "")).strip()
        if name.lower() in excluded:
            continue
        width_text = elem.findtext("width")
        width = float(width_text) if width_text else 8.0
        points = []
        for point in elem.findall("point"):
            values = str(point.text or "").replace(",", " ").split()
            if len(values) >= 2:
                points.append((float(values[0]), float(values[1])))
        if len(points) >= 2:
            roads.append({"name": name, "width_m": width, "points_xy_m": points})
    return roads


def rasterize_world_roads(
    world_path: Path,
    geotransform: GeoTransform,
    exclude_names: tuple = ("sandy_path",),
) -> np.ndarray:
    """Rasterize Gazebo road centrelines with their real widths as a bool mask."""
    h, w = int(geotransform.height_px), int(geotransform.width_px)
    image = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(image)
    pixel_size = 0.5 * (geotransform.pixel_size_x_m + geotransform.pixel_size_y_m)
    for road in load_world_roads(world_path, exclude_names):
        uv = geotransform.world_to_pixels_array(np.asarray(road["points_xy_m"], dtype=float))
        width_px = max(1, int(round(float(road["width_m"]) / pixel_size)))
        radius = 0.5 * width_px
        if len(uv) == 1:
            draw.ellipse(_circle(uv[0], radius), fill=255)
            continue
        draw.line([tuple(p) for p in uv], fill=255, width=width_px, joint="curve")
        for p in uv:
            draw.ellipse(_circle(p, radius), fill=255)
    return np.asarray(image, dtype=np.uint8) > 0


def evaluate_road_extraction(
    result: ExtractionResult,
    graph: RoadGraph,
    world_path: Path,
    geotransform: GeoTransform,
    exclude_names: tuple = ("sandy_path",),
) -> Dict[str, Any]:
    """Compare a predicted mask/graph with Gazebo road ground truth."""
    pred = np.asarray(result.road_mask, dtype=bool)
    expected = (int(geotransform.height_px), int(geotransform.width_px))
    if pred.shape != expected:
        raise ValueError(f"road_mask shape {pred.shape} does not match geotransform {expected}")
    gt = rasterize_world_roads(world_path, geotransform, exclude_names)

    tp = int(np.count_nonzero(pred & gt))
    pred_px = int(np.count_nonzero(pred))
    gt_px = int(np.count_nonzero(gt))
    union = pred_px + gt_px - tp
    precision = tp / pred_px if pred_px else 0.0
    recall = tp / gt_px if gt_px else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0

    roads = load_world_roads(world_path, exclude_names)
    gt_points = _sample_lines([r["points_xy_m"] for r in roads])
    pred_points = _sample_lines([e.polyline_xy_m for e in graph.edges])

    pred_to_gt = _nearest(gt_points, pred_points)
    gt_to_pred = _nearest(pred_points, gt_points)
    pred_stats = _distance_stats(pred_to_gt)
    gt_stats = _distance_stats(gt_to_pred)

    return {
        "road_iou": float(tp / union) if union else 1.0,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pred_road_pixels": pred_px,
        "gt_road_pixels": gt_px,
        "pred_to_gt_mean_m": pred_stats[0],
        "pred_to_gt_median_m": pred_stats[1],
        "pred_to_gt_p95_m": pred_stats[2],
        "pred_within_2m_ratio": _within_ratio(pred_to_gt, 2.0),
        "gt_to_pred_mean_m": gt_stats[0],
        "gt_to_pred_median_m": gt_stats[1],
        "gt_to_pred_p95_m": gt_stats[2],
        "gt_covered_within_2m_ratio": _within_ratio(gt_to_pred, 2.0),
        "num_world_roads": len(roads),
        "num_pred_samples": int(len(pred_points)),
        "num_gt_samples": int(len(gt_points)),
    }


def _circle(point: np.ndarray, radius: float) -> Tuple[float, float, float, float]:
    x, y = float(point[0]), float(point[1])
    return (x - radius, y - radius, x + radius, y + radius)


def _sample_lines(lines: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
    chunks = [_sample_polyline(line) for line in lines if len(line) >= 2]
    chunks = [c for c in chunks if len(c)]
    return np.vstack(chunks) if chunks else np.zeros((0, 2), dtype=float)


def _sample_polyline(points: Sequence[Sequence[float]]) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return np.zeros((0, 2), dtype=float)
    seg = np.diff(pts, axis=0)
    lengths = np.hypot(seg[:, 0], seg[:, 1])
    total = float(lengths.sum())
    if total <= 1e-9:
        return pts[:1].copy()
    cum = np.concatenate(([0.0], np.cumsum(lengths)))
    s = np.linspace(0.0, total, max(2, int(math.ceil(total / _SAMPLE_STEP_M)) + 1))
    return np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])


def _nearest(reference: np.ndarray, query: np.ndarray) -> np.ndarray:
    if len(reference) == 0 or len(query) == 0:
        return np.zeros((0,), dtype=float)
    distances, _ = cKDTree(reference).query(query, k=1)
    return np.asarray(distances, dtype=float)


def _distance_stats(dist: np.ndarray):
    if len(dist) == 0:
        return (0.0, 0.0, 0.0)
    return (
        float(np.mean(dist)),
        float(np.median(dist)),
        float(np.percentile(dist, 95)),
    )


def _within_ratio(dist: np.ndarray, threshold: float) -> float:
    return float(np.mean(dist <= threshold)) if len(dist) else 0.0