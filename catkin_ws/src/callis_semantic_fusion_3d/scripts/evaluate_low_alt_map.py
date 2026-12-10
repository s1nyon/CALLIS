#!/usr/bin/env python3
"""Offline quality evaluation for low-altitude 3D semantic maps.

This module intentionally has no ROS dependency.  It consumes the compact
``.npz`` maps produced by the low-altitude semantic fusion stack, optional
runtime logs and optional trajectory CSV files, then emits a JSON report and a
short Markdown summary.

Example
-------
python3 evaluate_low_alt_map.py \
    --map-npz semantic_map.npz \
    --fusion-log live_semantic_fusion.log \
    --trajectory-csv trajectory.csv \
    --truth-trajectory-csv truth.csv \
    --compare-json baseline.json \
    --output-json report.json \
    --output-md report.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


_SCRIPT_DIR = Path(__file__).resolve().parent
_CALLIS_CORE_SRC = _SCRIPT_DIR.parents[1] / "callis_core" / "src"
if _CALLIS_CORE_SRC.is_dir() and str(_CALLIS_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CALLIS_CORE_SRC))

from callis_core.contracts import SCHEMA_VERSION as _CORE_SCHEMA_VERSION
from callis_core.taxonomy import load_taxonomy as _load_taxonomy

TOOL_NAME = "evaluate_low_alt_map"
SCHEMA_VERSION = int(_CORE_SCHEMA_VERSION)
DEFAULT_VOXEL_M = 0.08

# Stable, map-facing semantic id space sourced from Layer 0 callis_core.taxonomy.
_TAXONOMY = _load_taxonomy()
CLASS_NAMES: Dict[int, str] = {c.id: c.name_en for c in _TAXONOMY.classes}
CLASS_KEYS: Dict[int, str] = {c.id: c.key for c in _TAXONOMY.classes}
DEFAULT_CLASSES_PATH = (
    _SCRIPT_DIR.parents[1]
    / "callis_road_segmentation"
    / "config"
    / "semantic_classes_v1.json"
)

_KNOWN_LABEL_MIN = 1
_KNOWN_LABEL_MAX = 8


# ---------------------------------------------------------------------------
# Small validation / numeric helpers
# ---------------------------------------------------------------------------


def _coerce_xyz(xyz: Any) -> np.ndarray:
    """Return a finite ``(N, 3)`` float64 array (empty input is supported)."""
    arr = np.asarray(xyz)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    try:
        arr = arr.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("xyz must contain numeric coordinates") from exc
    if arr.ndim == 1:
        if arr.size % 3 != 0:
            raise ValueError("xyz must have shape (N, 3)")
        arr = arr.reshape(-1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("xyz must have shape (N, 3)")
    if not np.all(np.isfinite(arr)):
        bad = int((~np.isfinite(arr)).any(axis=1).sum())
        raise ValueError("xyz contains {} non-finite point(s)".format(bad))
    return arr


def _coerce_labels(labels: Any, expected_count: Optional[int] = None) -> np.ndarray:
    """Return an integer ``(N,)`` label vector."""
    arr = np.asarray(labels)
    if arr.size == 0:
        arr = np.empty(0, dtype=np.int64)
    else:
        if arr.ndim > 1:
            if arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            else:
                raise ValueError("labels must have shape (N,)")
        if arr.dtype.kind not in "iu":
            try:
                numeric = arr.astype(np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError("labels must be numeric") from exc
            if not np.all(np.isfinite(numeric)):
                raise ValueError("labels contains non-finite values")
            if not np.all(numeric == np.floor(numeric)):
                raise ValueError("labels must contain integer class ids")
            arr = numeric.astype(np.int64)
        else:
            arr = arr.astype(np.int64, copy=False)
    if expected_count is not None and arr.size != expected_count:
        raise ValueError(
            "labels length ({}) does not match xyz length ({})".format(
                arr.size, expected_count
            )
        )
    return arr


def _coerce_voxel_m(value: Any, default: float = DEFAULT_VOXEL_M) -> float:
    if value is None:
        return float(default)
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("voxel_m must be a positive scalar") from exc
    if arr.size == 0:
        return float(default)
    result = float(arr[0])
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("voxel_m must be a positive finite scalar")
    return result


def _pct(part: float, total: float) -> float:
    if total <= 0:
        return 0.0
    return float(part) * 100.0 / float(total)


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(result):
        return float(default)
    return result


def _mean(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return _finite_float(np.mean(values))


def _std(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return _finite_float(np.std(values))


def _percentile(values: np.ndarray, q: float, default: float = 0.0) -> float:
    if values.size == 0:
        return float(default)
    return _finite_float(np.percentile(values, q))


def _percentile_triplet(values: np.ndarray) -> Tuple[float, float, float]:
    if values.size == 0:
        return 0.0, 0.0, 0.0
    p05, p50, p95 = np.percentile(values, [5.0, 50.0, 95.0])
    return _finite_float(p05), _finite_float(p50), _finite_float(p95)


def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy scalars and non-finite floats for JSON."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


# ---------------------------------------------------------------------------
# Map loading
# ---------------------------------------------------------------------------


def _optional_vector(data: Mapping[str, Any], key: str, count: int) -> Optional[np.ndarray]:
    if key not in data:
        return None
    value = np.asarray(data[key])
    if value.size == 0:
        if count == 0:
            return np.empty(0, dtype=np.float64)
        raise ValueError(
            "{} is empty but xyz has {} point(s)".format(key, count)
        )
    value = value.reshape(-1)
    if value.size != count:
        raise ValueError(
            "{} length ({}) does not match xyz length ({})".format(
                key, value.size, count
            )
        )
    try:
        return value.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("{} must be numeric".format(key)) from exc


def load_semantic_map_npz(path: Any) -> Dict[str, Any]:
    """Load a semantic map ``.npz``.

    Required arrays are ``xyz`` and ``labels`` (``label`` is accepted as a
    backwards-compatible alias).  ``confidence``, ``observation_counts``,
    ``point_counts`` and ``voxel_m`` are optional.
    """
    map_path = Path(path)
    if not map_path.exists():
        raise FileNotFoundError("semantic map not found: {}".format(map_path))

    with np.load(str(map_path), allow_pickle=False) as archive:
        keys = set(archive.files)
        xyz_key = "xyz" if "xyz" in keys else ("points" if "points" in keys else None)
        if xyz_key is None:
            raise ValueError(
                "map .npz must contain 'xyz' (keys: {})".format(
                    ", ".join(sorted(keys))
                )
            )
        if "labels" in keys:
            label_key = "labels"
        elif "label" in keys:
            label_key = "label"
        else:
            raise ValueError(
                "map .npz must contain 'labels' or 'label' (keys: {})".format(
                    ", ".join(sorted(keys))
                )
            )

        raw_xyz = archive[xyz_key]
        raw_labels = archive[label_key]
        labels = _coerce_labels(raw_labels)
        raw_xyz_array = np.asarray(raw_xyz)
        if (
            raw_xyz_array.ndim == 2
            and raw_xyz_array.shape[0] == 3
            and raw_xyz_array.shape[1] != 3
            and raw_xyz_array.shape[1] == labels.size
        ):
            raw_xyz = raw_xyz_array.T
        xyz = _coerce_xyz(raw_xyz)
        if xyz.shape[0] != labels.size:
            raise ValueError(
                "xyz length ({}) does not match labels length ({})".format(
                    xyz.shape[0], labels.size
                )
            )

        count = int(xyz.shape[0])
        confidence = _optional_vector(archive, "confidence", count)
        observation_counts = _optional_vector(archive, "observation_counts", count)
        point_counts = _optional_vector(archive, "point_counts", count)
        voxel_m = _coerce_voxel_m(archive["voxel_m"] if "voxel_m" in keys else None)

    return {
        "xyz": xyz,
        "labels": labels,
        "confidence": confidence,
        "observation_counts": observation_counts,
        "point_counts": point_counts,
        "voxel_m": voxel_m,
        "source": str(map_path),
        "label_key": label_key,
        "xyz_key": xyz_key,
    }


# ---------------------------------------------------------------------------
# Fusion log parsing
# ---------------------------------------------------------------------------

_RE_ASSEMBLE_INDEX = re.compile(r"Reassembled global semantic map\s*#(\d+)", re.I)
_RE_ASSEMBLE_MS = re.compile(r"\(\s*async\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s*\)", re.I)
_RE_TOTAL_REJECTED = re.compile(r"total_rejected\s*=\s*(\d+)")
_RE_MOTION_GATED = re.compile(r"motion_gated_scans\s*=\s*(\d+)")
_RE_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def parse_fusion_log(path: Any) -> Dict[str, Any]:
    """Parse runtime counters from a ``live_semantic_fusion.py`` log file."""
    log_path = Path(path)
    if not log_path.exists():
        raise FileNotFoundError("fusion log not found: {}".format(log_path))

    reassemble_indices: List[int] = []
    reassemble_events = 0
    reassemble_ms: List[float] = []
    dropped_values: List[int] = []
    motion_gated_values: List[int] = []
    semantic_skipped = 0

    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = _RE_ANSI.sub("", raw_line)
            match_index = _RE_ASSEMBLE_INDEX.search(line)
            if match_index is not None:
                reassemble_events += 1
                reassemble_indices.append(int(match_index.group(1)))
            elif "Reassembled global semantic map" in line:
                reassemble_events += 1

            match_ms = _RE_ASSEMBLE_MS.search(line)
            if match_ms is not None:
                value = float(match_ms.group(1))
                if math.isfinite(value):
                    reassemble_ms.append(value)

            match_dropped = _RE_TOTAL_REJECTED.search(line)
            if match_dropped is not None:
                dropped_values.append(int(match_dropped.group(1)))

            if "Skipped semantic fusion" in line:
                semantic_skipped += 1

            match_gated = _RE_MOTION_GATED.search(line)
            if match_gated is not None:
                motion_gated_values.append(int(match_gated.group(1)))

    if reassemble_indices:
        reassemble_count = max(reassemble_indices)
    else:
        reassemble_count = reassemble_events
    # A truncated log may start at #37 while only containing four lines; the
    # maximum index is the most faithful value of the node counter.
    reassemble_count = max(reassemble_count, reassemble_events)

    max_reassemble_ms = max(reassemble_ms) if reassemble_ms else 0.0
    mean_reassemble_ms = (
        math.fsum(reassemble_ms) / len(reassemble_ms) if reassemble_ms else 0.0
    )

    return {
        "source": str(log_path),
        "reassemble_count": int(reassemble_count),
        "reassemble_events": int(reassemble_events),
        "reassemble_ms_list": [float(value) for value in reassemble_ms],
        "max_reassemble_ms": float(max_reassemble_ms),
        "mean_reassemble_ms": float(mean_reassemble_ms),
        "scan_dropped_total": int(max(dropped_values) if dropped_values else 0),
        "semantic_skipped_count": int(semantic_skipped),
        "motion_gated_scans": int(max(motion_gated_values) if motion_gated_values else 0),
    }


# ---------------------------------------------------------------------------
# Height-stratified coverage
# ---------------------------------------------------------------------------


def _coverage_block(z_subset: np.ndarray, labels_subset: np.ndarray) -> Dict[str, Any]:
    total = int(labels_subset.size)
    valid = (
        (labels_subset >= 0)
        & (labels_subset <= _KNOWN_LABEL_MAX)
    )
    valid_labels = labels_subset[valid]
    counts = np.bincount(valid_labels, minlength=9).astype(np.int64, copy=False)

    class_counts = {class_id: int(counts[class_id]) for class_id in range(9)}
    unknown = class_counts[0]
    labeled = int(sum(class_counts[class_id] for class_id in range(1, 9)))
    invalid = total - unknown - labeled
    class_pct = {
        class_id: _pct(class_counts[class_id], total) for class_id in range(9)
    }

    block: Dict[str, Any] = {
        "voxel_count": total,
        "labeled_voxels": labeled,
        "unknown_voxels": unknown,
        "invalid_label_voxels": int(invalid),
        "labeled_pct": _pct(labeled, total),
        "unknown_pct": _pct(unknown, total),
        "invalid_label_pct": _pct(invalid, total),
        "class_counts": class_counts,
        "class_pct": class_pct,
    }
    if z_subset.size:
        block["z_min_m"] = _finite_float(np.min(z_subset))
        block["z_max_m"] = _finite_float(np.max(z_subset))
    else:
        block["z_min_m"] = 0.0
        block["z_max_m"] = 0.0
    return block


def compute_height_stratified_coverage(
    xyz: Any, labels: Any
) -> Dict[str, Dict[str, Any]]:
    """Compute overall and three-layer semantic coverage statistics.

    Layers are ``z <= 2.5 m`` (ground), ``2.5 < z <= 6.9 m`` (facade), and
    ``z > 6.9 m`` (roof).  All percentages are in the 0--100 range.
    """
    points = _coerce_xyz(xyz)
    labels_arr = _coerce_labels(labels, expected_count=points.shape[0])
    z = points[:, 2]

    ground_mask = z <= 2.5
    facade_mask = (z > 2.5) & (z <= 6.9)
    roof_mask = z > 6.9

    return {
        "overall": _coverage_block(z, labels_arr),
        "ground_le_2p5m": _coverage_block(z[ground_mask], labels_arr[ground_mask]),
        "facade_2p5_to_6p9m": _coverage_block(
            z[facade_mask], labels_arr[facade_mask]
        ),
        "roof_gt_6p9m": _coverage_block(z[roof_mask], labels_arr[roof_mask]),
    }


# ---------------------------------------------------------------------------
# Geometry quality
# ---------------------------------------------------------------------------


def _lexsort_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, size: float) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Sort points by integer 3-D cell and return sorted coords + cell runs."""
    if x.size == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return empty_f, empty_f, empty_f, empty_i, empty_i

    gx = np.floor(x / size).astype(np.int64)
    gy = np.floor(y / size).astype(np.int64)
    gz = np.floor(z / size).astype(np.int64)
    order = np.lexsort((gz, gy, gx))

    xs = np.ascontiguousarray(x[order])
    ys = np.ascontiguousarray(y[order])
    zs = np.ascontiguousarray(z[order])
    gx = gx[order]
    gy = gy[order]
    gz = gz[order]

    starts_mask = np.empty(xs.size, dtype=bool)
    starts_mask[0] = True
    if xs.size > 1:
        starts_mask[1:] = (
            (gx[1:] != gx[:-1])
            | (gy[1:] != gy[:-1])
            | (gz[1:] != gz[:-1])
        )
    starts = np.flatnonzero(starts_mask)
    counts = np.diff(np.concatenate((starts, np.array([xs.size], dtype=np.int64))))
    return xs, ys, zs, starts, counts.astype(np.int64, copy=False)


def _lexsort_xy(x: np.ndarray, y: np.ndarray, z: np.ndarray, size: float) -> Tuple[
    np.ndarray, np.ndarray
]:
    """Return per-cell local z spans for 1 m-class horizontal cells."""
    if x.size == 0:
        return np.empty(0, dtype=np.float64), 0

    gx = np.floor(x / size).astype(np.int64)
    gy = np.floor(y / size).astype(np.int64)
    order = np.lexsort((gy, gx))

    xs = np.ascontiguousarray(x[order])
    ys = np.ascontiguousarray(y[order])
    zs = np.ascontiguousarray(z[order])
    gx = gx[order]
    gy = gy[order]

    new_cell = np.empty(xs.size, dtype=bool)
    new_cell[0] = True
    if xs.size > 1:
        new_cell[1:] = (gx[1:] != gx[:-1]) | (gy[1:] != gy[:-1])
    starts = np.flatnonzero(new_cell)
    counts = np.diff(np.concatenate((starts, np.array([xs.size], dtype=np.int64))))
    z_min = np.minimum.reduceat(zs, starts)
    z_max = np.maximum.reduceat(zs, starts)
    spans = z_max - z_min
    return spans[counts >= 5].astype(np.float64, copy=False), int(np.sum(counts >= 5))


def _facade_thickness(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, max_cells: int = 3000
) -> Tuple[float, float, int]:
    """Estimate local facade normal thickness from 1 m voxel-cell covariances."""
    xs, ys, zs, starts, counts = _lexsort_3d(x, y, z, 1.0)
    if xs.size == 0:
        return 0.0, 0.0, 0

    full = counts >= 10
    if not np.any(full):
        return 0.0, 0.0, 0

    full_cell_indices = np.flatnonzero(full)
    cell_total = int(full_cell_indices.size)
    if cell_total > max_cells:
        selected = np.linspace(0, cell_total - 1, max_cells).astype(np.int64)
        selected = np.unique(selected)
    else:
        selected = np.arange(cell_total, dtype=np.int64)

    # Center once to avoid catastrophic cancellation when maps use large world
    # coordinates such as UTM metres.
    xs = xs - float(np.mean(xs))
    ys = ys - float(np.mean(ys))
    zs = zs - float(np.mean(zs))

    # reduceat segments must follow *all* cell boundaries.  Reduce only over
    # full cells would merge every gap between two full cells into one segment.
    sx_all = np.add.reduceat(xs, starts)
    sy_all = np.add.reduceat(ys, starts)
    sz_all = np.add.reduceat(zs, starts)
    sxx_all = np.add.reduceat(xs * xs, starts)
    syy_all = np.add.reduceat(ys * ys, starts)
    szz_all = np.add.reduceat(zs * zs, starts)
    sxy_all = np.add.reduceat(xs * ys, starts)
    sxz_all = np.add.reduceat(xs * zs, starts)
    syz_all = np.add.reduceat(ys * zs, starts)

    full_indices = full_cell_indices[selected]
    n = counts[full_indices].astype(np.float64, copy=False)
    sx = sx_all[full_indices]
    sy = sy_all[full_indices]
    sz = sz_all[full_indices]
    sxx = sxx_all[full_indices]
    syy = syy_all[full_indices]
    szz = szz_all[full_indices]
    sxy = sxy_all[full_indices]
    sxz = sxz_all[full_indices]
    syz = syz_all[full_indices]

    mx = (sx / n)[:, None]
    my = (sy / n)[:, None]
    mz = (sz / n)[:, None]

    cxx = np.maximum(sxx / n - mx[:, 0] ** 2, 0.0)
    cyy = np.maximum(syy / n - my[:, 0] ** 2, 0.0)
    czz = np.maximum(szz / n - mz[:, 0] ** 2, 0.0)
    cxy = sxy / n - mx[:, 0] * my[:, 0]
    cxz = sxz / n - mx[:, 0] * mz[:, 0]
    cyz = syz / n - my[:, 0] * mz[:, 0]

    covariance = np.empty((n.size, 3, 3), dtype=np.float64)
    covariance[:, 0, 0] = cxx
    covariance[:, 1, 1] = cyy
    covariance[:, 2, 2] = czz
    covariance[:, 0, 1] = covariance[:, 1, 0] = cxy
    covariance[:, 0, 2] = covariance[:, 2, 0] = cxz
    covariance[:, 1, 2] = covariance[:, 2, 1] = cyz

    # eigvalsh returns ascending eigenvalues; lambda_min is the normal variance.
    eigenvalues = np.linalg.eigvalsh(covariance)
    thickness = np.sqrt(np.maximum(eigenvalues[:, 0], 0.0))
    thickness = thickness[np.isfinite(thickness)]
    if thickness.size == 0:
        return 0.0, 0.0, 0
    p50, p95 = np.percentile(thickness, [50.0, 95.0])
    return _finite_float(p50), _finite_float(p95), int(thickness.size)


def compute_geometry_quality(
    xyz: Any, labels: Any, voxel_m: float = DEFAULT_VOXEL_M
) -> Dict[str, Any]:
    """Compute road flatness/thickness and building facade ghosting metrics."""
    points = _coerce_xyz(xyz)
    labels_arr = _coerce_labels(labels, expected_count=points.shape[0])
    voxel_size = _coerce_voxel_m(voxel_m)
    z = points[:, 2]

    road_mask = labels_arr == 1
    road = points[road_mask]
    road_z = road[:, 2]
    p05, p50, p95 = _percentile_triplet(road_z)
    road_spans, road_cells = _lexsort_xy(
        road[:, 0], road[:, 1], road[:, 2], 1.0
    )
    road_local_p50 = _percentile(road_spans, 50.0)
    road_local_p95 = _percentile(road_spans, 95.0)

    facade_mask = (labels_arr == 2) & (z >= 1.0) & (z <= 6.5)
    facade = points[facade_mask]
    facade_p50, facade_p95, facade_cells = _facade_thickness(
        facade[:, 0], facade[:, 1], facade[:, 2], max_cells=3000
    )

    return {
        "voxel_m": voxel_size,
        "road_voxel_count": int(road.shape[0]),
        "road_z_mean_m": _mean(road_z),
        "road_z_std_m": _std(road_z),
        "road_z_p05_m": p05,
        "road_z_p50_m": p50,
        "road_z_p95_m": p95,
        "road_z_span_p95_p05_m": max(0.0, p95 - p05),
        "road_local_cells_evaluated": int(road_cells),
        "road_local_thickness_p50_m": road_local_p50,
        "road_local_thickness_p95_m": road_local_p95,
        "facade_voxel_count": int(facade.shape[0]),
        "facade_cells_evaluated": int(facade_cells),
        "facade_thickness_p50_m": facade_p50,
        "facade_thickness_p95_m": facade_p95,
    }


# ---------------------------------------------------------------------------
# Semantic purity
# ---------------------------------------------------------------------------

_HASH_X = np.uint64(73856093)
_HASH_Y = np.uint64(19349663)
_HASH_Z = np.uint64(83492791)


def _grid_keys(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    return (
        ix.astype(np.uint64, copy=False) * _HASH_X
        ^ iy.astype(np.uint64, copy=False) * _HASH_Y
        ^ iz.astype(np.uint64, copy=False) * _HASH_Z
    )


def compute_semantic_purity(
    xyz: Any, labels: Any, voxel_m: float = DEFAULT_VOXEL_M
) -> Dict[str, Any]:
    """Measure isolated labels and floating road outliers.

    Up to 200,000 known voxels are deterministically sampled.  A 64-bit integer
    grid hash is used to query six face neighbours without a Python voxel loop.
    """
    points = _coerce_xyz(xyz)
    labels_arr = _coerce_labels(labels, expected_count=points.shape[0])
    voxel_size = _coerce_voxel_m(voxel_m)

    known_mask = (labels_arr >= _KNOWN_LABEL_MIN) & (
        labels_arr <= _KNOWN_LABEL_MAX
    )
    known_indices = np.flatnonzero(known_mask)
    known_count = int(known_indices.size)

    isolated_count = 0
    sample_size = 0
    if known_count > 0:
        sample_size = int(min(200_000, known_count))
        positions = np.linspace(0, known_count - 1, sample_size).astype(np.int64)
        sample_indices = known_indices[positions]
        sample_labels = labels_arr[sample_indices]

        grid_xyz = np.floor(points[known_indices] / voxel_size).astype(np.int64)
        gx = grid_xyz[:, 0] - int(grid_xyz[:, 0].min())
        gy = grid_xyz[:, 1] - int(grid_xyz[:, 1].min())
        gz = grid_xyz[:, 2] - int(grid_xyz[:, 2].min())
        keys = _grid_keys(gx, gy, gz)
        order = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[order]
        sorted_labels = labels_arr[known_indices][order]

        sample_positions = positions
        sx = gx[sample_positions]
        sy = gy[sample_positions]
        sz = gz[sample_positions]
        neighbor_offsets = np.array(
            [
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ],
            dtype=np.int64,
        )
        neighbor_keys = _grid_keys(
            sx[:, None] + neighbor_offsets[None, :, 0],
            sy[:, None] + neighbor_offsets[None, :, 1],
            sz[:, None] + neighbor_offsets[None, :, 2],
        )
        insertion = np.searchsorted(sorted_keys, neighbor_keys)
        clipped = np.minimum(insertion, sorted_keys.size - 1)
        found = sorted_keys[clipped] == neighbor_keys
        same_label = sorted_labels[clipped] == sample_labels[:, None]
        same_neighbors = np.any(found & same_label, axis=1)
        isolated_count = int(np.count_nonzero(~same_neighbors))

    road_mask = labels_arr == 1
    road_z = points[road_mask, 2]
    if road_z.size:
        road_p50 = _percentile(road_z, 50.0)
        floating_threshold = road_p50 + 1.5
        floating_count = int(np.count_nonzero(road_z > floating_threshold))
    else:
        road_p50 = 0.0
        floating_threshold = None
        floating_count = 0

    return {
        "known_voxel_count": known_count,
        "purity_sample_size": int(sample_size),
        "isolated_label_voxels": int(isolated_count),
        "isolated_label_pct": _pct(isolated_count, sample_size),
        "road_voxel_count": int(road_z.size),
        "road_z_p50_m": float(road_p50),
        "floating_road_threshold_m": (
            float(floating_threshold) if floating_threshold is not None else None
        ),
        "floating_road_voxels": int(floating_count),
        "floating_road_pct": _pct(floating_count, road_z.size),
    }


# ---------------------------------------------------------------------------
# Trajectory CSV loading and alignment
# ---------------------------------------------------------------------------


_X_CANDIDATES = (
    "x",
    "est_x",
    "estimated_x",
    "position_x",
    "pos_x",
    "odom_x",
    "tx",
    "gt_x",
    "truth_x",
    "ref_x",
    "x_m",
    "lio_x_m",
    "lio_x",
    "map_x_m",
    "map_x",
    "fused_x_m",
    "fused_x",
    "uav_x_m",
    "uav_x",
)
_Y_CANDIDATES = (
    "y",
    "est_y",
    "estimated_y",
    "position_y",
    "pos_y",
    "odom_y",
    "ty",
    "gt_y",
    "truth_y",
    "ref_y",
    "y_m",
    "lio_y_m",
    "lio_y",
    "map_y_m",
    "map_y",
    "fused_y_m",
    "fused_y",
    "uav_y_m",
    "uav_y",
)
_Z_CANDIDATES = (
    "z",
    "est_z",
    "estimated_z",
    "position_z",
    "pos_z",
    "odom_z",
    "tz",
    "gt_z",
    "truth_z",
    "ref_z",
    "z_m",
    "lio_z_m",
    "lio_z",
    "map_z_m",
    "map_z",
    "fused_z_m",
    "fused_z",
    "uav_z_m",
    "uav_z",
)
_TIME_CANDIDATES = (
    "timestamp",
    "timestamp_s",
    "timestamp_sec",
    "stamp",
    "stamp_s",
    "stamp_sec",
    "header_stamp",
    "header_stamp_sec",
    "ros_time",
    "time",
    "time_s",
    "t",
    "sec",
    "secs",
    "timestamp_ns",
    "stamp_ns",
    "time_ns",
    "timestamp_us",
    "timestamp_ms",
)


def _normalise_header(value: str) -> str:
    value = value.replace("\ufeff", "").strip().lower()
    value = value.lstrip("#").strip()
    value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    return value


def _find_column(headers: Sequence[str], candidates: Sequence[str]) -> Optional[int]:
    for candidate in candidates:
        if candidate in headers:
            return headers.index(candidate)
    return None


def _timestamp_scale(column_name: str, values: np.ndarray) -> float:
    name = column_name.lower()
    if name.endswith("_ns") or "nanosec" in name:
        return 1.0e9
    if name.endswith("_us") or "microsec" in name:
        return 1.0e6
    if name.endswith("_ms") or "millisec" in name:
        return 1.0e3
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    reference = float(np.median(np.abs(finite)))
    if reference > 1.0e17:
        return 1.0e9
    if reference > 1.0e14:
        return 1.0e6
    if reference > 1.0e11:
        return 1.0e3
    return 1.0


def _read_csv_rows(path: Path) -> List[List[str]]:
    rows: List[List[str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw_row in csv.reader(handle):
            if not raw_row or not any(cell.strip() for cell in raw_row):
                continue
            row = list(raw_row)
            if row[0].lstrip().startswith("#"):
                if len(row) == 1:
                    continue
                row[0] = row[0].lstrip("#").strip()
            rows.append(row)
    if not rows:
        raise ValueError("trajectory CSV is empty: {}".format(path))
    return rows


def load_trajectory_csv(path: Any) -> Dict[str, Any]:
    """Read a trajectory CSV with automatic x/y/z and timestamp column naming."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError("trajectory CSV not found: {}".format(csv_path))

    rows = _read_csv_rows(csv_path)
    headers = [_normalise_header(cell) for cell in rows[0]]
    x_index = _find_column(headers, _X_CANDIDATES)
    y_index = _find_column(headers, _Y_CANDIDATES)
    z_index = _find_column(headers, _Z_CANDIDATES)
    if x_index is None or y_index is None or z_index is None:
        raise ValueError(
            "trajectory CSV must contain x/y/z or est_x/est_y/est_z columns "
            "(found: {})".format(", ".join(headers))
        )
    time_index = _find_column(headers, _TIME_CANDIDATES)

    xyz_values: List[Tuple[float, float, float]] = []
    time_values: List[float] = []
    for row in rows[1:]:
        needed = max(x_index, y_index, z_index, time_index if time_index is not None else 0)
        if len(row) <= needed:
            continue
        try:
            x = float(row[x_index])
            y = float(row[y_index])
            z = float(row[z_index])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        xyz_values.append((x, y, z))
        if time_index is not None:
            try:
                time_values.append(float(row[time_index]))
            except (TypeError, ValueError):
                time_values.append(float("nan"))

    if not xyz_values:
        raise ValueError("trajectory CSV has no finite xyz rows: {}".format(csv_path))

    xyz = np.asarray(xyz_values, dtype=np.float64)
    timestamps: Optional[np.ndarray]
    if time_index is not None:
        timestamps = np.asarray(time_values, dtype=np.float64)
        column_name = headers[time_index]
        timestamps = timestamps / _timestamp_scale(column_name, timestamps)
        # Preserve file order only when timestamps are not trustworthy.
        if np.all(np.isfinite(timestamps)):
            order = np.argsort(timestamps, kind="mergesort")
            timestamps = timestamps[order]
            xyz = xyz[order]
    else:
        timestamps = None
        column_name = None

    return {
        "xyz": xyz,
        "timestamps_s": timestamps,
        "timestamp_column": column_name,
        "columns": {
            "x": headers[x_index],
            "y": headers[y_index],
            "z": headers[z_index],
            "time": column_name,
        },
        "source": str(csv_path),
    }


def compute_trajectory_stats(
    xyz: Any, timestamps_s: Optional[Any] = None
) -> Dict[str, Any]:
    """Compute path length and altitude statistics, optionally with duration."""
    points = _coerce_xyz(xyz)
    count = int(points.shape[0])
    if count >= 2:
        deltas = np.diff(points, axis=0)
        segment_lengths = np.sqrt(np.sum(deltas * deltas, axis=1))
        total_length = _finite_float(np.sum(segment_lengths))
        horizontal_length = _finite_float(
            np.sum(np.sqrt(deltas[:, 0] ** 2 + deltas[:, 1] ** 2))
        )
    else:
        total_length = 0.0
        horizontal_length = 0.0

    z = points[:, 2]
    p05, p50, p95 = _percentile_triplet(z)
    duration = None
    if timestamps_s is not None:
        times = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
        finite = times[np.isfinite(times)]
        if finite.size >= 2:
            duration = _finite_float(np.max(finite) - np.min(finite))
            if duration < 0:
                duration = 0.0

    return {
        "n_points": count,
        "total_length_m": total_length,
        "horizontal_length_m": horizontal_length,
        "duration_s": duration,
        "altitude_mean_m": _mean(z),
        "altitude_median_m": p50,
        "cruise_altitude_m": p50,
        "altitude_std_m": _std(z),
        "altitude_min_m": _finite_float(np.min(z)) if z.size else 0.0,
        "altitude_max_m": _finite_float(np.max(z)) if z.size else 0.0,
        "altitude_p05_m": p05,
        "altitude_p95_m": p95,
    }


def compute_trajectory_alignment(
    est_xyz: Any,
    est_timestamps_s: Optional[Any],
    truth_xyz: Any,
    truth_timestamps_s: Optional[Any],
) -> Dict[str, Any]:
    """Interpolate truth at estimate timestamps and return RMSE metrics."""
    estimate = _coerce_xyz(est_xyz)
    truth = _coerce_xyz(truth_xyz)
    if est_timestamps_s is None or truth_timestamps_s is None:
        return {
            "matched_samples": 0,
            "error": "both trajectories require timestamps for interpolation",
            "xy_rmse_m": None,
            "z_rmse_m": None,
            "rmse_3d_m": None,
        }

    est_t = np.asarray(est_timestamps_s, dtype=np.float64).reshape(-1)
    truth_t = np.asarray(truth_timestamps_s, dtype=np.float64).reshape(-1)
    if est_t.size != estimate.shape[0] or truth_t.size != truth.shape[0]:
        return {
            "matched_samples": 0,
            "error": "timestamp count does not match xyz count",
            "xy_rmse_m": None,
            "z_rmse_m": None,
            "rmse_3d_m": None,
        }

    valid_est = np.isfinite(est_t)
    valid_truth = np.isfinite(truth_t)
    est_t = est_t[valid_est]
    estimate = estimate[valid_est]
    truth_t = truth_t[valid_truth]
    truth = truth[valid_truth]
    if est_t.size == 0 or truth_t.size == 0:
        return {
            "matched_samples": 0,
            "error": "no finite timestamps",
            "xy_rmse_m": None,
            "z_rmse_m": None,
            "rmse_3d_m": None,
        }

    truth_order = np.argsort(truth_t, kind="mergesort")
    truth_t = truth_t[truth_order]
    truth = truth[truth_order]
    unique_mask = np.concatenate(
        (np.array([True], dtype=bool), truth_t[1:] != truth_t[:-1])
    )
    truth_t = truth_t[unique_mask]
    truth = truth[unique_mask]

    in_range = (est_t >= truth_t[0]) & (est_t <= truth_t[-1])
    matched = int(np.count_nonzero(in_range))
    if matched == 0:
        return {
            "matched_samples": 0,
            "overlap_pct": 0.0,
            "error": "no overlapping timestamp range",
            "xy_rmse_m": None,
            "z_rmse_m": None,
            "rmse_3d_m": None,
        }

    target_t = est_t[in_range]
    target_xyz = estimate[in_range]
    interpolated = np.column_stack(
        [np.interp(target_t, truth_t, truth[:, axis]) for axis in range(3)]
    )
    errors = target_xyz - interpolated
    xy_rmse = _finite_float(np.sqrt(np.mean(errors[:, 0] ** 2 + errors[:, 1] ** 2)))
    z_rmse = _finite_float(np.sqrt(np.mean(errors[:, 2] ** 2)))
    rmse_3d = _finite_float(np.sqrt(np.mean(np.sum(errors * errors, axis=1))))

    return {
        "matched_samples": matched,
        "overlap_pct": _pct(matched, est_t.size),
        "xy_rmse_m": xy_rmse,
        "z_rmse_m": z_rmse,
        "rmse_3d_m": rmse_3d,
        "mean_xy_error_m": _finite_float(
            np.mean(np.sqrt(errors[:, 0] ** 2 + errors[:, 1] ** 2))
        ),
        "mean_z_error_m": _finite_float(np.mean(np.abs(errors[:, 2]))),
        "max_xy_error_m": _finite_float(
            np.max(np.sqrt(errors[:, 0] ** 2 + errors[:, 1] ** 2))
        ),
        "max_z_error_m": _finite_float(np.max(np.abs(errors[:, 2]))),
        "x_bias_m": _finite_float(np.mean(errors[:, 0])),
        "y_bias_m": _finite_float(np.mean(errors[:, 1])),
        "z_bias_m": _finite_float(np.mean(errors[:, 2])),
        "error": None,
    }


# ---------------------------------------------------------------------------
# Class metadata
# ---------------------------------------------------------------------------


def load_semantic_classes(path: Optional[Any] = None) -> List[Dict[str, Any]]:
    """Load class names while preserving the stable 0--8 id mapping."""
    definitions: Dict[int, Dict[str, Any]] = {
        class_id: {
            "id": class_id,
            "name": CLASS_NAMES[class_id],
            "key": CLASS_KEYS[class_id],
        }
        for class_id in range(9)
    }

    if path is None:
        class_path = DEFAULT_CLASSES_PATH
        strict = False
    else:
        class_path = Path(path)
        strict = True
    if not class_path.exists():
        if strict:
            raise FileNotFoundError("semantic classes JSON not found: {}".format(class_path))
        return [definitions[class_id] for class_id in range(9)]

    with class_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_classes: Iterable[Any]
    if isinstance(payload, Mapping) and "classes" in payload:
        raw_classes = payload["classes"]  # type: ignore[assignment]
    elif isinstance(payload, Mapping):
        raw_classes = payload.values()  # type: ignore[assignment]
    elif isinstance(payload, list):
        raw_classes = payload
    else:
        raise ValueError("semantic classes JSON must contain a 'classes' list")

    for item in raw_classes:
        if not isinstance(item, Mapping) or "id" not in item:
            continue
        try:
            class_id = int(item["id"])
        except (TypeError, ValueError):
            continue
        if class_id not in definitions:
            continue
        name = item.get("name_en") or item.get("name") or item.get("key")
        if name:
            definitions[class_id]["name"] = str(name)
        if item.get("key"):
            definitions[class_id]["key"] = str(item["key"])
        if item.get("color"):
            definitions[class_id]["color"] = str(item["color"])
        if item.get("name_zh"):
            definitions[class_id]["name_zh"] = str(item["name_zh"])

    return [definitions[class_id] for class_id in range(9)]


def _normalise_class_definitions(classes: Optional[Any]) -> List[Dict[str, Any]]:
    if classes is None:
        return load_semantic_classes()
    if isinstance(classes, (str, Path)):
        return load_semantic_classes(classes)
    if isinstance(classes, Mapping):
        if "classes" in classes:
            return _normalise_class_definitions(classes["classes"])
        # A mapping keyed by class id.
        class_list = []
        for class_id in range(9):
            item = classes.get(class_id, classes.get(str(class_id), {}))
            if isinstance(item, Mapping):
                merged = dict(item)
            else:
                merged = {"name": item}
            merged["id"] = class_id
            class_list.append(merged)
        return load_semantic_classes().copy() if not classes else _apply_class_overrides(
            class_list
        )
    if isinstance(classes, (list, tuple)):
        return _apply_class_overrides(classes)
    raise ValueError("classes must be a path, mapping or list")


def _apply_class_overrides(items: Iterable[Any]) -> List[Dict[str, Any]]:
    definitions = {
        item["id"]: dict(item) for item in load_semantic_classes()
    }
    for item in items:
        if not isinstance(item, Mapping) or "id" not in item:
            continue
        try:
            class_id = int(item["id"])
        except (TypeError, ValueError):
            continue
        if class_id not in definitions:
            continue
        name = item.get("name_en") or item.get("name") or item.get("key")
        if name:
            definitions[class_id]["name"] = str(name)
        if item.get("key"):
            definitions[class_id]["key"] = str(item["key"])
        if item.get("color"):
            definitions[class_id]["color"] = str(item["color"])
        if item.get("name_zh"):
            definitions[class_id]["name_zh"] = str(item["name_zh"])
    return [definitions[class_id] for class_id in range(9)]


# ---------------------------------------------------------------------------
# Evaluation aggregation
# ---------------------------------------------------------------------------


def _distribution_summary(values: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    if values is None:
        return None
    finite = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {"count": 0, "mean": 0.0, "p05": 0.0, "p50": 0.0, "p95": 0.0}
    p05, p50, p95 = np.percentile(finite, [5.0, 50.0, 95.0])
    return {
        "count": int(finite.size),
        "mean": _mean(finite),
        "p05": _finite_float(p05),
        "p50": _finite_float(p50),
        "p95": _finite_float(p95),
    }


def _map_bounds(points: np.ndarray) -> Dict[str, Optional[float]]:
    if points.shape[0] == 0:
        return {
            "x_min": None,
            "x_max": None,
            "y_min": None,
            "y_max": None,
            "z_min": None,
            "z_max": None,
        }
    return {
        "x_min": _finite_float(np.min(points[:, 0])),
        "x_max": _finite_float(np.max(points[:, 0])),
        "y_min": _finite_float(np.min(points[:, 1])),
        "y_max": _finite_float(np.max(points[:, 1])),
        "z_min": _finite_float(np.min(points[:, 2])),
        "z_max": _finite_float(np.max(points[:, 2])),
    }


def evaluate_map(
    data: Optional[Any] = None,
    labels: Optional[Any] = None,
    *,
    confidence: Optional[Any] = None,
    observation_counts: Optional[Any] = None,
    point_counts: Optional[Any] = None,
    voxel_m: Optional[float] = None,
    fusion_log: Optional[Any] = None,
    trajectory_csv: Optional[Any] = None,
    truth_trajectory_csv: Optional[Any] = None,
    classes: Optional[Any] = None,
    classes_json: Optional[Any] = None,
    map_data: Optional[Any] = None,
    map_npz: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run the complete offline evaluation and return a JSON-safe report dict.

    ``data`` may be a loaded map dict, an ``.npz`` path, or an xyz array when
    ``labels`` is supplied.  ``map_data`` / ``map_npz`` are accepted aliases for
    convenience in scripts.
    """
    source_path: Optional[str] = None
    label_key = None
    if data is None:
        data = map_data if map_data is not None else map_npz

    if labels is None:
        if isinstance(data, (str, Path)):
            loaded = load_semantic_map_npz(data)
            source_path = loaded.get("source")
            label_key = loaded.get("label_key")
            points = loaded["xyz"]
            label_values = loaded["labels"]
            if confidence is None:
                confidence = loaded.get("confidence")
            if observation_counts is None:
                observation_counts = loaded.get("observation_counts")
            if point_counts is None:
                point_counts = loaded.get("point_counts")
            if voxel_m is None:
                voxel_m = loaded.get("voxel_m")
        elif isinstance(data, Mapping):
            points = _coerce_xyz(data.get("xyz"))
            label_values = _coerce_labels(
                data.get("labels", data.get("label")), expected_count=points.shape[0]
            )
            source_path = str(data["source"]) if data.get("source") else None
            label_key = "labels" if "labels" in data else ("label" if "label" in data else None)
            if confidence is None:
                confidence = data.get("confidence")
            if observation_counts is None:
                observation_counts = data.get("observation_counts")
            if point_counts is None:
                point_counts = data.get("point_counts")
            if voxel_m is None:
                voxel_m = data.get("voxel_m")
        else:
            raise ValueError("data must be an .npz path or a loaded map dict")
    else:
        points = _coerce_xyz(data)
        label_values = _coerce_labels(labels, expected_count=points.shape[0])

    voxel_size = _coerce_voxel_m(voxel_m)
    confidence_values = None
    if confidence is not None:
        confidence_arr = np.asarray(confidence, dtype=np.float64).reshape(-1)
        if confidence_arr.size != points.shape[0]:
            raise ValueError("confidence length does not match xyz length")
        confidence_values = confidence_arr
    observation_values = None
    if observation_counts is not None:
        observation_arr = np.asarray(observation_counts, dtype=np.float64).reshape(-1)
        if observation_arr.size != points.shape[0]:
            raise ValueError("observation_counts length does not match xyz length")
        observation_values = observation_arr
    point_count_values = None
    if point_counts is not None:
        point_arr = np.asarray(point_counts, dtype=np.float64).reshape(-1)
        if point_arr.size != points.shape[0]:
            raise ValueError("point_counts length does not match xyz length")
        point_count_values = point_arr

    if classes is None:
        class_definitions = load_semantic_classes(classes_json)
    else:
        class_definitions = _normalise_class_definitions(classes)

    coverage = compute_height_stratified_coverage(points, label_values)
    geometry = compute_geometry_quality(points, label_values, voxel_size)
    purity = compute_semantic_purity(points, label_values, voxel_size)

    fusion = parse_fusion_log(fusion_log) if fusion_log is not None else None

    trajectory_stats = None
    alignment = None
    if trajectory_csv is not None:
        trajectory = load_trajectory_csv(trajectory_csv)
        trajectory_stats = compute_trajectory_stats(
            trajectory["xyz"], trajectory["timestamps_s"]
        )
        trajectory_stats["source"] = trajectory["source"]
        trajectory_stats["columns"] = trajectory["columns"]
        if truth_trajectory_csv is not None:
            truth = load_trajectory_csv(truth_trajectory_csv)
            alignment = compute_trajectory_alignment(
                trajectory["xyz"],
                trajectory["timestamps_s"],
                truth["xyz"],
                truth["timestamps_s"],
            )
            alignment["source"] = str(Path(truth_trajectory_csv))
    elif truth_trajectory_csv is not None:
        raise ValueError("--truth-trajectory-csv requires --trajectory-csv")

    map_block: Dict[str, Any] = {
        "voxel_count": int(points.shape[0]),
        "voxel_m": voxel_size,
        "source": source_path,
        "label_key": label_key,
        "bounds_m": _map_bounds(points),
    }
    if confidence_values is not None:
        map_block["confidence"] = _distribution_summary(confidence_values)
    if observation_values is not None:
        map_block["observation_counts"] = _distribution_summary(observation_values)
    if point_count_values is not None:
        map_block["point_counts"] = _distribution_summary(point_count_values)

    overall = coverage["overall"]
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "map": map_block,
        "classes": class_definitions,
        "height_stratified_coverage": coverage,
        "geometry_quality": geometry,
        "semantic_purity": purity,
        "fusion_log": fusion,
        "trajectory": trajectory_stats,
        "trajectory_alignment": alignment,
        "summary": {
            "voxel_count": map_block["voxel_count"],
            "labeled_pct": overall["labeled_pct"],
            "unknown_pct": overall["unknown_pct"],
            "road_local_thickness_p95_m": geometry["road_local_thickness_p95_m"],
            "facade_thickness_p95_m": geometry["facade_thickness_p95_m"],
            "isolated_label_pct": purity["isolated_label_pct"],
            "floating_road_pct": purity["floating_road_pct"],
            "trajectory_length_m": (
                trajectory_stats["total_length_m"] if trajectory_stats else None
            ),
            "xy_rmse_m": (
                alignment.get("xy_rmse_m") if alignment is not None else None
            ),
        },
    }
    return report


# ---------------------------------------------------------------------------
# Before / after comparison
# ---------------------------------------------------------------------------

_COMPARISON_METRICS: Tuple[Tuple[str, str, str, str], ...] = (
    ("Map voxels", "map.voxel_count", "count", "neutral"),
    ("Overall labeled coverage (%)", "height_stratified_coverage.overall.labeled_pct", "float", "higher"),
    ("Overall unknown share (%)", "height_stratified_coverage.overall.unknown_pct", "float", "lower"),
    ("Ground labeled coverage (%)", "height_stratified_coverage.ground_le_2p5m.labeled_pct", "float", "higher"),
    ("Facade labeled coverage (%)", "height_stratified_coverage.facade_2p5_to_6p9m.labeled_pct", "float", "higher"),
    ("Roof labeled coverage (%)", "height_stratified_coverage.roof_gt_6p9m.labeled_pct", "float", "higher"),
    ("Road z std (m)", "geometry_quality.road_z_std_m", "float", "lower"),
    ("Road z span p95-p05 (m)", "geometry_quality.road_z_span_p95_p05_m", "float", "lower"),
    ("Road local thickness p50 (m)", "geometry_quality.road_local_thickness_p50_m", "float", "lower"),
    ("Road local thickness p95 (m)", "geometry_quality.road_local_thickness_p95_m", "float", "lower"),
    ("Facade thickness p50 (m)", "geometry_quality.facade_thickness_p50_m", "float", "lower"),
    ("Facade thickness p95 (m)", "geometry_quality.facade_thickness_p95_m", "float", "lower"),
    ("Isolated label share (%)", "semantic_purity.isolated_label_pct", "float", "lower"),
    ("Floating road share (%)", "semantic_purity.floating_road_pct", "float", "lower"),
    ("Reassemble count", "fusion_log.reassemble_count", "count", "neutral"),
    ("Mean reassemble time (ms)", "fusion_log.mean_reassemble_ms", "float", "lower"),
    ("Max reassemble time (ms)", "fusion_log.max_reassemble_ms", "float", "lower"),
    ("Scan dropped total", "fusion_log.scan_dropped_total", "count", "lower"),
    ("Semantic skipped count", "fusion_log.semantic_skipped_count", "count", "lower"),
    ("Motion-gated scans", "fusion_log.motion_gated_scans", "count", "lower"),
    ("Trajectory length (m)", "trajectory.total_length_m", "float", "neutral"),
    ("Cruise altitude median (m)", "trajectory.altitude_median_m", "float", "neutral"),
    ("XY RMSE (m)", "trajectory_alignment.xy_rmse_m", "float", "lower"),
    ("Z RMSE (m)", "trajectory_alignment.z_rmse_m", "float", "lower"),
    ("3D RMSE (m)", "trajectory_alignment.rmse_3d_m", "float", "lower"),
)


def _lookup_path(report: Mapping[str, Any], path: str) -> Any:
    current: Any = report
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _as_finite_number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def build_comparison(
    current_report: Mapping[str, Any], baseline_report: Mapping[str, Any]
) -> List[Dict[str, Any]]:
    """Return Before/After rows for metrics present in both reports."""
    rows: List[Dict[str, Any]] = []
    for label, path, kind, direction in _COMPARISON_METRICS:
        before = _as_finite_number(_lookup_path(baseline_report, path))
        after = _as_finite_number(_lookup_path(current_report, path))
        if before is None or after is None:
            continue
        delta = after - before
        delta_pct = None if before == 0.0 else (delta / abs(before)) * 100.0
        improved: Optional[bool]
        if direction == "lower":
            improved = delta < 0.0
        elif direction == "higher":
            improved = delta > 0.0
        else:
            improved = None
        rows.append(
            {
                "metric": label,
                "path": path,
                "kind": kind,
                "direction": direction,
                "before": before,
                "after": after,
                "delta": delta,
                "delta_pct": delta_pct,
                "improved": improved,
            }
        )
    return rows


def compare_reports(
    current_report: Mapping[str, Any], baseline_report: Mapping[str, Any]
) -> List[Dict[str, Any]]:
    """Alias for :func:`build_comparison`."""
    return build_comparison(current_report, baseline_report)


def load_json_report(path: Any) -> Dict[str, Any]:
    report_path = Path(path)
    if not report_path.exists():
        raise FileNotFoundError("comparison JSON not found: {}".format(report_path))
    with report_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError("comparison JSON must contain an object")
    return dict(payload)


def _format_number(value: Any, kind: str = "float") -> str:
    number = _as_finite_number(value)
    if number is None:
        return "—"
    if kind == "count":
        return "{:,.0f}".format(number)
    if abs(number) >= 1000:
        return "{:,.1f}".format(number)
    if abs(number) >= 100:
        return "{:.1f}".format(number)
    if abs(number) >= 1:
        return "{:.3f}".format(number)
    return "{:.4f}".format(number)


def _format_delta(value: Any, kind: str = "float") -> str:
    number = _as_finite_number(value)
    if number is None:
        return "—"
    formatted = _format_number(number, kind)
    if number > 0:
        return "+" + formatted
    return formatted


def format_comparison_text(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render a compact terminal Before/After table."""
    lines = [
        "Before vs After (baseline -> current)",
        "{:<34} {:>13} {:>13} {:>13} {:>11}".format(
            "Metric", "Before", "After", "Delta", "Delta %"
        ),
        "-" * 90,
    ]
    if not rows:
        lines.append(
            "{:<34} {:>13} {:>13} {:>13} {:>11}".format(
                "(no comparable numeric metrics)", "—", "—", "—", "—"
            )
        )
        return "\n".join(lines)
    for row in rows:
        kind = str(row.get("kind", "float"))
        delta_pct = _as_finite_number(row.get("delta_pct"))
        delta_pct_text = "—" if delta_pct is None else "{:+.2f}%".format(delta_pct)
        lines.append(
            "{:<34} {:>13} {:>13} {:>13} {:>11}".format(
                str(row["metric"])[:34],
                _format_number(row["before"], kind),
                _format_number(row["after"], kind),
                _format_delta(row["delta"], kind),
                delta_pct_text,
            )
        )
    return "\n".join(lines)


def format_comparison_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render a Markdown Before/After table."""
    lines = [
        "| Metric | Before | After | Delta | Delta % |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    if not rows:
        lines.append("| _(no comparable numeric metrics)_ | — | — | — | — |")
        return "\n".join(lines)
    for row in rows:
        kind = str(row.get("kind", "float"))
        delta_pct = _as_finite_number(row.get("delta_pct"))
        lines.append(
            "| {} | {} | {} | {} | {} |".format(
                row["metric"],
                _format_number(row["before"], kind),
                _format_number(row["after"], kind),
                _format_delta(row["delta"], kind),
                "—" if delta_pct is None else "{:+.2f}%".format(delta_pct),
            )
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def _class_count(block: Mapping[str, Any], class_id: int) -> int:
    counts = block.get("class_counts", {})
    if isinstance(counts, Mapping):
        value = counts.get(class_id, counts.get(str(class_id), 0))
        return int(value or 0)
    return 0


def render_markdown(
    report: Mapping[str, Any], comparison_rows: Optional[Sequence[Mapping[str, Any]]] = None
) -> str:
    """Render a concise Markdown report suitable for a delivery README."""
    map_block = report.get("map", {})
    coverage = report.get("height_stratified_coverage", {})
    geometry = report.get("geometry_quality", {})
    purity = report.get("semantic_purity", {})
    fusion = report.get("fusion_log")
    trajectory = report.get("trajectory")
    alignment = report.get("trajectory_alignment")
    classes = report.get("classes", [])

    lines: List[str] = [
        "# Low-altitude 3D semantic map evaluation",
        "",
        "_Generated by `{}` at {}._".format(
            report.get("tool", TOOL_NAME), report.get("generated_at", "unknown")
        ),
        "",
        "## Map summary",
        "",
        "| Property | Value |",
        "| --- | --- |",
        "| Map file | `{}` |".format(map_block.get("source") or "—"),
        "| Voxels | {} |".format(_format_number(map_block.get("voxel_count"), "count")),
        "| Voxel size | {} m |".format(_format_number(map_block.get("voxel_m"), "float")),
    ]
    bounds = map_block.get("bounds_m", {}) or {}
    if bounds.get("x_min") is not None:
        lines.append(
            "| Bounds x / y / z (m) | {:.2f} … {:.2f} / {:.2f} … {:.2f} / {:.2f} … {:.2f} |".format(
                bounds["x_min"],
                bounds["x_max"],
                bounds["y_min"],
                bounds["y_max"],
                bounds["z_min"],
                bounds["z_max"],
            )
        )
    lines.extend(
        [
            "| Labeled / Unknown | {} / {} |".format(
                _format_number(coverage.get("overall", {}).get("labeled_voxels"), "count"),
                _format_number(coverage.get("overall", {}).get("unknown_voxels"), "count"),
            ),
            "| Labeled / Unknown share | {:.2f}% / {:.2f}% |".format(
                _finite_float(coverage.get("overall", {}).get("labeled_pct")),
                _finite_float(coverage.get("overall", {}).get("unknown_pct")),
            ),
            "",
            "## Height-stratified coverage",
            "",
            "| Layer | Voxels | Labeled | Unknown | Labeled % | Unknown % |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    layer_labels = (
        ("overall", "Overall"),
        ("ground_le_2p5m", "Ground (z ≤ 2.5 m)"),
        ("facade_2p5_to_6p9m", "Facade (2.5 < z ≤ 6.9 m)"),
        ("roof_gt_6p9m", "Roof (z > 6.9 m)"),
    )
    for key, label in layer_labels:
        block = coverage.get(key, {})
        lines.append(
            "| {} | {} | {} | {} | {:.2f} | {:.2f} |".format(
                label,
                _format_number(block.get("voxel_count"), "count"),
                _format_number(block.get("labeled_voxels"), "count"),
                _format_number(block.get("unknown_voxels"), "count"),
                _finite_float(block.get("labeled_pct")),
                _finite_float(block.get("unknown_pct")),
            )
        )

    lines.extend(
        [
            "",
            "## Per-class distribution",
            "",
            "| Class | Overall | Ground | Facade | Roof | Overall % |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    class_names = {
        int(item.get("id", index)): str(item.get("name", CLASS_NAMES.get(index, "Class")))
        for index, item in enumerate(classes)
        if isinstance(item, Mapping) and "id" in item
    }
    for class_id in range(9):
        overall_block = coverage.get("overall", {})
        class_pct = overall_block.get("class_pct", {})
        if isinstance(class_pct, Mapping):
            pct_value = class_pct.get(class_id, class_pct.get(str(class_id), 0.0))
        else:
            pct_value = 0.0
        lines.append(
            "| {} ({}) | {} | {} | {} | {} | {:.2f} |".format(
                class_names.get(class_id, CLASS_NAMES[class_id]),
                class_id,
                _format_number(_class_count(overall_block, class_id), "count"),
                _format_number(_class_count(coverage.get("ground_le_2p5m", {}), class_id), "count"),
                _format_number(_class_count(coverage.get("facade_2p5_to_6p9m", {}), class_id), "count"),
                _format_number(_class_count(coverage.get("roof_gt_6p9m", {}), class_id), "count"),
                _finite_float(pct_value),
            )
        )

    lines.extend(
        [
            "",
            "## Geometry quality",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            "| Road voxels | {} |".format(_format_number(geometry.get("road_voxel_count"), "count")),
            "| Road z mean / std (m) | {} / {} |".format(
                _format_number(geometry.get("road_z_mean_m")),
                _format_number(geometry.get("road_z_std_m")),
            ),
            "| Road z p05 / p50 / p95 (m) | {} / {} / {} |".format(
                _format_number(geometry.get("road_z_p05_m")),
                _format_number(geometry.get("road_z_p50_m")),
                _format_number(geometry.get("road_z_p95_m")),
            ),
            "| Road z span p95-p05 (m) | {} |".format(
                _format_number(geometry.get("road_z_span_p95_p05_m"))
            ),
            "| Road local thickness p50 / p95 (m) | {} / {} |".format(
                _format_number(geometry.get("road_local_thickness_p50_m")),
                _format_number(geometry.get("road_local_thickness_p95_m")),
            ),
            "| Road local cells (≥ 5 voxels) | {} |".format(
                _format_number(geometry.get("road_local_cells_evaluated"), "count")
            ),
            "| Facade voxels (1.0 ≤ z ≤ 6.5 m) | {} |".format(
                _format_number(geometry.get("facade_voxel_count"), "count")
            ),
            "| Facade thickness p50 / p95 (m) | {} / {} |".format(
                _format_number(geometry.get("facade_thickness_p50_m")),
                _format_number(geometry.get("facade_thickness_p95_m")),
            ),
            "| Facade cells evaluated | {} |".format(
                _format_number(geometry.get("facade_cells_evaluated"), "count")
            ),
            "",
            "## Semantic purity",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            "| Known voxels | {} |".format(_format_number(purity.get("known_voxel_count"), "count")),
            "| Purity sample size | {} |".format(_format_number(purity.get("purity_sample_size"), "count")),
            "| Isolated label voxels / share | {} / {:.2f}% |".format(
                _format_number(purity.get("isolated_label_voxels"), "count"),
                _finite_float(purity.get("isolated_label_pct")),
            ),
            "| Road p50 height (m) | {} |".format(_format_number(purity.get("road_z_p50_m"))),
            "| Floating road voxels / share | {} / {:.2f}% |".format(
                _format_number(purity.get("floating_road_voxels"), "count"),
                _finite_float(purity.get("floating_road_pct")),
            ),
        ]
    )

    lines.extend(["", "## Live fusion log", ""])
    if fusion:
        lines.extend(
            [
                "| Metric | Value |",
                "| --- | ---: |",
                "| Reassembles | {} |".format(_format_number(fusion.get("reassemble_count"), "count")),
                "| Reassemble time mean / max (ms) | {} / {} |".format(
                    _format_number(fusion.get("mean_reassemble_ms")),
                    _format_number(fusion.get("max_reassemble_ms")),
                ),
                "| Dropped scans (`total_rejected`) | {} |".format(
                    _format_number(fusion.get("scan_dropped_total"), "count")
                ),
                "| Skipped semantic frames | {} |".format(
                    _format_number(fusion.get("semantic_skipped_count"), "count")
                ),
                "| Motion-gated scans | {} |".format(
                    _format_number(fusion.get("motion_gated_scans"), "count")
                ),
            ]
        )
    else:
        lines.append("_No fusion log supplied._")

    lines.extend(["", "## Trajectory", ""])
    if trajectory:
        lines.extend(
            [
                "| Metric | Value |",
                "| --- | ---: |",
                "| Points | {} |".format(_format_number(trajectory.get("n_points"), "count")),
                "| 3D length (m) | {} |".format(_format_number(trajectory.get("total_length_m"))),
                "| Horizontal length (m) | {} |".format(
                    _format_number(trajectory.get("horizontal_length_m"))
                ),
                "| Duration (s) | {} |".format(_format_number(trajectory.get("duration_s"))),
                "| Cruise altitude median (m) | {} |".format(
                    _format_number(trajectory.get("altitude_median_m"))
                ),
                "| Altitude range (m) | {} … {} |".format(
                    _format_number(trajectory.get("altitude_min_m")),
                    _format_number(trajectory.get("altitude_max_m")),
                ),
                "",
                "## Trajectory alignment",
                "",
            ]
        )
        if alignment and alignment.get("error") is None:
            lines.extend(
                [
                    "| Metric | Value |",
                    "| --- | ---: |",
                    "| Matched samples | {} |".format(
                        _format_number(alignment.get("matched_samples"), "count")
                    ),
                    "| XY RMSE (m) | {} |".format(_format_number(alignment.get("xy_rmse_m"))),
                    "| Z RMSE (m) | {} |".format(_format_number(alignment.get("z_rmse_m"))),
                    "| 3D RMSE (m) | {} |".format(_format_number(alignment.get("rmse_3d_m"))),
                    "| Max XY / Z error (m) | {} / {} |".format(
                        _format_number(alignment.get("max_xy_error_m")),
                        _format_number(alignment.get("max_z_error_m")),
                    ),
                ]
            )
        else:
            lines.append(
                "_Alignment unavailable: {}._".format(
                    (alignment or {}).get("error", "no truth trajectory supplied")
                )
            )
    else:
        lines.append("_No trajectory CSV supplied._")

    if comparison_rows is not None:
        lines.extend(
            [
                "",
                "## Before vs After",
                "",
                format_comparison_markdown(comparison_rows),
            ]
        )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Terminal output and CLI
# ---------------------------------------------------------------------------


def print_terminal_summary(
    report: Mapping[str, Any], comparison_rows: Optional[Sequence[Mapping[str, Any]]] = None
) -> None:
    map_block = report.get("map", {})
    coverage = report.get("height_stratified_coverage", {})
    geometry = report.get("geometry_quality", {})
    purity = report.get("semantic_purity", {})
    fusion = report.get("fusion_log")
    trajectory = report.get("trajectory")
    alignment = report.get("trajectory_alignment")

    print("=" * 78)
    print("Low-altitude 3D semantic map evaluation")
    print("=" * 78)
    print("Map        : {}".format(map_block.get("source") or "—"))
    print(
        "Voxels     : {} @ {} m".format(
            _format_number(map_block.get("voxel_count"), "count"),
            _format_number(map_block.get("voxel_m")),
        )
    )
    overall = coverage.get("overall", {})
    print(
        "Coverage   : labeled {:.2f}% / unknown {:.2f}%".format(
            _finite_float(overall.get("labeled_pct")),
            _finite_float(overall.get("unknown_pct")),
        )
    )
    for key, label in (
        ("ground_le_2p5m", "  Ground (z<=2.5m)"),
        ("facade_2p5_to_6p9m", "  Facade (2.5<z<=6.9m)"),
        ("roof_gt_6p9m", "  Roof (z>6.9m)"),
    ):
        block = coverage.get(key, {})
        print(
            "{}: {} voxels, labeled {:.2f}%, unknown {:.2f}%".format(
                label,
                _format_number(block.get("voxel_count"), "count"),
                _finite_float(block.get("labeled_pct")),
                _finite_float(block.get("unknown_pct")),
            )
        )
    print(
        "Road       : z std {} m, z span p95-p05 {} m".format(
            _format_number(geometry.get("road_z_std_m")),
            _format_number(geometry.get("road_z_span_p95_p05_m")),
        )
    )
    print(
        "             local thickness p50/p95 {} / {} m".format(
            _format_number(geometry.get("road_local_thickness_p50_m")),
            _format_number(geometry.get("road_local_thickness_p95_m")),
        )
    )
    print(
        "Facade     : thickness p50/p95 {} / {} m ({} cells)".format(
            _format_number(geometry.get("facade_thickness_p50_m")),
            _format_number(geometry.get("facade_thickness_p95_m")),
            _format_number(geometry.get("facade_cells_evaluated"), "count"),
        )
    )
    print(
        "Purity     : isolated {}%, floating road {}%".format(
            _format_number(purity.get("isolated_label_pct")),
            _format_number(purity.get("floating_road_pct")),
        )
    )
    if fusion:
        print(
            "Fusion     : {} reassembles, mean/max {} / {} ms, dropped {}, skipped {}, gated {}".format(
                _format_number(fusion.get("reassemble_count"), "count"),
                _format_number(fusion.get("mean_reassemble_ms")),
                _format_number(fusion.get("max_reassemble_ms")),
                _format_number(fusion.get("scan_dropped_total"), "count"),
                _format_number(fusion.get("semantic_skipped_count"), "count"),
                _format_number(fusion.get("motion_gated_scans"), "count"),
            )
        )
    if trajectory:
        print(
            "Trajectory : {} m, cruise altitude {} m".format(
                _format_number(trajectory.get("total_length_m")),
                _format_number(trajectory.get("altitude_median_m")),
            )
        )
    if alignment and alignment.get("error") is None:
        print(
            "Alignment  : XY/Z/3D RMSE {} / {} / {} m".format(
                _format_number(alignment.get("xy_rmse_m")),
                _format_number(alignment.get("z_rmse_m")),
                _format_number(alignment.get("rmse_3d_m")),
            )
        )
    elif alignment and alignment.get("error"):
        print("Alignment  : {}".format(alignment.get("error")))
    if comparison_rows is not None:
        print("")
        print(format_comparison_text(comparison_rows))
    print("=" * 78)


def write_json_report(report: Mapping[str, Any], path: Any) -> None:
    output_path = Path(path)
    if output_path.parent and not output_path.parent.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(report),
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        handle.write("\n")


def write_markdown_report(
    report: Mapping[str, Any],
    path: Any,
    comparison_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> None:
    output_path = Path(path)
    if output_path.parent and not output_path.parent.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(render_markdown(report, comparison_rows))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline quantitative evaluation for low-altitude 3D semantic maps "
            "(no ROS dependency)."
        )
    )
    parser.add_argument("--map-npz", required=True, type=Path, help="semantic map .npz")
    parser.add_argument("--fusion-log", type=Path, default=None, help="live_semantic_fusion.py log")
    parser.add_argument("--trajectory-csv", type=Path, default=None, help="estimated trajectory CSV")
    parser.add_argument(
        "--truth-trajectory-csv",
        type=Path,
        default=None,
        help="ground-truth trajectory CSV (requires --trajectory-csv)",
    )
    parser.add_argument(
        "--classes-json",
        type=Path,
        default=None,
        help="semantic class JSON (default: {})".format(DEFAULT_CLASSES_PATH),
    )
    parser.add_argument("--output-json", type=Path, default=None, help="write JSON report")
    parser.add_argument("--output-md", type=Path, default=None, help="write Markdown report")
    parser.add_argument("--compare-json", type=Path, default=None, help="baseline JSON report")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        map_data = load_semantic_map_npz(args.map_npz)
        class_definitions = load_semantic_classes(args.classes_json)
        report = evaluate_map(
            map_data,
            classes=class_definitions,
            fusion_log=args.fusion_log,
            trajectory_csv=args.trajectory_csv,
            truth_trajectory_csv=args.truth_trajectory_csv,
        )
        comparison_rows = None
        if args.compare_json is not None:
            baseline = load_json_report(args.compare_json)
            comparison_rows = build_comparison(report, baseline)

        if args.output_json is not None:
            write_json_report(report, args.output_json)
        if args.output_md is not None:
            write_markdown_report(report, args.output_md, comparison_rows)
        print_terminal_summary(report, comparison_rows)
        return 0
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        print("[{}] ERROR: {}".format(TOOL_NAME, exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())