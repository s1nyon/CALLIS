#!/usr/bin/env python3
"""Extract compact Unknown-space hole clusters from a 3-D semantic voxel map.

The module intentionally depends only on NumPy and the Python standard library.
It is suitable for large (multi-million point) XYZ/label arrays: all per-point
operations are vectorised, while Python loops are limited to the much smaller
coarse-cell graph and a small number of output clusters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


CLASS_ID_NAMES = {
    0: "unknown",
    1: "road",
    2: "building",
    3: "vegetation",
    4: "grass",
    5: "sidewalk",
    6: "terrain",
    7: "vehicle",
    8: "other",
}

_LAYER_NAMES: Tuple[str, str, str] = ("ground", "facade", "roof")

# All 26 neighbours in a 3-D grid.
_NEIGHBOUR_OFFSETS: Tuple[Tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
)

# Used both for the 1-neighbourhood context query and for sparse fallbacks.
_NEIGHBOUR_OFFSETS_27 = np.asarray(
    [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=np.int64,
)


def _empty_layer_stats() -> Dict[str, Any]:
    return {"total": 0, "known": 0, "unknown": 0, "known_pct": 0.0}


def _known_pct(known: int, total: int) -> float:
    return (100.0 * float(known) / float(total)) if total else 0.0


def _coerce_roi(value: Any) -> Optional[Tuple[float, float, float, float]]:
    """Accept a 4-sequence or a common x_min/x_max/y_min/y_max mapping."""
    if value is None:
        return None

    if isinstance(value, Mapping):
        try:
            raw = (
                value["x_min"],
                value["x_max"],
                value["y_min"],
                value["y_max"],
            )
        except KeyError:
            # Tolerate the compact spelling occasionally used in JSON files.
            try:
                raw = (value["xmin"], value["xmax"], value["ymin"], value["ymax"])
            except KeyError as exc:
                raise ValueError(
                    "roi_bounds_xy_m mapping must contain x_min/x_max/y_min/y_max"
                ) from exc
    else:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValueError("roi_xy must be a four-element sequence or mapping")
        raw = tuple(value)

    if len(raw) != 4:
        raise ValueError("roi_xy must contain exactly four values")

    x_min, x_max, y_min, y_max = (float(v) for v in raw)
    if not np.all(np.isfinite((x_min, x_max, y_min, y_max))):
        raise ValueError("roi_xy values must be finite")

    # Keep the extraction well-defined if a hand-written config swaps min/max.
    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if y_min > y_max:
        y_min, y_max = y_max, y_min
    return (x_min, x_max, y_min, y_max)


@dataclass
class HoleExtractorConfig:
    coarse_res_m: float = 1.5
    min_unknown_voxels: int = 350
    max_cluster_span_m: float = 28.0
    max_holes: int = 24
    z_min_m: float = -1.5
    z_max_m: float = 25.0
    ground_max_z_m: float = 2.5
    facade_max_z_m: float = 6.9
    roi_xy: Optional[Tuple[float, float, float, float]] = None

    def __post_init__(self) -> None:
        self.coarse_res_m = float(self.coarse_res_m)
        self.min_unknown_voxels = int(self.min_unknown_voxels)
        self.max_cluster_span_m = float(self.max_cluster_span_m)
        self.max_holes = int(self.max_holes)
        self.z_min_m = float(self.z_min_m)
        self.z_max_m = float(self.z_max_m)
        self.ground_max_z_m = float(self.ground_max_z_m)
        self.facade_max_z_m = float(self.facade_max_z_m)
        self.roi_xy = _coerce_roi(self.roi_xy)

        if not np.isfinite(self.coarse_res_m) or self.coarse_res_m <= 0.0:
            raise ValueError("coarse_res_m must be finite and > 0")
        if not np.isfinite(self.max_cluster_span_m) or self.max_cluster_span_m <= 0.0:
            raise ValueError("max_cluster_span_m must be finite and > 0")
        if self.min_unknown_voxels < 0:
            raise ValueError("min_unknown_voxels must be >= 0")
        if self.max_holes < 0:
            raise ValueError("max_holes must be >= 0")
        if not np.isfinite((self.z_min_m, self.z_max_m)).all():
            raise ValueError("z bounds must be finite")

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> "HoleExtractorConfig":
        """Build a config from a flat dict or an ``active_recon.json`` dict.

        In the nested form, extraction parameters live under ``hole_extraction``
        while the ROI may be supplied there or at top level as
        ``roi_bounds_xy_m``. Unknown keys are ignored.
        """
        if cfg is None:
            return cls()
        if not isinstance(cfg, Mapping):
            raise TypeError("cfg must be a mapping")

        section = cfg.get("hole_extraction")
        if not isinstance(section, Mapping):
            section = {}

        def pick(name: str, default: Any) -> Any:
            value = section.get(name)
            if value is not None:
                return value
            value = cfg.get(name)
            if value is not None:
                return value
            return default

        roi = section.get("roi_xy")
        if roi is None:
            roi = section.get("roi_bounds_xy_m")
        if roi is None:
            roi = cfg.get("roi_bounds_xy_m")
        if roi is None:
            roi = cfg.get("roi_xy")

        thresholds = section.get("layer_thresholds_m")
        if not isinstance(thresholds, Mapping):
            thresholds = {}

        ground_max_z = pick(
            "ground_max_z_m",
            thresholds.get("ground_max_z", cls.ground_max_z_m),
        )
        facade_max_z = pick(
            "facade_max_z_m",
            thresholds.get("facade_max_z", cls.facade_max_z_m),
        )

        return cls(
            coarse_res_m=float(pick("coarse_res_m", cls.coarse_res_m)),
            min_unknown_voxels=int(
                pick("min_unknown_voxels", cls.min_unknown_voxels)
            ),
            max_cluster_span_m=float(
                pick("max_cluster_span_m", cls.max_cluster_span_m)
            ),
            max_holes=int(pick("max_holes", cls.max_holes)),
            z_min_m=float(pick("z_min_m", cls.z_min_m)),
            z_max_m=float(pick("z_max_m", cls.z_max_m)),
            ground_max_z_m=float(ground_max_z),
            facade_max_z_m=float(facade_max_z),
            roi_xy=_coerce_roi(roi),
        )


@dataclass
class HoleCluster:
    cluster_id: str
    layer: str
    centroid: Tuple[float, float, float]
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    unknown_voxels: int
    coarse_cells: int
    footprint_m2: float
    context_classes: List[str]
    sample_xyz: np.ndarray
    sample_weights: np.ndarray

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "layer": self.layer,
            "centroid": [float(v) for v in self.centroid],
            "bbox_min": [float(v) for v in self.bbox_min],
            "bbox_max": [float(v) for v in self.bbox_max],
            "unknown_voxels": int(self.unknown_voxels),
            "coarse_cells": int(self.coarse_cells),
            "footprint_m2": float(self.footprint_m2),
            "context_classes": list(self.context_classes),
        }


@dataclass
class CoverageSummary:
    total_voxels: int = 0
    known_voxels: int = 0
    unknown_voxels: int = 0
    overall_known_pct: float = 0.0
    layers: Dict[str, Dict[str, Any]] = field(
        default_factory=lambda: {name: _empty_layer_stats() for name in _LAYER_NAMES}
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_voxels": int(self.total_voxels),
            "known_voxels": int(self.known_voxels),
            "unknown_voxels": int(self.unknown_voxels),
            "overall_known_pct": float(self.overall_known_pct),
            "layers": {
                name: {
                    "total": int(stats["total"]),
                    "known": int(stats["known"]),
                    "unknown": int(stats["unknown"]),
                    "known_pct": float(stats["known_pct"]),
                }
                for name, stats in self.layers.items()
            },
        }


def _filter_points(
    xyz: np.ndarray,
    labels: np.ndarray,
    config: HoleExtractorConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    points = np.asarray(xyz)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("xyz must have shape [N, 3]")

    lab = np.asarray(labels)
    if lab.ndim == 2 and lab.shape[1] == 1:
        lab = lab[:, 0]
    if lab.ndim != 1:
        raise ValueError("labels must have shape [N]")
    if lab.shape[0] != points.shape[0]:
        raise ValueError("xyz and labels must contain the same number of rows")

    if points.shape[0] == 0:
        return points, lab

    keep = np.isfinite(points).all(axis=1)

    roi = config.roi_xy
    if roi is not None:
        x = points[:, 0]
        y = points[:, 1]
        keep &= (x >= roi[0]) & (x <= roi[1]) & (y >= roi[2]) & (y <= roi[3])

    z = points[:, 2]
    keep &= (z >= config.z_min_m) & (z <= config.z_max_m)

    if not np.any(keep):
        return points[:0], lab[:0]
    return points[keep], lab[keep]


def _summarize(
    points: np.ndarray,
    labels: np.ndarray,
    config: HoleExtractorConfig,
) -> CoverageSummary:
    total = int(points.shape[0])
    if total == 0:
        return CoverageSummary()

    known_mask = labels != 0
    known = int(np.count_nonzero(known_mask))
    unknown = total - known

    z = points[:, 2]
    masks = (
        z < config.ground_max_z_m,
        (z >= config.ground_max_z_m) & (z < config.facade_max_z_m),
        z >= config.facade_max_z_m,
    )

    layers: Dict[str, Dict[str, Any]] = {}
    for name, mask in zip(_LAYER_NAMES, masks):
        layer_total = int(np.count_nonzero(mask))
        layer_known = int(np.count_nonzero(known_mask & mask))
        layers[name] = {
            "total": layer_total,
            "known": layer_known,
            "unknown": layer_total - layer_known,
            "known_pct": _known_pct(layer_known, layer_total),
        }

    return CoverageSummary(
        total_voxels=total,
        known_voxels=known,
        unknown_voxels=unknown,
        overall_known_pct=_known_pct(known, total),
        layers=layers,
    )


def compute_coverage_summary(
    xyz: np.ndarray,
    labels: np.ndarray,
    config: Optional[HoleExtractorConfig] = None,
) -> CoverageSummary:
    """Compute overall and per-layer known/unknown coverage."""
    cfg = config if config is not None else HoleExtractorConfig()
    points, lab = _filter_points(xyz, labels, cfg)
    return _summarize(points, lab, cfg)


def _encode_cells(
    coords: np.ndarray,
) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
    """Encode integer cells as mixed-radix int64 keys when the range permits.

    Returns ``(keys_or_None, mins, dims)``. ``None`` signals that the coordinate
    span is too large for exact int64 encoding; callers then use a tuple-key
    fallback. For normal city-scale clouds the encoded path is always used.
    """
    mins = coords.min(axis=0).astype(np.int64, copy=False)
    dims = (coords.max(axis=0) - mins + 1).astype(np.int64, copy=False)
    nx, ny, nz = (int(v) for v in dims)
    total_cells = nx * ny * nz
    if total_cells > int(np.iinfo(np.int64).max):
        return None, mins, dims

    rel = coords - mins
    keys = (rel[:, 0] * ny + rel[:, 1]) * nz + rel[:, 2]
    return keys, mins, dims


def _aggregate_unknown_cells(
    points: np.ndarray, coarse_res_m: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
    """Aggregate Unknown points into unique coarse cells.

    Returns unique cell coordinates, cell centroids, per-cell voxel counts, and
    the encoded keys plus their grid origin/dimensions.
    """
    coords = np.floor(points / coarse_res_m).astype(np.int64, copy=False)
    keys, mins, dims = _encode_cells(coords)

    if keys is None:
        unique_coords, inverse, counts = np.unique(
            coords, axis=0, return_inverse=True, return_counts=True
        )
        unique_coords = unique_coords.astype(np.int64, copy=False)
    else:
        unique_keys, inverse, counts = np.unique(
            keys, return_inverse=True, return_counts=True
        )
        keys = unique_keys
        nz = int(dims[2])
        stride_yz = int(dims[1]) * nz
        ix = unique_keys // stride_yz
        rem = unique_keys - ix * stride_yz
        iy = rem // nz
        iz = rem - iy * nz
        unique_coords = np.column_stack(
            (ix + mins[0], iy + mins[1], iz + mins[2])
        ).astype(np.int64, copy=False)

    cell_count = int(unique_coords.shape[0])
    sums = np.empty((cell_count, 3), dtype=np.float64)
    for axis in range(3):
        sums[:, axis] = np.bincount(
            inverse, weights=points[:, axis], minlength=cell_count
        )
    centroids = sums / counts[:, None].astype(np.float64)
    return unique_coords, centroids, counts.astype(np.int64, copy=False), keys, mins, dims


def _bfs_components_dense(
    coords: np.ndarray,
    keys: np.ndarray,
    dims: np.ndarray,
) -> List[np.ndarray]:
    """26-neighbour BFS over mixed-radix encoded coarse cells."""
    count = int(coords.shape[0])
    lookup = dict(zip(keys.tolist(), range(count)))
    visited = bytearray(count)
    components: List[np.ndarray] = []

    ny = int(dims[1])
    nz = int(dims[2])
    stride_yz = ny * nz
    offsets = tuple(
        (dx * stride_yz + dy * nz + dz, dx, dy, dz)
        for dx, dy, dz in _NEIGHBOUR_OFFSETS
    )
    coords_list = coords.tolist()
    keys_list = keys.tolist()

    for start in range(count):
        if visited[start]:
            continue
        visited[start] = 1
        stack = [start]
        members: List[int] = []
        while stack:
            current = stack.pop()
            members.append(current)
            cx, cy, cz = coords_list[current]
            base = keys_list[current]
            for offset, dx, dy, dz in offsets:
                neighbour = lookup.get(base + offset)
                if neighbour is None or visited[neighbour]:
                    continue
                # Guard against mixed-radix wraparound at a grid boundary.
                nx_, ny_, nz_ = coords_list[neighbour]
                if nx_ - cx == dx and ny_ - cy == dy and nz_ - cz == dz:
                    visited[neighbour] = 1
                    stack.append(neighbour)
        components.append(np.asarray(members, dtype=np.int64))

    return components


def _bfs_components_sparse(coords: np.ndarray) -> List[np.ndarray]:
    """Sparse 26-neighbour BFS fallback for pathological coordinate spans."""
    count = int(coords.shape[0])
    lookup = {tuple(int(v) for v in row): i for i, row in enumerate(coords)}
    coords_list = coords.tolist()
    visited = bytearray(count)
    components: List[np.ndarray] = []

    for start in range(count):
        if visited[start]:
            continue
        visited[start] = 1
        stack = [start]
        members: List[int] = []
        while stack:
            current = stack.pop()
            members.append(current)
            cx, cy, cz = coords_list[current]
            for dx, dy, dz in _NEIGHBOUR_OFFSETS:
                neighbour = lookup.get((cx + dx, cy + dy, cz + dz))
                if neighbour is not None and not visited[neighbour]:
                    visited[neighbour] = 1
                    stack.append(neighbour)
        components.append(np.asarray(members, dtype=np.int64))
    return components


def _split_component(
    component: np.ndarray,
    cell_centroids: np.ndarray,
    max_span_m: float,
) -> List[np.ndarray]:
    """Recursively bisect overlong components at the median XY coordinate."""
    result: List[np.ndarray] = []
    pending = [component]

    while pending:
        indices = pending.pop()
        cell_count = int(indices.size)
        if cell_count < 4:
            result.append(indices)
            continue

        centres = cell_centroids[indices]
        spans = centres.max(axis=0) - centres.min(axis=0)
        horizontal_span = float(max(spans[0], spans[1]))
        if horizontal_span <= max_span_m:
            result.append(indices)
            continue

        axis = 0 if spans[0] >= spans[1] else 1
        values = centres[:, axis]
        if values.min() >= values.max():
            # The nominally longer axis is degenerate. Try the other one before
            # giving up, but never emit an empty side.
            axis = 1 - axis
            values = centres[:, axis]
            if values.min() >= values.max():
                result.append(indices)
                continue

        order = np.argsort(values, kind="stable")
        middle = cell_count // 2
        left = indices[order[:middle]]
        right = indices[order[middle:]]
        if left.size == 0 or right.size == 0:
            # Defensive only: cell_count >= 4 guarantees non-empty sides.
            result.append(indices)
            continue
        pending.append(left)
        pending.append(right)

    return result


def _build_known_context(
    known_points: np.ndarray,
    known_labels: np.ndarray,
    step_m: float,
) -> Optional[Dict[str, Any]]:
    """Build a coarse known-class hash at ``2 * coarse_res_m`` resolution."""
    if known_points.shape[0] == 0:
        return None

    coords = np.floor(known_points / step_m).astype(np.int64, copy=False)
    keys, mins, dims = _encode_cells(coords)
    if keys is None:
        # Extremely wide coordinate spans: keep a tuple-keyed sparse table.
        unique_coords, inverse = np.unique(
            coords, axis=0, return_inverse=True
        )
        pair = inverse.astype(np.int64) * 9 + known_labels.astype(np.int64)
        unique_pairs, pair_counts = np.unique(pair, return_counts=True)
        cell_indices = unique_pairs // 9
        classes = unique_pairs - cell_indices * 9
        table: Dict[Tuple[int, int, int], Dict[int, int]] = {}
        for cell_index, class_id, count in zip(
            cell_indices.tolist(), classes.tolist(), pair_counts.tolist()
        ):
            key = tuple(int(v) for v in unique_coords[cell_index])
            entry = table.get(key)
            if entry is None:
                table[key] = {int(class_id): int(count)}
            else:
                entry[int(class_id)] = entry.get(int(class_id), 0) + int(count)
        return {"mode": "sparse", "table": table}

    unique_keys, inverse = np.unique(keys, return_inverse=True)
    pair = inverse.astype(np.int64) * 9 + known_labels.astype(np.int64)
    unique_pairs, pair_counts = np.unique(pair, return_counts=True)
    cell_indices = unique_pairs // 9
    classes = unique_pairs - cell_indices * 9
    key_list = unique_keys.tolist()

    table_dense: Dict[int, Dict[int, int]] = {}
    for cell_index, class_id, count in zip(
        cell_indices.tolist(), classes.tolist(), pair_counts.tolist()
    ):
        key = int(key_list[int(cell_index)])
        entry = table_dense.get(key)
        if entry is None:
            table_dense[key] = {int(class_id): int(count)}
        else:
            entry[int(class_id)] = entry.get(int(class_id), 0) + int(count)

    return {
        "mode": "dense",
        "table": table_dense,
        "mins": mins,
        "dims": dims,
    }


def _context_for_cluster(
    cell_coords: np.ndarray,
    known_context: Optional[Dict[str, Any]],
) -> List[str]:
    if known_context is None or cell_coords.shape[0] == 0:
        return ["none"]

    query_coords = np.floor_divide(
        cell_coords[:, None, :] + _NEIGHBOUR_OFFSETS_27[None, :, :], 2
    ).reshape(-1, 3)

    totals = np.zeros(9, dtype=np.int64)
    if known_context["mode"] == "dense":
        # Query the 2*res cell containing every coarse cell and its
        # 1-neighbourhood. Encode queries with the known map's grid so only a
        # fast 1-D unique/sort is needed.
        mins = known_context["mins"]
        dims = known_context["dims"]
        valid = np.all(
            (query_coords >= mins) & (query_coords < (mins + dims)), axis=1
        )
        query_coords = query_coords[valid]
        if query_coords.shape[0] == 0:
            return ["none"]

        rel = query_coords - mins
        ny = int(dims[1])
        nz = int(dims[2])
        keys = (rel[:, 0] * ny + rel[:, 1]) * nz + rel[:, 2]
        table = known_context["table"]
        for key in np.unique(keys).tolist():
            entry = table.get(int(key))
            if entry:
                for class_id, count in entry.items():
                    totals[class_id] += count
    else:
        query_coords = np.unique(query_coords, axis=0)
        table_sparse = known_context["table"]
        for x, y, z in query_coords.tolist():
            entry = table_sparse.get((int(x), int(y), int(z)))
            if entry:
                for class_id, count in entry.items():
                    totals[class_id] += count

    candidates = [i for i in range(1, 9) if totals[i] > 0]
    if not candidates:
        return ["none"]
    candidates.sort(key=lambda class_id: (-int(totals[class_id]), class_id))
    return [CLASS_ID_NAMES[class_id] for class_id in candidates[:2]]


def _make_cluster(
    indices: np.ndarray,
    layer: str,
    cell_centroids: np.ndarray,
    cell_counts: np.ndarray,
    coarse_res_m: float,
) -> HoleCluster:
    sample_xyz = np.ascontiguousarray(
        cell_centroids[indices].astype(np.float32, copy=False)
    )
    sample_weights = np.ascontiguousarray(
        cell_counts[indices].astype(np.int32, copy=False)
    )
    weights_f = sample_weights.astype(np.float64, copy=False)
    total_unknown = int(np.sum(sample_weights, dtype=np.int64))

    centroid = np.average(
        sample_xyz.astype(np.float64, copy=False), axis=0, weights=weights_f
    )
    bbox_min = sample_xyz.min(axis=0)
    bbox_max = sample_xyz.max(axis=0)
    footprint = float(indices.size) * float(coarse_res_m) * float(coarse_res_m)

    return HoleCluster(
        cluster_id="",
        layer=layer,
        centroid=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
        bbox_min=(float(bbox_min[0]), float(bbox_min[1]), float(bbox_min[2])),
        bbox_max=(float(bbox_max[0]), float(bbox_max[1]), float(bbox_max[2])),
        unknown_voxels=total_unknown,
        coarse_cells=int(indices.size),
        footprint_m2=footprint,
        context_classes=["none"],
        sample_xyz=sample_xyz,
        sample_weights=sample_weights,
    )


def extract_unknown_holes(
    xyz: np.ndarray,
    labels: np.ndarray,
    config: Optional[HoleExtractorConfig] = None,
) -> Tuple[List[HoleCluster], CoverageSummary]:
    """Extract compact Unknown clusters and return coverage statistics."""
    cfg = config if config is not None else HoleExtractorConfig()
    points, lab = _filter_points(xyz, labels, cfg)
    summary = _summarize(points, lab, cfg)

    if points.shape[0] == 0 or cfg.max_holes == 0:
        return [], summary

    known_mask = lab != 0
    # Classes 1..8 are the known semantics; anything else is ignored for context.
    context_mask = known_mask & (lab >= 1) & (lab <= 8)
    known_context = _build_known_context(
        points[context_mask],
        lab[context_mask],
        2.0 * cfg.coarse_res_m,
    )

    unknown_mask = ~known_mask
    z = points[:, 2]
    layer_masks = (
        z < cfg.ground_max_z_m,
        (z >= cfg.ground_max_z_m) & (z < cfg.facade_max_z_m),
        z >= cfg.facade_max_z_m,
    )

    candidates: List[Tuple[HoleCluster, np.ndarray]] = []
    for layer, layer_mask in zip(_LAYER_NAMES, layer_masks):
        selected = layer_mask & unknown_mask
        if not np.any(selected):
            continue

        (
            coords,
            cell_centroids,
            cell_counts,
            keys,
            _mins,
            dims,
        ) = _aggregate_unknown_cells(points[selected], cfg.coarse_res_m)
        if coords.shape[0] == 0:
            continue

        if keys is None:
            components = _bfs_components_sparse(coords)
        else:
            components = _bfs_components_dense(coords, keys, dims)

        pieces: List[np.ndarray] = []
        for component in components:
            pieces.extend(
                _split_component(
                    component, cell_centroids, cfg.max_cluster_span_m
                )
            )

        for indices in pieces:
            unknown_voxels = int(np.sum(cell_counts[indices], dtype=np.int64))
            if unknown_voxels < cfg.min_unknown_voxels:
                continue
            cluster = _make_cluster(
                indices,
                layer,
                cell_centroids,
                cell_counts,
                cfg.coarse_res_m,
            )
            candidates.append((cluster, coords[indices]))

    candidates.sort(
        key=lambda item: (
            -item[0].unknown_voxels,
            _LAYER_NAMES.index(item[0].layer),
            item[0].centroid[0],
            item[0].centroid[1],
            item[0].centroid[2],
        )
    )
    candidates = candidates[: cfg.max_holes]

    clusters: List[HoleCluster] = []
    for number, (cluster, cluster_cells) in enumerate(candidates, start=1):
        cluster.cluster_id = "H{:02d}".format(number)
        cluster.context_classes = _context_for_cluster(
            cluster_cells, known_context
        )
        clusters.append(cluster)

    return clusters, summary


__all__ = [
    "CLASS_ID_NAMES",
    "HoleExtractorConfig",
    "HoleCluster",
    "CoverageSummary",
    "compute_coverage_summary",
    "extract_unknown_holes",
]