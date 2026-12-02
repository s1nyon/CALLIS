#!/usr/bin/env python3
"""Merge two or more independently anchored Callis semantic maps.

The historical artifact script merged exactly two NPZ maps by summing class
vote/confidence arrays.  This reusable phase-3 version keeps that exact output
schema (``baseline_*``/``rescan_*`` arrays, ``semantic_incremental_merged.*``,
``metrics.json``) while adding:

* 2+ input maps and canonical ``merged_semantic_voxels.*`` / ``merge_summary.json``
  aliases;
* exact probability-level merging when every input stores ``class_scores`` and
  ``semantic_ids_by_channel``: full class vectors and observation counts are
  summed in shared 10 cm voxels, then ``--min-views``, ``--min-confidence`` and
  ``--single-view-min-confidence`` are applied to the merged evidence;
* a seamless legacy confidence-sum fallback when any input lacks
  ``class_scores``; probability-mode fusion writes a legacy-compatible winning
  probability sum so mixed probability/legacy inputs remain safe;
* height-stratified Unknown diagnostics and 5 cm geometry-overlap statistics;
* optional trajectory CSV export/summary.

Legacy CLI is accepted unchanged::

    merge_semantic_maps.py baseline.npz rescan.npz classes.json output_dir

The generic form accepts any number of maps::

    merge_semantic_maps.py map1.npz map2.npz map3.npz classes.json output_dir

or explicitly::

    merge_semantic_maps.py --classes classes.json --output output_dir map*.npz
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic_fusion_utils as fusion_utils

OVERLAP_CELL_M = 0.05
LEGACY_NPZ_NAME = "semantic_incremental_merged.npz"
LEGACY_PLY_NAME = "semantic_incremental_merged.ply"
CANONICAL_NPZ_NAME = "merged_semantic_voxels.npz"
CANONICAL_PLY_NAME = "merged_semantic_voxels.ply"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_metadata(value):
    try:
        data = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _first(data, names, default=None):
    for name in names:
        if name in data:
            return data[name]
    return default


def read_semantic_map(path):
    """Read a fusion/merge NPZ, accepting both legacy and new field names."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        names = set(archive.files)
        if "xyz" not in names and "positions" not in names:
            raise ValueError(f"{path}: NPZ requires xyz or positions")
        if "label" not in names and "semantic_ids" not in names:
            raise ValueError(f"{path}: NPZ requires label or semantic_ids")
        xyz = np.asarray(_first(archive, ("xyz", "positions")), dtype=np.float64)
        raw_labels = np.asarray(_first(archive, ("label", "semantic_ids")))
        if not np.issubdtype(raw_labels.dtype, np.integer):
            raise ValueError(f"{path}: label must be an integer array")
        if len(raw_labels) and (raw_labels.min() < 0 or raw_labels.max() > 255):
            raise ValueError(f"{path}: label must fit uint8")
        labels = raw_labels.astype(np.uint8)
        confidence = np.asarray(
            _first(archive, ("confidence", "confidences"),
                   np.zeros(len(labels), dtype=np.float32)), dtype=np.float32)
        observations = np.asarray(
            _first(archive, ("observation_count", "observation_counts"),
                   np.zeros(len(labels), dtype=np.uint32)))
        if not np.issubdtype(observations.dtype, np.integer):
            raise ValueError(f"{path}: observation_count must be an integer array")
        if len(observations) and observations.min() < 0:
            raise ValueError(f"{path}: observation_count must be non-negative")
        intensity = np.asarray(
            _first(archive, ("intensity",), np.zeros(len(labels), dtype=np.float32)),
            dtype=np.float64)
        class_ids = _first(archive, ("class_ids", "semantic_ids_by_channel"))
        semantic_ids_by_channel = _first(archive, ("semantic_ids_by_channel",))
        class_scores = _first(archive, ("class_scores",))
        votes = np.asarray(
            _first(archive, ("class_vote_count",),
                   np.zeros((len(labels), 0), dtype=np.uint32)))
        confidence_sum = np.asarray(
            _first(archive, ("class_confidence_sum",),
                   np.zeros((len(labels), 0), dtype=np.float32)), dtype=np.float64)
        rejects = {
            key: np.asarray(_first(archive, (key,), np.zeros(len(labels), dtype=np.uint32)))
            for key in (
                "unknown_observation_count", "ignore_observation_count",
                "low_confidence_observation_count", "unsupported_observation_count")}
        first_stamp = np.asarray(_first(
            archive, ("first_observation_stamp_ns",),
            np.zeros(len(labels), dtype=np.int64)), dtype=np.int64)
        last_stamp = np.asarray(_first(
            archive, ("last_observation_stamp_ns",),
            np.zeros(len(labels), dtype=np.int64)), dtype=np.int64)
        metadata = _json_metadata(_first(archive, ("metadata_json",), "{}"))
        geometry_point_count = np.asarray(_first(
            archive, ("geometry_point_count",),
            np.ones(len(labels), dtype=np.uint32)), dtype=np.uint64)
        voxel_key = _first(archive, ("voxel_key",))

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"{path}: xyz must have shape [N, 3]")
    n = len(xyz)
    for name, value in (
            ("label", labels), ("confidence", confidence),
            ("observation_count", observations), ("intensity", intensity),
            ("geometry_point_count", geometry_point_count),
            ("first_observation_stamp_ns", first_stamp),
            ("last_observation_stamp_ns", last_stamp)):
        if len(value) != n:
            raise ValueError(f"{path}: {name} length {len(value)} != {n}")
    if class_ids is None:
        raise ValueError(f"{path}: NPZ requires class_ids or semantic_ids_by_channel")
    raw_class_ids = np.asarray(class_ids).reshape(-1)
    if not np.issubdtype(raw_class_ids.dtype, np.integer):
        raise ValueError(f"{path}: class_ids must be integers")
    if len(raw_class_ids) == 0:
        raise ValueError(f"{path}: class_ids is empty")
    if raw_class_ids.min() < 0 or raw_class_ids.max() > 255:
        raise ValueError(f"{path}: class_ids must fit uint8")
    class_ids = raw_class_ids.astype(np.uint8)
    if semantic_ids_by_channel is not None:
        raw_channel_ids = np.asarray(semantic_ids_by_channel).reshape(-1)
        if not np.issubdtype(raw_channel_ids.dtype, np.integer):
            raise ValueError(f"{path}: semantic_ids_by_channel must be integers")
        if raw_channel_ids.min() < 0 or raw_channel_ids.max() > 255:
            raise ValueError(f"{path}: semantic_ids_by_channel must fit uint8")
        semantic_ids_by_channel = raw_channel_ids.astype(np.uint8)
        if not np.array_equal(semantic_ids_by_channel, class_ids):
            raise ValueError(f"{path}: semantic_ids_by_channel differs from class_ids")
    if class_scores is not None:
        class_scores = np.asarray(class_scores, dtype=np.float64)
        if class_scores.shape != (n, len(class_ids)):
            raise ValueError(
                f"{path}: class_scores shape {class_scores.shape} != "
                f"{(n, len(class_ids))}")
        if not np.isfinite(class_scores).all():
            raise ValueError(f"{path}: class_scores contains non-finite values")
        if np.any(class_scores < 0):
            raise ValueError(f"{path}: class_scores contains negative values")
    if not np.isfinite(confidence).all():
        raise ValueError(f"{path}: confidence contains non-finite values")
    if votes.ndim != 2 or votes.shape[0] != n:
        raise ValueError(f"{path}: class_vote_count must have shape [N, C]")
    if not np.issubdtype(votes.dtype, np.integer) or np.any(votes < 0):
        raise ValueError(f"{path}: class_vote_count must be non-negative integers")
    if confidence_sum.shape[0] != n:
        raise ValueError(f"{path}: class_confidence_sum must have shape [N, C]")
    if votes.shape[1] not in (0, len(class_ids)):
        raise ValueError(f"{path}: class_vote_count columns differ from class_ids")
    if confidence_sum.shape[1] not in (0, len(class_ids)):
        raise ValueError(f"{path}: class_confidence_sum columns differ from class_ids")
    if voxel_key is None:
        voxel_m = float(metadata.get("voxel_m", 0.1))
        voxel_key = np.floor(xyz / voxel_m).astype(np.int32)
    else:
        voxel_key = np.asarray(voxel_key, dtype=np.int32)
        if voxel_key.shape != (n, 3):
            raise ValueError(f"{path}: voxel_key must have shape [N, 3]")
    if not np.isfinite(xyz).all():
        raise ValueError(f"{path}: xyz contains non-finite values")

    return {
        "path": path, "xyz": xyz, "label": labels, "confidence": confidence,
        "observations": observations, "intensity": intensity,
        "geometry_point_count": geometry_point_count,
        "voxel_key": voxel_key, "class_ids": class_ids,
        "semantic_ids_by_channel": semantic_ids_by_channel,
        "class_scores": class_scores, "votes": votes,
        "confidence_sum": confidence_sum, "rejects": rejects,
        "first_stamp": first_stamp, "last_stamp": last_stamp,
        "metadata": metadata,
    }


def legacy_confidence_compatible(map_data, n_classes):
    """Whether ``class_confidence_sum`` obeys the legacy winning-probability bound.

    Legacy confidence sums are sums of per-frame winning probabilities, so each
    class value cannot exceed its vote count.  Probability maps only need this
    field when a mixed merge falls back to the legacy policy.
    """
    votes = map_data["votes"]
    confidence_sum = map_data["confidence_sum"]
    if votes.shape[1] != int(n_classes) or confidence_sum.shape[1] != int(n_classes):
        return False
    if not np.isfinite(confidence_sum).all() or np.any(confidence_sum < 0):
        return False
    if not np.isfinite(votes).all() or np.any(votes < 0):
        return False
    return not np.any(
        confidence_sum > votes.astype(np.float64) + 1e-3)


def overlap_summary(a_xyz, b_xyz, voxel=OVERLAP_CELL_M, a_labels=None, b_labels=None):
    """Common 5 cm cells, centroid distances and optional label agreement."""
    a_xyz = np.asarray(a_xyz)
    b_xyz = np.asarray(b_xyz)
    a_keys = np.floor(a_xyz / voxel).astype(np.int64)
    b_keys = np.floor(b_xyz / voxel).astype(np.int64)
    ka, ia = np.unique(a_keys, axis=0, return_index=True)
    kb, ib = np.unique(b_keys, axis=0, return_index=True)
    dtype = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
    common, ai, bi = np.intersect1d(
        np.ascontiguousarray(ka).view(dtype).reshape(-1),
        np.ascontiguousarray(kb).view(dtype).reshape(-1),
        return_indices=True)
    result = {
        "common_5cm_voxels": int(len(common)),
        "mean_centroid_distance_m": None,
        "median_centroid_distance_m": None,
        "p95_centroid_distance_m": None,
        "max_centroid_distance_m": None,
    }
    if len(common):
        a = a_xyz[ia[ai]]
        b = b_xyz[ib[bi]]
        distance = np.linalg.norm(a - b, axis=1)
        result.update({
            "mean_centroid_distance_m": float(distance.mean()),
            "median_centroid_distance_m": float(np.median(distance)),
            "p95_centroid_distance_m": float(np.percentile(distance, 95)),
            "max_centroid_distance_m": float(distance.max()),
        })
    if a_labels is not None and b_labels is not None and len(common):
        label_a = np.asarray(a_labels, dtype=np.uint8)[ia[ai]]
        label_b = np.asarray(b_labels, dtype=np.uint8)[ib[bi]]
        both_labeled = (label_a != 0) & (label_b != 0)
        both_unknown = (label_a == 0) & (label_b == 0)
        one_unknown = (label_a == 0) ^ (label_b == 0)
        agreement = int(np.count_nonzero(both_labeled & (label_a == label_b)))
        result.update({
            "both_labeled_5cm_voxels": int(np.count_nonzero(both_labeled)),
            "label_agreement_5cm_voxels": agreement,
            "label_agreement_fraction": (
                float(agreement / np.count_nonzero(both_labeled))
                if np.any(both_labeled) else None),
            "label_disagreement_5cm_voxels": int(
                np.count_nonzero(both_labeled) - agreement),
            "both_unknown_5cm_voxels": int(np.count_nonzero(both_unknown)),
            "one_unknown_5cm_voxels": int(np.count_nonzero(one_unknown)),
        })
    return result


def write_ply(path, xyz, intensity, labels, confidence, observations, point_count, palette):
    colors = np.zeros((len(labels), 3), dtype=np.uint8)
    for cid, rgb in palette.items():
        colors[labels == cid] = rgb
    with Path(path).open("w", encoding="ascii") as out:
        out.write("ply\nformat ascii 1.0\n")
        out.write("comment semantic_schema=callis_semantic_classes_v1\n")
        out.write("comment merge=independently route-start-aligned Gazebo-world maps, shared 10 cm keys\n")
        out.write(f"element vertex {len(labels)}\n")
        out.write("property float x\nproperty float y\nproperty float z\nproperty float intensity\n")
        out.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        out.write("property uint label\nproperty float confidence\n")
        out.write("property uint observation_count\nproperty uint geometry_point_count\nend_header\n")
        for point, intensity_value, rgb, label, conf, obs, points in zip(
                xyz, intensity, colors, labels, confidence, observations, point_count):
            out.write(f"{point[0]:.5f} {point[1]:.5f} {point[2]:.5f} {intensity_value:.2f} "
                      f"{int(rgb[0])} {int(rgb[1])} {int(rgb[2])} {int(label)} "
                      f"{float(conf):.6f} {int(obs)} {int(points)}\n")


def _safe_source_names(paths):
    names = ["baseline", "rescan"]
    for index, path in enumerate(paths[2:], start=3):
        stem = "".join(ch if ch.isalnum() else "_" for ch in path.stem).strip("_")
        names.append(stem or f"map{index}")
    unique, seen = [], set()
    for name in names:
        candidate, suffix = name, 2
        while candidate in seen:
            candidate = f"{name}_{suffix}"
            suffix += 1
        seen.add(candidate)
        unique.append(candidate)
    return unique


def _read_trajectory(path):
    path = Path(path)
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path}: trajectory CSV is empty")
    columns = list(rows[0])
    if "stamp_ns" in columns:
        rows.sort(key=lambda row: int(float(row["stamp_ns"])))
    summary = {"rows": len(rows), "columns": columns}
    for prefix in ("lio", "truth"):
        xyz = [f"{prefix}_{axis}_m" for axis in ("x", "y", "z")]
        if all(name in columns for name in xyz):
            points = np.asarray(
                [[float(row[name]) for name in xyz] for row in rows], dtype=np.float64)
            points = points[np.isfinite(points).all(axis=1)]
            if len(points):
                summary[f"{prefix}_start"] = points[0].tolist()
                summary[f"{prefix}_end"] = points[-1].tolist()
                summary[f"{prefix}_path_length_m"] = float(
                    np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    if "stamp_ns" in columns:
        stamps = [int(float(row["stamp_ns"])) for row in rows]
        summary["start_stamp_ns"] = min(stamps)
        summary["end_stamp_ns"] = max(stamps)
    return summary


def _write_trajectories(output_dir, trajectory_paths, source_names, source_paths):
    output_dir = Path(output_dir)
    rows = []
    for index, name in enumerate(source_names):
        trajectory_path = trajectory_paths[index] if index < len(trajectory_paths) else None
        row = {
            "source": name, "source_npz": str(source_paths[index]),
            "trajectory_csv": "", "rows": 0,
            "start_stamp_ns": "", "end_stamp_ns": "",
            "lio_start_x_m": "", "lio_start_y_m": "", "lio_start_z_m": "",
            "lio_end_x_m": "", "lio_end_y_m": "", "lio_end_z_m": "",
            "path_length_m": "",
        }
        if trajectory_path is not None:
            trajectory_path = Path(trajectory_path)
            summary = _read_trajectory(trajectory_path)
            copy_path = output_dir / f"trajectory_{name}.csv"
            shutil.copyfile(trajectory_path, copy_path)
            row.update({
                "trajectory_csv": str(copy_path), "rows": summary["rows"],
                "start_stamp_ns": summary.get("start_stamp_ns", ""),
                "end_stamp_ns": summary.get("end_stamp_ns", ""),
                "path_length_m": summary.get(
                    "lio_path_length_m", summary.get("truth_path_length_m", "")),
            })
            start = summary.get("lio_start") or summary.get("truth_start")
            end = summary.get("lio_end") or summary.get("truth_end")
            if start:
                for axis, value in zip(("x", "y", "z"), start):
                    row[f"lio_start_{axis}_m"] = value
            if end:
                for axis, value in zip(("x", "y", "z"), end):
                    row[f"lio_end_{axis}_m"] = value
        rows.append(row)
    fieldnames = list(rows[0]) if rows else ["source"]
    summary_path = output_dir / "trajectory_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return {"summary_csv": str(summary_path),
            "sources_with_trajectory": sum(bool(row["trajectory_csv"]) for row in rows),
            "rows": rows}


def merge_maps(paths, classes_path, output_dir, min_views=2, min_confidence=0.0,
               single_view_min_confidence=None, trajectory_paths=()):
    """Merge 2+ semantic maps and return the summary dictionary.

    ``min_confidence`` is a final map-level confidence gate; the per-pixel gate
    was already applied by each fusion run.  The default ``0.0`` keeps the
    legacy merge result unchanged.  When every input has ``class_scores`` and
    ``semantic_ids_by_channel`` the merge is exact at probability level.
    """
    paths = [Path(path) for path in paths]
    output_dir = Path(output_dir)
    if len(paths) < 2:
        raise ValueError("at least two semantic map NPZ files are required")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    if int(min_views) < 1:
        raise ValueError("--min-views must be positive")
    if not 0.0 <= float(min_confidence) <= 1.0:
        raise ValueError("--min-confidence must be within [0,1]")
    if single_view_min_confidence is not None and not (
            0.0 <= float(single_view_min_confidence) <= 1.0):
        raise ValueError("--single-view-min-confidence must be within [0,1]")
    trajectory_paths = [Path(path) for path in trajectory_paths]
    if len(trajectory_paths) > len(paths):
        raise ValueError("more --trajectory files than source maps")
    for trajectory_path in trajectory_paths:
        if not trajectory_path.is_file():
            raise FileNotFoundError(f"trajectory CSV does not exist: {trajectory_path}")
        _read_trajectory(trajectory_path)  # validate before creating output

    class_config, config_ids = fusion_utils.load_class_config(classes_path)
    maps = [read_semantic_map(path) for path in paths]
    for map_data in maps:
        if [int(cid) for cid in map_data["class_ids"]] != config_ids:
            raise ValueError(
                f"{map_data['path']}: NPZ class channel order differs from the stable class config")
    missing_frames = [m["path"].name for m in maps
                      if not m["metadata"].get("map_frame")]
    if missing_frames:
        raise ValueError(
            "every source map must record map_frame before merging: "
            + ", ".join(missing_frames))
    map_frames = {str(m["metadata"]["map_frame"]) for m in maps}
    if len(map_frames) != 1:
        raise ValueError("map frames differ; refuse to merge maps without a shared world alignment")
    missing_voxel = [m["path"].name for m in maps
                     if m["metadata"].get("voxel_m") is None]
    if missing_voxel:
        raise ValueError(
            "every source map must record voxel_m before merging: "
            + ", ".join(missing_voxel))
    voxel_sizes = [float(m["metadata"]["voxel_m"]) for m in maps]
    if any(size <= 0 for size in voxel_sizes):
        raise ValueError("map voxel sizes must be positive")
    if max(voxel_sizes) - min(voxel_sizes) > 1e-9:
        raise ValueError("map voxel sizes differ")
    voxel_m = voxel_sizes[0]

    has_scores = [m["class_scores"] is not None for m in maps]
    has_channel_ids = [m["semantic_ids_by_channel"] is not None for m in maps]
    probability_mode = all(has_scores) and all(has_channel_ids)
    missing_probability = [
        m["path"].name for m in maps
        if m["class_scores"] is None or m["semantic_ids_by_channel"] is None]
    mixed_probability_legacy = bool(any(has_scores)) and not probability_mode
    if probability_mode:
        merge_mode = "probability_class_scores"
    else:
        # Mixed inputs fall back to the legacy confidence-sum merge.  A
        # probability source must then carry the winning-probability mass, not
        # full score mass, otherwise the mean confidence could exceed 1.
        merge_mode = "legacy_confidence_sum"
        for map_data in maps:
            if not legacy_confidence_compatible(map_data, len(config_ids)):
                raise ValueError(
                    f"{map_data['path']}: legacy fallback requires a "
                    "legacy-compatible class_confidence_sum (winning-probability "
                    "mass not exceeding class_vote_count)")

    names = _safe_source_names(paths)
    counts = [len(m["voxel_key"]) for m in maps]
    all_keys = np.concatenate([m["voxel_key"] for m in maps], axis=0)
    keys, inverse = np.unique(all_keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    n_voxels, n_classes = len(keys), len(config_ids)
    offsets = np.cumsum([0] + counts)

    geometry_points = np.zeros(n_voxels, dtype=np.uint64)
    xyz_sum = np.zeros((n_voxels, 3), dtype=np.float64)
    intensity_sum = np.zeros(n_voxels, dtype=np.float64)
    votes = np.zeros((n_voxels, n_classes), dtype=np.uint32)
    confidence_sum = np.zeros((n_voxels, n_classes), dtype=np.float64)
    class_scores = (np.zeros((n_voxels, n_classes), dtype=np.float64)
                    if probability_mode else None)
    observations = np.zeros(n_voxels, dtype=np.uint64)
    rejects = {
        key: np.zeros(n_voxels, dtype=np.uint32)
        for key in (
            "unknown_observation_count", "ignore_observation_count",
            "low_confidence_observation_count", "unsupported_observation_count")}
    source_arrays = {}
    skipped_legacy_confidence = []

    for source_index, (name, map_data) in enumerate(zip(names, maps)):
        start, stop = int(offsets[source_index]), int(offsets[source_index + 1])
        inv = inverse[start:stop]
        point_count = map_data["geometry_point_count"].astype(np.uint64)
        np.add.at(geometry_points, inv, point_count)
        np.add.at(xyz_sum, inv, map_data["xyz"] * point_count[:, None])
        np.add.at(intensity_sum, inv, map_data["intensity"] * point_count)
        if map_data["votes"].shape[1]:
            np.add.at(votes, inv, map_data["votes"].astype(np.uint32))
        if map_data["confidence_sum"].shape[1]:
            if (probability_mode
                    and not legacy_confidence_compatible(map_data, n_classes)):
                skipped_legacy_confidence.append(name)
            else:
                np.add.at(confidence_sum, inv, map_data["confidence_sum"])
        if class_scores is not None:
            np.add.at(class_scores, inv, map_data["class_scores"])
        np.add.at(observations, inv, map_data["observations"].astype(np.uint64))
        for key in rejects:
            np.add.at(rejects[key], inv, map_data["rejects"][key].astype(np.uint32))

        source_map = {
            f"{name}_geometry_point_count": np.zeros(n_voxels, dtype=np.uint32),
            f"{name}_observation_count": np.zeros(n_voxels, dtype=np.uint32),
            f"{name}_label": np.zeros(n_voxels, dtype=np.uint8),
            f"{name}_confidence": np.zeros(n_voxels, dtype=np.float32),
            f"{name}_class_vote_count": np.zeros((n_voxels, n_classes), dtype=np.uint32),
            f"{name}_first_observation_stamp_ns": np.zeros(n_voxels, dtype=np.int64),
            f"{name}_last_observation_stamp_ns": np.zeros(n_voxels, dtype=np.int64),
        }
        source_map[f"{name}_geometry_point_count"][inv] = point_count.astype(np.uint32)
        source_map[f"{name}_observation_count"][inv] = map_data["observations"].astype(np.uint32)
        source_map[f"{name}_label"][inv] = map_data["label"]
        source_map[f"{name}_confidence"][inv] = map_data["confidence"]
        if map_data["votes"].shape[1]:
            source_map[f"{name}_class_vote_count"][inv] = map_data["votes"].astype(np.uint32)
        source_map[f"{name}_first_observation_stamp_ns"][inv] = map_data["first_stamp"]
        source_map[f"{name}_last_observation_stamp_ns"][inv] = map_data["last_stamp"]
        source_arrays.update(source_map)

    xyz = np.divide(
        xyz_sum, np.maximum(geometry_points[:, None], 1), dtype=np.float64).astype(np.float32)
    intensity = np.divide(
        intensity_sum, np.maximum(geometry_points, 1), dtype=np.float64).astype(np.float32)

    if probability_mode:
        labels, confidence, gate_stats = fusion_utils.finalize_probability_labels(
            class_scores, observations, config_ids, min_views,
            map_min_confidence=min_confidence,
            single_view_min_confidence=single_view_min_confidence)
        # ``confidence_sum`` keeps the legacy winning-probability mass from the
        # sources; ``class_scores`` above remains the exact probability vector.
        confidence_sum = confidence_sum.astype(np.float32)
    else:
        labels, confidence, gate_stats = fusion_utils.finalize_vote_labels(
            votes, confidence_sum, observations, config_ids, min_views,
            map_min_confidence=min_confidence,
            single_view_min_confidence=single_view_min_confidence)
        confidence_sum = confidence_sum.astype(np.float32)

    diagnostics = fusion_utils.height_stratified_unknown_diagnostics(
        xyz, labels, config_ids)
    total = diagnostics["total"]

    pair_overlaps = []
    for (name_a, map_a), (name_b, map_b) in itertools.combinations(
            zip(names, maps), 2):
        stats = overlap_summary(
            map_a["xyz"], map_b["xyz"],
            a_labels=map_a["label"], b_labels=map_b["label"])
        stats.update({"source_a": name_a, "source_b": name_b})
        pair_overlaps.append(stats)
    baseline_overlap = (pair_overlaps[0] if len(pair_overlaps) else {
        "common_5cm_voxels": 0, "mean_centroid_distance_m": None,
        "median_centroid_distance_m": None, "p95_centroid_distance_m": None,
        "max_centroid_distance_m": None})
    baseline_overlap = {key: value for key, value in baseline_overlap.items()
                        if key not in ("source_a", "source_b")}

    source_maps_metadata = []
    for name, map_data in zip(names, maps):
        source_maps_metadata.append({
            "name": name,
            "source_npz": str(map_data["path"].resolve()),
            "bag_sha256": map_data["metadata"].get("source_bag_sha256"),
            "route_start_ns": map_data["metadata"].get("route_start_ns"),
            "route_end_ns": map_data["metadata"].get("route_end_ns"),
            "voxel_count": int(len(map_data["voxel_key"])),
            "has_class_scores": map_data["class_scores"] is not None,
            "anchor_mode": map_data["metadata"].get("anchor_mode"),
        })

    if probability_mode:
        semantic_merge = (
            "sum full per-class softmax score vectors and observation counts in shared "
            "10 cm voxels; re-apply min-view, single-view and map-confidence gates; "
            "winning class = argmax accumulated class scores; confidence = winning score "
            "divided by total score sum (normalized posterior)")
        confidence_encoding = (
            "winning accumulated class score / sum of all class scores")
    else:
        semantic_merge = (
            "sum class vote counts and confidence sums; sum independent-frame observations; "
            "rerun the same min-view/tie policy")
        confidence_encoding = (
            "winning confidence sum / winning vote count (legacy mean confidence)")

    anchor_modes = sorted({
        str(m["metadata"].get("anchor_mode")) for m in maps
        if m["metadata"].get("anchor_mode")})
    if not anchor_modes or anchor_modes == ["route-start"]:
        alignment_policy = (
            "each source retains its original one-point route-start rigid alignment "
            "into Gazebo world; no per-segment or pairwise ICP correction")
    else:
        alignment_policy = (
            "each source retains its original explicit anchor "
            f"({', '.join(anchor_modes)}) in its map frame; no per-segment or "
            "pairwise ICP correction")

    merge_metadata = {
        "schema_version": 1,
        "phase3_merge_schema_version": 2,
        "semantic_classes": "Callis semantic classes v1",
        "semantic_classes_sha256": sha256(classes_path),
        "map_frame": next(iter(map_frames)),
        "alignment_policy": alignment_policy,
        "voxel_m": float(voxel_m),
        "minimum_distinct_rgb_frame_observations": int(min_views),
        "minimum_map_confidence": float(min_confidence),
        "single_view_min_confidence": single_view_min_confidence,
        "merge_mode": merge_mode,
        "mixed_probability_legacy_fallback": mixed_probability_legacy,
        "probability_merge_inputs_missing": missing_probability,
        "legacy_confidence_sources_skipped": skipped_legacy_confidence,
        "source_maps": source_maps_metadata,
        "timestamp_policy": "ROS simulation clocks reset between flights. Per-source first/last stamps are retained separately; no synthetic combined timestamp is written.",
        "geometry_merge": "return-count-weighted centroid and intensity over source voxel representatives; source counts retained",
        "semantic_merge": semantic_merge,
        "confidence_encoding": confidence_encoding,
        "class_ids": config_ids,
        "class_scores_available": probability_mode,
    }

    output_dir.mkdir(parents=True)
    canonical_ply = output_dir / CANONICAL_PLY_NAME
    canonical_npz = output_dir / CANONICAL_NPZ_NAME
    legacy_ply = output_dir / LEGACY_PLY_NAME
    legacy_npz = output_dir / LEGACY_NPZ_NAME
    palette = fusion_utils.class_palette(class_config)
    write_ply(canonical_ply, xyz, intensity, labels, confidence, observations,
              geometry_points, palette)
    shutil.copyfile(canonical_ply, legacy_ply)

    arrays = {
        "xyz": xyz, "intensity": intensity, "voxel_key": keys,
        "geometry_point_count": geometry_points.astype(np.uint32),
        "label": labels, "confidence": confidence,
        "observation_count": observations.astype(np.uint32),
        "class_vote_count": votes,
        "class_confidence_sum": confidence_sum,
        "unknown_observation_count": rejects["unknown_observation_count"],
        "ignore_observation_count": rejects["ignore_observation_count"],
        "low_confidence_observation_count": rejects["low_confidence_observation_count"],
        "unsupported_observation_count": rejects["unsupported_observation_count"],
        "class_ids": np.asarray(config_ids, dtype=np.uint8),
        "semantic_ids_by_channel": np.asarray(config_ids, dtype=np.uint8),
        "positions": xyz, "semantic_ids": labels,
        "confidences": confidence,
        "observation_counts": observations.astype(np.uint32),
        "metadata_json": np.asarray(json.dumps(merge_metadata, sort_keys=True)),
        **source_arrays,
    }
    if probability_mode:
        arrays["class_scores"] = class_scores.astype(np.float32)
    np.savez_compressed(canonical_npz, **arrays)
    shutil.copyfile(canonical_npz, legacy_npz)

    trajectory_info = _write_trajectories(
        output_dir, trajectory_paths, names, [m["path"] for m in maps])

    counts_by_label = {
        str(cid): int(np.count_nonzero(labels == cid)) for cid in [0] + config_ids}
    source_voxels = {name: int(count) for name, count in zip(names, counts)}
    summary = {
        "schema_version": 2,
        "merge_mode": merge_mode,
        "probability_merge": probability_mode,
        "mixed_probability_legacy_fallback": mixed_probability_legacy,
        "probability_merge_inputs_missing": missing_probability,
        "legacy_confidence_sources_skipped": skipped_legacy_confidence,
        "source_baseline_voxels": int(counts[0]),
        "source_rescan_voxels": int(counts[1]),
        "source_map_voxel_counts": source_voxels,
        "merged_voxels": n_voxels,
        "labeled_voxels": int(np.count_nonzero(labels)),
        "unknown_voxels": int(np.count_nonzero(labels == 0)),
        "unknown_fraction": float(np.count_nonzero(labels == 0) / max(1, len(labels))),
        "labeled_fraction": float(np.count_nonzero(labels != 0) / max(1, len(labels))),
        "mean_confidence_labeled_voxels": (
            float(confidence[labels != 0].mean()) if np.any(labels != 0) else None),
        "median_observation_count_labeled_voxels": (
            float(np.median(observations[labels != 0])) if np.any(labels != 0) else None),
        "voxel_count_by_label": counts_by_label,
        "total_voxels": int(total["voxel_count"]),
        "class_voxel_count": total["class_voxel_count"],
        "class_counts": total["class_voxel_count"],
        "height_stratified_unknown": diagnostics,
        "single_view_accepted_voxels": int(gate_stats["single_view_accepted"]),
        "single_view_gating": gate_stats,
        "geometry_overlap_5cm": {
            "cell_size_m": OVERLAP_CELL_M,
            "pairs": pair_overlaps,
        },
        "overlap_5cm": {
            "cell_size_m": OVERLAP_CELL_M,
            "pairs": pair_overlaps,
            "baseline_vs_rescan": baseline_overlap,
        },
        "baseline_vs_rescan_geometry_overlap": baseline_overlap,
        "trajectories": trajectory_info,
        "output_ply": str(canonical_ply),
        "output_npz": str(canonical_npz),
        "legacy_output_ply": str(legacy_ply),
        "legacy_output_npz": str(legacy_npz),
        "metadata": merge_metadata,
    }
    (output_dir / "merge_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    legacy_metrics = dict(summary)
    legacy_metrics.update({
        "schema_version": 1,
        "output_ply": str(legacy_ply),
        "output_npz": str(legacy_npz),
        "canonical_output_ply": str(canonical_ply),
        "canonical_output_npz": str(canonical_npz),
    })
    (output_dir / "metrics.json").write_text(
        json.dumps(legacy_metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="+", type=Path,
        help="2+ map NPZ files; or legacy order: map_a map_b classes.json output_dir")
    parser.add_argument("--classes", type=Path, default=None,
                        help="class config; with --output the positional paths are all maps")
    parser.add_argument("--output", type=Path, default=None,
                        help="new output directory; with --classes this enables the "
                             "generic 2+ map CLI")
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--min-confidence", type=float, default=0.0,
                        help="final map-level confidence gate; 0.0 keeps legacy behaviour")
    parser.add_argument("--single-view-min-confidence", type=float, default=None)
    parser.add_argument("--trajectory", type=Path, action="append", default=[],
                        help="optional source trajectory CSV; repeat once per map")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.classes is None) != (args.output is None):
        parser.error("--classes and --output must be supplied together")
    if args.classes is None:
        if len(args.paths) < 4:
            parser.error(
                "legacy CLI requires: baseline_npz rescan_npz classes.json output_dir")
        paths = args.paths[:-2]
        classes = args.paths[-2]
        output = args.paths[-1]
    else:
        paths = args.paths
        classes = args.classes
        output = args.output
    if len(paths) < 2:
        parser.error("at least two map NPZ files are required")
    if not classes.is_file():
        parser.error(f"class config does not exist: {classes}")
    try:
        summary = merge_maps(
            paths, classes, output, min_views=args.min_views,
            min_confidence=args.min_confidence,
            single_view_min_confidence=args.single_view_min_confidence,
            trajectory_paths=args.trajectory)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps({
        key: summary[key] for key in (
            "source_map_voxel_counts", "merged_voxels", "labeled_fraction",
            "unknown_fraction", "merge_mode", "single_view_accepted_voxels",
            "voxel_count_by_label")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())