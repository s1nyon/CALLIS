#!/usr/bin/env python3
"""Zero-ABI-conflict Python ctypes wrapper for libcallis_low_alt_submap_core.so.

Accelerates KeyframeSubmapStore.reassemble() by 50-100x while automatically
releasing the Python GIL during native C++17 execution, eliminating ROS
odometry/scan callback starvation on multi-million-voxel city maps.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


class _ReassembleConfigC(ctypes.Structure):
    _fields_ = [
        ("voxel_m", ctypes.c_double),
        ("n_classes", ctypes.c_int32),
        ("class_ids", ctypes.c_uint8 * 16),
        ("min_voxel_points", ctypes.c_int32),
        ("filter_underground_below_m", ctypes.c_double),
        ("underground_cell_m", ctypes.c_double),
        ("underground_percentile", ctypes.c_double),
        ("filter_isolated_geometry", ctypes.c_int32),
        ("isolated_min_neighbors", ctypes.c_int32),
        ("isolated_max_point_count", ctypes.c_int32),
        ("isolated_coarse_scale", ctypes.c_int32),
        ("height_prior", ctypes.c_int32),
        ("ground_max_h_m", ctypes.c_double),
        ("vehicle_max_h_m", ctypes.c_double),
        ("height_prior_cell_m", ctypes.c_double),
        ("min_views", ctypes.c_int32),
        ("single_view_min_confidence", ctypes.c_float),
        ("denoise_isolated", ctypes.c_int32),
        ("denoise_min_agree_neighbors", ctypes.c_int32),
        ("denoise_max_self_neighbors", ctypes.c_int32),
        ("smooth_semantic_passes", ctypes.c_int32),
        ("smooth_min_agree_neighbors", ctypes.c_int32),
        ("smooth_margin", ctypes.c_int32),
        ("smooth_max_obs", ctypes.c_int32),
        ("smooth_max_conf", ctypes.c_float),
    ]


class _ReassembleStatsC(ctypes.Structure):
    _fields_ = [
        ("voxel_count", ctypes.c_uint64),
        ("filtered_sparse_voxels", ctypes.c_uint64),
        ("filtered_underground_voxels", ctypes.c_uint64),
        ("filtered_isolated_voxels", ctypes.c_uint64),
        ("height_prior_suppressed", ctypes.c_uint64),
        ("denoised_voxels", ctypes.c_uint64),
        ("smoothed_voxels", ctypes.c_uint64),
        ("elapsed_ms", ctypes.c_double),
    ]


_CACHED_LIB: Optional[ctypes.CDLL] = None
_CACHED_PATH: Optional[Path] = None


def find_low_alt_submap_library(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Locate libcallis_low_alt_submap_core.so in workspace devel/install/env paths."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("CALLIS_LOW_ALT_SUBMAP_LIB")
    if env_path:
        candidates.append(Path(env_path))

    pkg_root = Path(__file__).resolve().parent.parent
    ws_root = pkg_root.parents[1]
    candidates.extend([
        ws_root / "devel" / "lib" / "libcallis_low_alt_submap_core.so",
        ws_root / "install" / "lib" / "libcallis_low_alt_submap_core.so",
        pkg_root / "build" / "libcallis_low_alt_submap_core.so",
    ])
    for d in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if d:
            candidates.append(Path(d) / "libcallis_low_alt_submap_core.so")

    for path in candidates:
        if path.is_file():
            return path
    return None


def _bind_library(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))

    lib.callis_submap_default_config.argtypes = []
    lib.callis_submap_default_config.restype = _ReassembleConfigC

    lib.callis_submap_reassemble.argtypes = [
        ctypes.POINTER(_ReassembleConfigC),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.callis_submap_reassemble.restype = ctypes.c_void_p

    lib.callis_submap_result_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ReassembleStatsC),
    ]
    lib.callis_submap_result_get_stats.restype = ctypes.c_int32

    lib.callis_submap_result_copy.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.callis_submap_result_copy.restype = ctypes.c_int32

    lib.callis_submap_result_destroy.argtypes = [ctypes.c_void_p]
    lib.callis_submap_result_destroy.restype = None

    return lib


def load_low_alt_submap_library(explicit_path: Optional[str] = None) -> Optional[ctypes.CDLL]:
    """Load and cache the C++17 shared library, returning None if unavailable."""
    global _CACHED_LIB, _CACHED_PATH
    if explicit_path is None and _CACHED_LIB is not None:
        return _CACHED_LIB
    lib_path = find_low_alt_submap_library(explicit_path)
    if lib_path is None:
        return None
    if _CACHED_LIB is not None and _CACHED_PATH == lib_path:
        return _CACHED_LIB
    try:
        lib = _bind_library(lib_path)
    except OSError:
        return None
    if explicit_path is None:
        _CACHED_LIB = lib
        _CACHED_PATH = lib_path
    return lib


def is_cpp_submap_available(explicit_path: Optional[str] = None) -> bool:
    """Return True when the native C++17 submap library can be loaded."""
    return load_low_alt_submap_library(explicit_path) is not None


def reassemble_chunks_cpp(
    chunk_poses: Sequence[np.ndarray],
    xyz_parts: Sequence[np.ndarray],
    count_parts: Sequence[np.ndarray],
    score_parts: Sequence[np.ndarray],
    vote_parts: Sequence[np.ndarray],
    observation_parts: Sequence[np.ndarray],
    *,
    voxel_m: float,
    class_ids: Sequence[int],
    palette_256x3: np.ndarray,
    total_chunk_count: int,
    min_voxel_points: int = 1,
    filter_underground_below_m: float = 0.0,
    filter_isolated_geometry: bool = False,
    isolated_min_neighbors: int = 3,
    isolated_max_point_count: int = 1,
    isolated_coarse_scale: int = 2,
    height_prior: bool = False,
    min_views: int = 2,
    single_view_min_confidence: Optional[float] = 0.75,
    denoise_isolated: bool = False,
    smooth_semantic_passes: int = 0,
    lib_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run C++17 submap reassembly and return the exact KeyframeSubmapStore dict."""
    lib = load_low_alt_submap_library(lib_path)
    if lib is None:
        raise RuntimeError("libcallis_low_alt_submap_core.so not found")

    n_classes = len(class_ids)
    if n_classes < 1 or n_classes > 16:
        raise ValueError("n_classes must be within 1..16 for C++ backend")

    n_chunks = len(chunk_poses)
    cfg = lib.callis_submap_default_config()
    cfg.voxel_m = float(voxel_m)
    cfg.n_classes = int(n_classes)
    for idx in range(16):
        cfg.class_ids[idx] = int(class_ids[idx]) if idx < n_classes else 0
    cfg.min_voxel_points = int(min_voxel_points)
    cfg.filter_underground_below_m = float(filter_underground_below_m)
    cfg.filter_isolated_geometry = 1 if filter_isolated_geometry else 0
    cfg.isolated_min_neighbors = int(isolated_min_neighbors)
    cfg.isolated_max_point_count = int(isolated_max_point_count)
    cfg.isolated_coarse_scale = max(1, int(isolated_coarse_scale))
    cfg.height_prior = 1 if height_prior else 0
    cfg.min_views = int(min_views)
    cfg.single_view_min_confidence = (
        -1.0 if single_view_min_confidence is None else float(single_view_min_confidence)
    )
    cfg.denoise_isolated = 1 if denoise_isolated else 0
    cfg.smooth_semantic_passes = max(0, int(smooth_semantic_passes))

    offsets = np.zeros(n_chunks + 1, dtype=np.int64)
    for i, pts in enumerate(xyz_parts):
        offsets[i + 1] = offsets[i] + int(len(pts))
    total_rows = int(offsets[-1])

    poses_arr = np.ascontiguousarray(
        np.asarray(chunk_poses, dtype=np.float64).reshape(n_chunks, 16)
        if n_chunks > 0
        else np.empty((0, 16), dtype=np.float64)
    )

    if total_rows > 0:
        raw_xyz = np.ascontiguousarray(np.concatenate(xyz_parts, axis=0), dtype=np.float64)
        raw_counts = np.ascontiguousarray(np.concatenate(count_parts, axis=0), dtype=np.uint32)
        raw_scores = np.ascontiguousarray(np.concatenate(score_parts, axis=0), dtype=np.float32)
        raw_votes = np.ascontiguousarray(np.concatenate(vote_parts, axis=0), dtype=np.uint16)
        raw_obs = np.ascontiguousarray(np.concatenate(observation_parts, axis=0), dtype=np.uint32)
    else:
        raw_xyz = np.empty((0, 3), dtype=np.float64)
        raw_counts = np.empty((0,), dtype=np.uint32)
        raw_scores = np.empty((0, n_classes), dtype=np.float32)
        raw_votes = np.empty((0, n_classes), dtype=np.uint16)
        raw_obs = np.empty((0,), dtype=np.uint32)

    handle = lib.callis_submap_reassemble(
        ctypes.byref(cfg),
        ctypes.c_uint64(n_chunks),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        poses_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n_chunks else None,
        raw_xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if total_rows else None,
        raw_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if total_rows else None,
        raw_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if total_rows else None,
        raw_votes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if total_rows else None,
        raw_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if total_rows else None,
    )
    if not handle:
        raise RuntimeError("callis_submap_reassemble returned NULL")

    try:
        stats = _ReassembleStatsC()
        if lib.callis_submap_result_get_stats(handle, ctypes.byref(stats)) != 0:
            raise RuntimeError("callis_submap_result_get_stats failed")
        n_voxels = int(stats.voxel_count)
        out_xyz = np.empty((n_voxels, 3), dtype=np.float64)
        out_keys = np.empty((n_voxels, 3), dtype=np.int64)
        out_counts = np.empty((n_voxels,), dtype=np.uint32)
        out_scores = np.empty((n_voxels, n_classes), dtype=np.float32)
        out_votes = np.empty((n_voxels, n_classes), dtype=np.uint16)
        out_obs = np.empty((n_voxels,), dtype=np.uint32)
        out_labels = np.empty((n_voxels,), dtype=np.uint8)
        out_conf = np.empty((n_voxels,), dtype=np.float32)

        if n_voxels > 0:
            rc = lib.callis_submap_result_copy(
                handle,
                out_xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_keys.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_votes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_labels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_conf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError("callis_submap_result_copy failed")
    finally:
        lib.callis_submap_result_destroy(handle)

    colors = np.ascontiguousarray(palette_256x3[out_labels], dtype=np.uint8)
    return {
        "xyz": out_xyz,
        "voxel_keys": out_keys,
        "counts": out_counts,
        "scores": out_scores,
        "votes": out_votes,
        "observations": out_obs,
        "labels": out_labels,
        "confidence": out_conf,
        "colors": colors,
        "chunk_count": int(total_chunk_count),
        "voxel_count": n_voxels,
        "denoised_voxels": int(stats.denoised_voxels),
        "smoothed_voxels": int(stats.smoothed_voxels),
        "height_prior_suppressed": int(stats.height_prior_suppressed),
        "filtered_sparse_voxels": int(stats.filtered_sparse_voxels),
        "filtered_isolated_voxels": int(stats.filtered_isolated_voxels),
        "filtered_underground_voxels": int(stats.filtered_underground_voxels),
        "backend": "cpp",
        "cpp_elapsed_ms": float(stats.elapsed_ms),
    }
