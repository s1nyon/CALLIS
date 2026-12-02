"""Zero-ABI-conflict Python ctypes wrapper for libcallis_aerial_fusion_core.so.

Works identically across Python 3.8 (ROS Noetic container) and Python 3.10+ (host),
sharing the exact C++17 high-altitude sliding-window semantic fusion engine used by
`aerial_semantic_fusion_node`.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

TRAINABLE_IDS = np.array([1, 2, 3, 5, 6, 7, 8], dtype=np.uint8)
NUM_CLASSES = 7


class _ConfigC(ctypes.Structure):
    _fields_ = [
        ("voxel_m", ctypes.c_double),
        ("chunk_size_m", ctypes.c_double),
        ("active_window_radius_m", ctypes.c_double),
        ("fuse_chunk_radius_m", ctypes.c_double),
        ("z_buffer_tol_m", ctypes.c_double),
        ("min_depth_m", ctypes.c_double),
        ("max_depth_m", ctypes.c_double),
        ("min_confidence", ctypes.c_float),
        ("min_views", ctypes.c_int32),
        ("single_view_min_conf", ctypes.c_float),
        ("weight_ref_alt_m", ctypes.c_float),
        ("weight_scale_m", ctypes.c_float),
        ("max_frozen_chunks", ctypes.c_uint64),
    ]


class _StatsC(ctypes.Structure):
    _fields_ = [
        ("active_voxels", ctypes.c_uint64),
        ("peak_active_voxels", ctypes.c_uint64),
        ("active_chunks", ctypes.c_uint64),
        ("frozen_chunks", ctypes.c_uint64),
        ("total_evicted_chunks", ctypes.c_uint64),
        ("fused_rgb_frames", ctypes.c_uint64),
        ("last_insert_ms", ctypes.c_double),
        ("last_fuse_ms", ctypes.c_double),
    ]


def find_aerial_fusion_library(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Locate libcallis_aerial_fusion_core.so in workspace devel/install/env paths."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("CALLIS_AERIAL_FUSION_LIB")
    if env_path:
        candidates.append(Path(env_path))

    pkg_root = Path(__file__).resolve().parents[2]
    ws_root = pkg_root.parents[1]
    candidates.extend([
        ws_root / "devel" / "lib" / "libcallis_aerial_fusion_core.so",
        ws_root / "install" / "lib" / "libcallis_aerial_fusion_core.so",
        pkg_root / "build" / "libcallis_aerial_fusion_core.so",
    ])
    for d in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if d:
            candidates.append(Path(d) / "libcallis_aerial_fusion_core.so")

    for path in candidates:
        if path.is_file():
            return path
    return None


def _bind_library(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))

    lib.callis_aerial_fusion_default_config.argtypes = []
    lib.callis_aerial_fusion_default_config.restype = _ConfigC

    lib.callis_aerial_fusion_create.argtypes = [ctypes.POINTER(_ConfigC)]
    lib.callis_aerial_fusion_create.restype = ctypes.c_void_p

    lib.callis_aerial_fusion_destroy.argtypes = [ctypes.c_void_p]
    lib.callis_aerial_fusion_destroy.restype = None

    lib.callis_aerial_fusion_reset.argtypes = [ctypes.c_void_p]
    lib.callis_aerial_fusion_reset.restype = None

    lib.callis_aerial_fusion_insert_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.callis_aerial_fusion_insert_f64.restype = ctypes.c_uint64

    lib.callis_aerial_fusion_insert_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.callis_aerial_fusion_insert_f32.restype = ctypes.c_uint64

    lib.callis_aerial_fusion_fuse_rgb.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.callis_aerial_fusion_fuse_rgb.restype = ctypes.c_uint64

    lib.callis_aerial_fusion_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_StatsC),
    ]
    lib.callis_aerial_fusion_get_stats.restype = ctypes.c_int32

    lib.callis_aerial_fusion_finalize_all.argtypes = [ctypes.c_void_p]
    lib.callis_aerial_fusion_finalize_all.restype = ctypes.c_void_p

    lib.callis_aerial_fusion_snapshot_active.argtypes = [ctypes.c_void_p]
    lib.callis_aerial_fusion_snapshot_active.restype = ctypes.c_void_p

    lib.callis_map_snapshot_size.argtypes = [ctypes.c_void_p]
    lib.callis_map_snapshot_size.restype = ctypes.c_uint64

    lib.callis_map_snapshot_copy.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.callis_map_snapshot_copy.restype = ctypes.c_int32

    lib.callis_map_snapshot_destroy.argtypes = [ctypes.c_void_p]
    lib.callis_map_snapshot_destroy.restype = None

    lib.callis_aerial_fusion_pop_frozen_count.argtypes = [ctypes.c_void_p]
    lib.callis_aerial_fusion_pop_frozen_count.restype = ctypes.c_uint64

    lib.callis_aerial_fusion_get_staged_frozen_meta.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.callis_aerial_fusion_get_staged_frozen_meta.restype = ctypes.c_int32

    lib.callis_aerial_fusion_copy_staged_frozen.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.callis_aerial_fusion_copy_staged_frozen.restype = ctypes.c_int32

    return lib


class CppHighAltSlidingWindowFusion:
    """Drop-in C++17 accelerator matching HighAltSlidingWindowFusion API."""

    def __init__(
        self,
        voxel_m: float = 0.20,
        chunk_size_m: float = 40.0,
        active_window_radius_m: float = 180.0,
        fuse_chunk_radius_m: float = 135.0,
        z_buffer_tol_m: float = 0.65,
        min_depth_m: float = 10.0,
        max_depth_m: float = 260.0,
        min_confidence: float = 0.35,
        min_views: int = 2,
        single_view_min_conf: float = 0.72,
        weight_ref_alt_m: float = 105.0,
        weight_scale_m: float = 80.0,
        max_frozen_chunks: int = 0,
        lib_path: Optional[str] = None,
    ) -> None:
        resolved = find_aerial_fusion_library(lib_path)
        if resolved is None:
            raise FileNotFoundError(
                "libcallis_aerial_fusion_core.so not found; build callis_semantic_fusion_3d first"
            )
        self.lib_path = resolved
        self._lib = _bind_library(resolved)
        cfg = self._lib.callis_aerial_fusion_default_config()
        cfg.voxel_m = float(voxel_m)
        cfg.chunk_size_m = float(chunk_size_m)
        cfg.active_window_radius_m = float(active_window_radius_m)
        cfg.fuse_chunk_radius_m = float(fuse_chunk_radius_m)
        cfg.z_buffer_tol_m = float(z_buffer_tol_m)
        cfg.min_depth_m = float(min_depth_m)
        cfg.max_depth_m = float(max_depth_m)
        cfg.min_confidence = float(min_confidence)
        cfg.min_views = int(min_views)
        cfg.single_view_min_conf = float(single_view_min_conf)
        cfg.weight_ref_alt_m = float(weight_ref_alt_m)
        cfg.weight_scale_m = float(weight_scale_m)
        cfg.max_frozen_chunks = int(max_frozen_chunks)

        self._handle = self._lib.callis_aerial_fusion_create(ctypes.byref(cfg))
        if not self._handle:
            raise RuntimeError("failed to create C++ AerialSlidingWindowFusion handle")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.callis_aerial_fusion_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        self._lib.callis_aerial_fusion_reset(self._handle)

    def insert_world_scan(self, world_pts: np.ndarray, uav_xy: np.ndarray) -> int:
        if world_pts.shape[0] == 0:
            return 0
        if world_pts.dtype == np.float32:
            arr = np.ascontiguousarray(world_pts, dtype=np.float32)
            evicted = self._lib.callis_aerial_fusion_insert_f32(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                arr.shape[0],
                float(uav_xy[0]),
                float(uav_xy[1]),
            )
        else:
            arr = np.ascontiguousarray(world_pts, dtype=np.float64)
            evicted = self._lib.callis_aerial_fusion_insert_f64(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                arr.shape[0],
                float(uav_xy[0]),
                float(uav_xy[1]),
            )
        return int(evicted)

    def fuse_rgb_frame(
        self,
        pose_world_base,
        R_base_cam: np.ndarray,
        t_base_cam: np.ndarray,
        K: np.ndarray,
        class_id_img: np.ndarray,
        conf_img_f32: np.ndarray,
    ) -> int:
        R_wc = np.ascontiguousarray(pose_world_base.rot_eb @ R_base_cam, dtype=np.float64)
        t_wc = np.ascontiguousarray(
            pose_world_base.pos_enu + pose_world_base.rot_eb @ t_base_cam,
            dtype=np.float64,
        )
        return self.fuse_rgb_frame_wc(R_wc, t_wc, K, class_id_img, conf_img_f32)

    def fuse_rgb_frame_wc(
        self,
        R_wc: np.ndarray,
        t_wc: np.ndarray,
        K: np.ndarray,
        class_id_img: np.ndarray,
        conf_img_f32: np.ndarray,
    ) -> int:
        H, W = class_id_img.shape[:2]
        R_arr = np.ascontiguousarray(R_wc, dtype=np.float64)
        t_arr = np.ascontiguousarray(t_wc, dtype=np.float64)
        cid_arr = np.ascontiguousarray(class_id_img, dtype=np.uint8)
        conf_arr = np.ascontiguousarray(conf_img_f32, dtype=np.float32)

        updated = self._lib.callis_aerial_fusion_fuse_rgb(
            self._handle,
            R_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(K[0, 0]),
            float(K[1, 1]),
            float(K[0, 2]),
            float(K[1, 2]),
            int(W),
            int(H),
            cid_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            conf_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return int(updated)

    def stats(self) -> Dict[str, float]:
        s = _StatsC()
        rc = self._lib.callis_aerial_fusion_get_stats(self._handle, ctypes.byref(s))
        if rc != 0:
            raise RuntimeError("callis_aerial_fusion_get_stats failed")
        return {
            "active_voxels": int(s.active_voxels),
            "peak_active_voxels": int(s.peak_active_voxels),
            "active_chunks": int(s.active_chunks),
            "frozen_chunks": int(s.frozen_chunks),
            "total_evicted_chunks": int(s.total_evicted_chunks),
            "fused_rgb_frames": int(s.fused_rgb_frames),
            "last_insert_ms": float(s.last_insert_ms),
            "last_fuse_ms": float(s.last_fuse_ms),
        }

    @property
    def peak_active_voxels(self) -> int:
        return int(self.stats()["peak_active_voxels"])

    @property
    def fused_rgb_frames(self) -> int:
        return int(self.stats()["fused_rgb_frames"])

    def pop_frozen_chunks(self) -> List[Dict[str, object]]:
        count = int(self._lib.callis_aerial_fusion_pop_frozen_count(self._handle))
        chunks: List[Dict[str, object]] = []
        for idx in range(count):
            cx = ctypes.c_int32()
            cy = ctypes.c_int32()
            n_vox = ctypes.c_uint64()
            rc = self._lib.callis_aerial_fusion_get_staged_frozen_meta(
                self._handle, idx, ctypes.byref(cx), ctypes.byref(cy), ctypes.byref(n_vox)
            )
            if rc != 0:
                continue
            n = int(n_vox.value)
            xyz = np.empty((n, 3), dtype=np.float32)
            labels = np.empty((n,), dtype=np.uint8)
            conf = np.empty((n,), dtype=np.float32)
            obs = np.empty((n,), dtype=np.int32)
            counts = np.empty((n,), dtype=np.int32)
            scores = np.empty((n, NUM_CLASSES), dtype=np.float32)
            if n > 0:
                self._lib.callis_aerial_fusion_copy_staged_frozen(
                    self._handle,
                    idx,
                    xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    labels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    conf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    obs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
            chunks.append(
                {
                    "chunk_x": int(cx.value),
                    "chunk_y": int(cy.value),
                    "xyz": xyz,
                    "labels": labels,
                    "confidence": conf,
                    "observation_counts": obs,
                    "point_counts": counts,
                    "class_scores": scores,
                }
            )
        return chunks

    def _export_snapshot(self, snap_handle: int, palette: Dict[int, np.ndarray]) -> dict:
        if not snap_handle:
            return {}
        try:
            n = int(self._lib.callis_map_snapshot_size(snap_handle))
            if n == 0:
                return {}
            xyz = np.empty((n, 3), dtype=np.float32)
            labels = np.empty((n,), dtype=np.uint8)
            conf = np.empty((n,), dtype=np.float32)
            obs = np.empty((n,), dtype=np.int32)
            counts = np.empty((n,), dtype=np.int32)
            scores = np.empty((n, NUM_CLASSES), dtype=np.float32)

            rc = self._lib.callis_map_snapshot_copy(
                snap_handle,
                xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                labels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                conf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                obs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError("callis_map_snapshot_copy failed")
        finally:
            self._lib.callis_map_snapshot_destroy(snap_handle)

        rgb = np.empty((n, 3), dtype=np.uint8)
        default_col = palette.get(0, np.array([100, 116, 139], dtype=np.uint8))
        rgb[:] = default_col
        for cid, col in palette.items():
            mask = labels == cid
            if np.any(mask):
                rgb[mask] = col

        return {
            "xyz": xyz,
            "rgb": rgb,
            "labels": labels,
            "label": labels,
            "confidence": conf,
            "observation_counts": obs,
            "point_counts": counts,
            "class_scores": scores,
            "semantic_ids_by_channel": TRAINABLE_IDS,
        }

    def finalize(self, palette: Dict[int, np.ndarray]) -> dict:
        snap = self._lib.callis_aerial_fusion_finalize_all(self._handle)
        return self._export_snapshot(snap, palette)

    def snapshot_active(self, palette: Dict[int, np.ndarray]) -> dict:
        snap = self._lib.callis_aerial_fusion_snapshot_active(self._handle)
        return self._export_snapshot(snap, palette)
