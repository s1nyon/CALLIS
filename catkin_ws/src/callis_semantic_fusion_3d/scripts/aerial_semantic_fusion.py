#!/usr/bin/env python3
"""Callis v2.0 Stage H2 High-Altitude Sliding-Window 3D Semantic Fusion (Vectorized).

Replaces low-altitude FAST-LIO + 30m-clipped fusion with:
  1. Stage H1 `callis_aerial_georef` Scheme B (15-state ESKF + gated local voxel-plane
     refinement) poses — ZERO FAST-LIO, ZERO Gazebo ground truth in mapping.
  2. Vectorized spatial-chunked sliding-window sparse voxel store (40 m x 40 m chunks,
     active window radius 180 m, automatic freezing of exited chunks for bounded RAM
     under Manifold 3 16 GB constraint even on 10 km flights).
  3. Full high-altitude pinhole projection (depth [10 m, 260 m]) with vectorized pixel
     z-buffer occlusion filtering and multi-view confidence accumulation across Callis v1
     semantic classes. Unknown voxels remain Unknown (0); no synthetic fill/interpolation.
  4. Outputs `semantic_map.npz` directly compatible with `visualization/scripts/render_semantic_hd.py --style holo`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

_FUSION_ROOT = Path(__file__).resolve().parents[1]
_WS_SRC = _FUSION_ROOT.parent
for p in (
    str(_WS_SRC / "callis_aerial_georef" / "src"),
    str(_WS_SRC / "callis_aerial_georef" / "scripts"),
    str(_WS_SRC / "callis_sim" / "src"),
    str(_WS_SRC / "callis_sim" / "scripts"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_stage_h1 import _load_bag_streams  # noqa: E402
from callis_aerial_georef.georef_utils import (  # noqa: E402
    GeorefConfig,
    PoseEstimate,
    quat_to_rot,
    rpy_to_rot,
)
from callis_aerial_georef.scheme_b_pos_refinement import SchemeBPosRefinementEstimator  # noqa: E402
from callis_sim.stage_h0_metrics import evaluate_trajectory_accuracy  # noqa: E402

_PKG_SRC = str(_FUSION_ROOT / "src")
if _PKG_SRC not in sys.path:
    sys.path.insert(0, _PKG_SRC)
try:
    from callis_semantic_fusion_3d.cpp_aerial_fusion import (  # noqa: E402
        CppHighAltSlidingWindowFusion,
        find_aerial_fusion_library,
    )
except Exception:
    CppHighAltSlidingWindowFusion = None  # type: ignore[assignment]
    find_aerial_fusion_library = None  # type: ignore[assignment]


TRAINABLE_IDS = np.array([1, 2, 3, 5, 6, 7, 8], dtype=np.uint8)
# Lookup table mapping semantic class_id [0..255] -> channel index [0..6], or -1 for non-trainable
ID_TO_CH_LUT = np.full(256, -1, dtype=np.int16)
for _ch_i, _cid in enumerate(TRAINABLE_IDS):
    ID_TO_CH_LUT[int(_cid)] = _ch_i


def _parse_color(col) -> np.ndarray:
    if isinstance(col, str) and col.startswith("#") and len(col) == 7:
        return np.array([int(col[1:3], 16), int(col[3:5], 16), int(col[5:7], 16)], dtype=np.uint8)
    return np.asarray(col, dtype=np.uint8)


def _load_palette(classes_path: Path) -> Dict[int, np.ndarray]:
    data = json.loads(classes_path.read_text(encoding="utf-8"))
    pal: Dict[int, np.ndarray] = {0: np.array([100, 116, 139], dtype=np.uint8)}
    for cls in data.get("classes", []):
        col = cls.get("color_rgb") or cls.get("rgb") or cls.get("color") or [128, 128, 128]
        pal[int(cls["id"])] = _parse_color(col)
    return pal


def _build_camera_extrinsics(sensor_frames_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    frames = json.loads(sensor_frames_path.read_text(encoding="utf-8"))
    rgb = frames["rgb"]
    R_base_rgb = rpy_to_rot(*[float(v) for v in rgb["rpy"]])
    t_base_rgb = np.asarray(rgb["xyz"], dtype=np.float64)
    R_rgb_opt = quat_to_rot(np.asarray(rgb["optical_quaternion_xyzw"], dtype=np.float64))
    return R_base_rgb @ R_rgb_opt, t_base_rgb


def _pack_voxel_keys(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    """Pack signed 21-bit integer voxel indices into a single uint64 key."""
    bias = np.int64(1 << 20)
    ux = (ix + bias).astype(np.uint64) & np.uint64(0x1FFFFF)
    uy = (iy + bias).astype(np.uint64) & np.uint64(0x1FFFFF)
    uz = (iz + bias).astype(np.uint64) & np.uint64(0x1FFFFF)
    return (ux << np.uint64(42)) | (uy << np.uint64(21)) | uz


class _VectorizedChunk:
    """Sorted-key vectorized sparse voxel chunk (zero Python per-voxel loops)."""

    def __init__(self, voxel_m: float) -> None:
        self.voxel_m = voxel_m
        self.keys = np.zeros((0,), dtype=np.uint64)
        self.sum_xyz = np.zeros((0, 3), dtype=np.float64)
        self.counts = np.zeros((0,), dtype=np.int32)
        self.obs = np.zeros((0,), dtype=np.int32)
        self.scores = np.zeros((0, len(TRAINABLE_IDS)), dtype=np.float32)
        self._pending_pts: List[np.ndarray] = []

    def queue_points(self, pts: np.ndarray) -> None:
        if pts.shape[0] > 0:
            self._pending_pts.append(pts)

    def flush_pending(self) -> None:
        if not self._pending_pts:
            return
        pts = np.vstack(self._pending_pts)
        self._pending_pts.clear()

        ijk = np.floor(pts / self.voxel_m).astype(np.int64)
        pkeys = _pack_voxel_keys(ijk[:, 0], ijk[:, 1], ijk[:, 2])
        uniq_keys, inv, u_counts = np.unique(pkeys, return_inverse=True, return_counts=True)
        u_sum = np.zeros((uniq_keys.shape[0], 3), dtype=np.float64)
        np.add.at(u_sum, inv, pts)

        if self.keys.shape[0] == 0:
            self.keys = uniq_keys
            self.sum_xyz = u_sum
            self.counts = u_counts.astype(np.int32)
            self.obs = np.zeros((uniq_keys.shape[0],), dtype=np.int32)
            self.scores = np.zeros((uniq_keys.shape[0], len(TRAINABLE_IDS)), dtype=np.float32)
            return

        # Merge sorted uniq_keys into sorted self.keys via searchsorted
        pos = np.searchsorted(self.keys, uniq_keys)
        in_bounds = pos < self.keys.shape[0]
        matched = np.zeros(uniq_keys.shape[0], dtype=bool)
        matched[in_bounds] = self.keys[pos[in_bounds]] == uniq_keys[in_bounds]

        if np.any(matched):
            m_pos = pos[matched]
            self.sum_xyz[m_pos] += u_sum[matched]
            self.counts[m_pos] += u_counts[matched].astype(np.int32)

        new_mask = ~matched
        if np.any(new_mask):
            n_new = int(np.sum(new_mask))
            all_keys = np.concatenate((self.keys, uniq_keys[new_mask]))
            order = np.argsort(all_keys)
            self.keys = all_keys[order]
            self.sum_xyz = np.vstack((self.sum_xyz, u_sum[new_mask]))[order]
            self.counts = np.concatenate((self.counts, u_counts[new_mask].astype(np.int32)))[order]
            self.obs = np.concatenate((self.obs, np.zeros(n_new, dtype=np.int32)))[order]
            self.scores = np.vstack((self.scores, np.zeros((n_new, len(TRAINABLE_IDS)), dtype=np.float32)))[order]

    @property
    def size(self) -> int:
        return int(self.keys.shape[0])

    def centroids(self) -> np.ndarray:
        return self.sum_xyz / np.maximum(self.counts[:, None], 1)

    def export_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.flush_pending()
        if self.keys.shape[0] == 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0, len(TRAINABLE_IDS)), dtype=np.float32),
            )
        return self.centroids().astype(np.float32), self.counts, self.obs, self.scores


class HighAltSlidingWindowFusion:
    """Memory-bounded vectorized spatial-chunked sliding-window 3D semantic fusion."""

    def __init__(
        self,
        voxel_m: float = 0.20,
        chunk_size_m: float = 40.0,
        active_window_radius_m: float = 180.0,
        z_buffer_tol_m: float = 0.65,
        min_depth_m: float = 10.0,
        max_depth_m: float = 260.0,
        min_confidence: float = 0.35,
        min_views: int = 2,
        single_view_min_conf: float = 0.72,
    ) -> None:
        self.voxel_m = voxel_m
        self.chunk_size_m = chunk_size_m
        self.active_window_radius_m = active_window_radius_m
        self.z_buffer_tol_m = z_buffer_tol_m
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self.min_confidence = min_confidence
        self.min_views = min_views
        self.single_view_min_conf = single_view_min_conf

        self.active_chunks: Dict[Tuple[int, int], _VectorizedChunk] = {}
        self.frozen_exports: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.peak_active_voxels = 0
        self.fused_rgb_frames = 0

    def insert_world_scan(self, world_pts: np.ndarray, uav_xy: np.ndarray) -> None:
        if world_pts.shape[0] == 0:
            return
        ck = np.floor(world_pts[:, :2] / self.chunk_size_m).astype(np.int64)
        uniq = np.unique(ck, axis=0)
        for cx, cy in uniq:
            key = (int(cx), int(cy))
            mask = (ck[:, 0] == cx) & (ck[:, 1] == cy)
            chunk = self.active_chunks.get(key)
            if chunk is None:
                chunk = _VectorizedChunk(self.voxel_m)
                self.active_chunks[key] = chunk
            chunk.queue_points(world_pts[mask])

        # Evict chunks outside active sliding window to bound RAM (Manifold 3 16 GB)
        evict_keys = []
        for (cx, cy) in self.active_chunks:
            if math.hypot((cx + 0.5) * self.chunk_size_m - float(uav_xy[0]), (cy + 0.5) * self.chunk_size_m - float(uav_xy[1])) > self.active_window_radius_m:
                evict_keys.append((cx, cy))
        for k in evict_keys:
            ch = self.active_chunks.pop(k)
            self.frozen_exports.append(ch.export_arrays())

    def fuse_rgb_frame(
        self,
        pose_world_base: PoseEstimate,
        R_base_cam: np.ndarray,
        t_base_cam: np.ndarray,
        K: np.ndarray,
        class_id_img: np.ndarray,
        conf_img_f32: np.ndarray,
    ) -> int:
        """Fully vectorized pinhole projection + z-buffer + multi-view score accumulation."""
        H, W = class_id_img.shape[:2]
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        R_wc = pose_world_base.rot_eb @ R_base_cam
        t_wc = pose_world_base.pos_enu + pose_world_base.rot_eb @ t_base_cam
        R_cw = R_wc.T

        cam_x, cam_y = float(t_wc[0]), float(t_wc[1])
        cand_chunks: List[_VectorizedChunk] = []
        offsets: List[int] = [0]
        pts_blocks: List[np.ndarray] = []

        for (ix, iy), ch in self.active_chunks.items():
            if math.hypot((ix + 0.5) * self.chunk_size_m - cam_x, (iy + 0.5) * self.chunk_size_m - cam_y) <= 135.0:
                ch.flush_pending()
                if ch.size > 0:
                    cand_chunks.append(ch)
                    pts_blocks.append(ch.centroids())
                    offsets.append(offsets[-1] + ch.size)

        if not cand_chunks:
            return 0

        active_vox = sum(c.size for c in self.active_chunks.values())
        self.peak_active_voxels = max(self.peak_active_voxels, active_vox)

        pts_w = np.vstack(pts_blocks)
        pts_c = (pts_w - t_wc[None, :]) @ R_cw.T
        z = pts_c[:, 2]
        in_z = (z >= self.min_depth_m) & (z <= self.max_depth_m)
        if not np.any(in_z):
            return 0

        idx_z = np.flatnonzero(in_z)
        z_v = z[idx_z]
        u = np.round(fx * (pts_c[idx_z, 0] / z_v) + cx).astype(np.int32)
        v = np.round(fy * (pts_c[idx_z, 1] / z_v) + cy).astype(np.int32)
        in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not np.any(in_img):
            return 0

        idx_vis = idx_z[in_img]
        u_v = u[in_img]
        v_v = v[in_img]
        z_vis = z_v[in_img]

        # Vectorized pixel z-buffer
        zbuf = np.full((H, W), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (v_v, u_v), z_vis)
        unocc = z_vis <= (zbuf[v_v, u_v] + self.z_buffer_tol_m)
        idx_fin = idx_vis[unocc]
        u_fin = u_v[unocc]
        v_fin = v_v[unocc]
        z_fin = z_vis[unocc]

        cids = class_id_img[v_fin, u_fin]
        confs = conf_img_f32[v_fin, u_fin]
        ch_ids = ID_TO_CH_LUT[cids]
        valid = (ch_ids >= 0) & (confs >= self.min_confidence)
        if not np.any(valid):
            return 0

        idx_fin = idx_fin[valid]
        ch_ids = ch_ids[valid]
        dw = (1.0 / (1.0 + ((z_fin[valid] - 105.0) / 80.0) ** 2)).astype(np.float32)
        w_scores = (confs[valid] * dw).astype(np.float32)

        # Scatter updates back into each candidate chunk in vectorized NumPy
        for ch, start, end in zip(cand_chunks, offsets[:-1], offsets[1:]):
            in_ch = (idx_fin >= start) & (idx_fin < end)
            if not np.any(in_ch):
                continue
            loc_idx = idx_fin[in_ch] - start
            ch.obs[loc_idx] += 1
            ch.scores[loc_idx, ch_ids[in_ch]] += w_scores[in_ch]

        self.fused_rgb_frames += 1
        return int(idx_fin.shape[0])

    def finalize(self, palette: Dict[int, np.ndarray]) -> dict:
        all_exports = list(self.frozen_exports)
        for ch in self.active_chunks.values():
            all_exports.append(ch.export_arrays())
        non_empty = [a for a in all_exports if a[0].shape[0] > 0]
        if not non_empty:
            return {}
        xyz = np.vstack([a[0] for a in non_empty])
        counts = np.concatenate([a[1] for a in non_empty])
        obs = np.concatenate([a[2] for a in non_empty])
        scores = np.vstack([a[3] for a in non_empty])

        score_sum = np.sum(scores, axis=1)
        best_ch = np.argmax(scores, axis=1)
        best_score = scores[np.arange(scores.shape[0]), best_ch]
        posterior = np.where(score_sum > 1e-6, best_score / np.maximum(score_sum, 1e-6), 0.0).astype(np.float32)

        accept = (obs >= self.min_views) | ((obs == 1) & (best_score >= self.single_view_min_conf))
        labels = np.where(accept & (score_sum > 1e-6), TRAINABLE_IDS[best_ch], np.uint8(0)).astype(np.uint8)

        rgb = np.empty((labels.shape[0], 3), dtype=np.uint8)
        for cid, col in palette.items():
            mask = labels == cid
            if np.any(mask):
                rgb[mask] = col

        return {
            "xyz": xyz.astype(np.float32),
            "rgb": rgb,
            "labels": labels,
            "label": labels,
            "confidence": posterior,
            "observation_counts": obs.astype(np.int32),
            "point_counts": counts.astype(np.int32),
            "class_scores": scores.astype(np.float32),
            "semantic_ids_by_channel": TRAINABLE_IDS,
        }


def _write_csv(path: Path, stamps: np.ndarray, xyz: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stamp_s", "x", "y", "z"])
        for t, p in zip(stamps, xyz):
            w.writerow([f"{t:.6f}", f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", required=True, type=Path)
    parser.add_argument("--seg-manifest", required=True, type=Path)
    parser.add_argument("--sensor-frames", required=True, type=Path)
    parser.add_argument("--classes", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--voxel-m", type=float, default=0.20)
    parser.add_argument("--cruise-alt-min-m", type=float, default=70.0)
    parser.add_argument(
        "--backend",
        choices=("auto", "cpp", "python"),
        default="auto",
        help="Fusion engine backend (default: auto, prefers C++17 core)",
    )
    parser.add_argument("--cpp-lib", default=None, help="Optional explicit path to libcallis_aerial_fusion_core.so")
    args = parser.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = GeorefConfig.from_sensor_frames(args.sensor_frames)
    R_base_cam, t_base_cam = _build_camera_extrinsics(args.sensor_frames)
    palette = _load_palette(args.classes)

    seg_manifest = json.loads(args.seg_manifest.read_text(encoding="utf-8"))
    K = np.asarray(seg_manifest["camera_info"]["K"], dtype=np.float64).reshape(3, 3)
    seg_frames = seg_manifest["frames"]

    print(f"[H2-Fusion] Loading rosbag: {args.bag} ...", flush=True)
    streams = _load_bag_streams(args.bag)

    use_cpp = False
    if args.backend == "cpp":
        use_cpp = True
    elif args.backend == "auto" and find_aerial_fusion_library is not None:
        use_cpp = find_aerial_fusion_library(args.cpp_lib) is not None

    if use_cpp:
        if CppHighAltSlidingWindowFusion is None:
            raise RuntimeError("C++ backend requested but cpp_aerial_fusion wrapper is unavailable")
        fusion = CppHighAltSlidingWindowFusion(voxel_m=args.voxel_m, lib_path=args.cpp_lib)
        active_backend = "cpp17"
    else:
        fusion = HighAltSlidingWindowFusion(voxel_m=args.voxel_m)
        active_backend = "python"

    print(
        f"[H2-Fusion] Running Scheme B localization + sliding-window fusion (backend={active_backend}, "
        f"IMU={len(streams['imu'])}, GNSS={len(streams['gnss'])}, LiDAR={len(streams['scans'])}, RGB_seg={len(seg_frames)})",
        flush=True,
    )

    est = SchemeBPosRefinementEstimator(cfg)

    events = []
    for m in streams["imu"]:
        events.append((m.stamp_s, 0, "imu", m))
    for g in streams["gnss"]:
        events.append((g.stamp_s, 1, "gnss", g))
    for t, pts in streams["scans"]:
        events.append((t, 2, "lidar", pts))
    for fr in seg_frames:
        events.append((float(fr["stamp_s"]), 3, "rgb_seg", fr))
    events.sort(key=lambda e: (e[0], e[1]))

    est_stamps: List[float] = []
    est_xyz: List[np.ndarray] = []
    insert_times_ms: List[float] = []
    fusion_times_ms: List[float] = []

    for stamp, _, kind, payload in events:
        if kind == "imu":
            est.predict_imu(payload)
        elif kind == "gnss":
            pose = est.update_gnss(payload)
            if pose is not None and pose.stamp_s >= 0.0:
                est_stamps.append(stamp)
                est_xyz.append(pose.pos_enu.copy())
        elif kind == "lidar":
            pose = est.current_pose()
            if pose.stamp_s < 0.0 or pose.pos_enu[2] < args.cruise_alt_min_m:
                continue
            pose, world_pts = est.refine_and_project_scan(payload, prior_pose=pose)
            if world_pts.shape[0] > 0:
                t_ins = time.perf_counter()
                fusion.insert_world_scan(world_pts, pose.pos_enu[:2])
                insert_times_ms.append((time.perf_counter() - t_ins) * 1000.0)
        elif kind == "rgb_seg":
            pose = est.current_pose()
            if pose.stamp_s < 0.0 or pose.pos_enu[2] < args.cruise_alt_min_m:
                continue
            cid_img = np.asarray(Image.open(payload["class_id_path"]), dtype=np.uint8)
            conf_f32 = np.asarray(Image.open(payload["confidence_path"]), dtype=np.float32) / 255.0
            t0 = time.perf_counter()
            fusion.fuse_rgb_frame(pose, R_base_cam, t_base_cam, K, cid_img, conf_f32)
            fusion_times_ms.append((time.perf_counter() - t0) * 1000.0)

    print("[H2-Fusion] Finalizing sliding-window semantic map...", flush=True)
    result = fusion.finalize(palette)
    np.savez_compressed(out_dir / "semantic_map.npz", **result)

    est_stamps_arr = np.asarray(est_stamps, dtype=np.float64)
    est_xyz_arr = np.asarray(est_xyz, dtype=np.float64)
    _write_csv(out_dir / "trajectory.csv", est_stamps_arr, est_xyz_arr)
    _write_csv(out_dir / "truth_trajectory.csv", streams["truth_stamps"], streams["truth_xyz"])

    traj_eval = evaluate_trajectory_accuracy(
        est_stamps_arr, est_xyz_arr, streams["truth_stamps"], streams["truth_xyz"]
    )

    labels = result["labels"]
    total_vox = int(labels.shape[0])
    labeled_vox = int(np.sum(labels > 0))
    class_counts = {int(c): int(np.sum(labels == c)) for c in [0] + list(TRAINABLE_IDS)}
    ins_arr = np.asarray(insert_times_ms, dtype=np.float64) if insert_times_ms else np.array([0.0])
    ft_arr = np.asarray(fusion_times_ms, dtype=np.float64) if fusion_times_ms else np.array([0.0])

    report = {
        "bag_path": str(args.bag),
        "backend": active_backend,
        "pose_source": "callis_aerial_georef_scheme_b",
        "voxel_m": args.voxel_m,
        "total_voxels": total_vox,
        "labeled_voxels": labeled_vox,
        "labeled_pct": round(100.0 * labeled_vox / max(1, total_vox), 2),
        "peak_active_window_voxels": int(fusion.peak_active_voxels),
        "fused_rgb_frames": int(fusion.fused_rgb_frames),
        "class_voxel_counts": class_counts,
        "insert_mean_ms": round(float(np.mean(ins_arr)), 3),
        "insert_p95_ms": round(float(np.percentile(ins_arr, 95)), 3),
        "fusion_mean_ms": round(float(np.mean(ft_arr)), 2),
        "fusion_p95_ms": round(float(np.percentile(ft_arr, 95)), 2),
        "pass_10hz_fusion": bool(float(np.percentile(ft_arr, 95)) < 100.0),
        "trajectory_3_3_2_3": traj_eval,
    }
    (out_dir / "stage_h2_fusion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
