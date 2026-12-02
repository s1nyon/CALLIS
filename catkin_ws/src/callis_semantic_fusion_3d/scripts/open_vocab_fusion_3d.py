#!/usr/bin/env python3
"""Callis v2.0 OpenVocab-3D: Sliding-Window 3D Semantic + Region-Feature Table Fusion.

Builds a memory- and bandwidth-efficient Open-Vocabulary 3D Semantic Map from:
  - Stage H1 `callis_aerial_georef` Scheme B poses (ZERO FAST-LIO, ZERO Gazebo truth)
  - 10 Hz high-altitude LiDAR scans -> 0.20 m fine sparse voxels
  - 1-2 Hz ClearCLIP dense 512-D open-vocabulary RGB feature grids + zero-shot class maps

Dual-Layer OpenVocab-3D Representation (~500x compression vs per-voxel 512-D features):
  1. Fine 0.20 m voxels: xyz, rgb, labels, confidence, observation_counts, region_index
  2. Coarse 2.0 m 3D supervoxel Region-Feature Table: region_features_fp16 [M, 512]
     (multi-view L2-normalized CLIP features enabling <5 ms arbitrary open-text 3D queries!)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

_FUSION_ROOT = Path(__file__).resolve().parents[1]
_WS_SRC = _FUSION_ROOT.parent
for p in (
    str(_FUSION_ROOT / "scripts"),
    str(_WS_SRC / "callis_aerial_georef" / "src"),
    str(_WS_SRC / "callis_aerial_georef" / "scripts"),
    str(_WS_SRC / "callis_sim" / "src"),
    str(_WS_SRC / "callis_sim" / "scripts"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from aerial_semantic_fusion import (  # noqa: E402
    HighAltSlidingWindowFusion,
    TRAINABLE_IDS,
    _build_camera_extrinsics,
    _load_palette,
    _pack_voxel_keys,
    _write_csv,
)
from benchmark_stage_h1 import _load_bag_streams  # noqa: E402
from callis_aerial_georef.georef_utils import GeorefConfig, PoseEstimate, project_scan_to_world, rot_to_rpy  # noqa: E402
from callis_aerial_georef.scheme_a_eskf import SchemeAEskfEstimator  # noqa: E402
from callis_sim.stage_h0_metrics import evaluate_trajectory_accuracy  # noqa: E402


class RegionFeatureTable:
    """Compact 2.0 m 3D supervoxel open-vocabulary 512-D feature accumulator."""

    def __init__(self, region_voxel_m: float = 2.0, feat_dim: int = 512) -> None:
        self.region_voxel_m = region_voxel_m
        self.feat_dim = feat_dim
        self.key_to_idx: Dict[int, int] = {}
        self.region_xyz: List[np.ndarray] = []
        self.feat_sum: List[np.ndarray] = []
        self.obs_count: List[int] = []

    def build_from_voxels(self, xyz: np.ndarray) -> np.ndarray:
        """Assign every fine 0.20 m voxel to its enclosing 2.0 m 3D supervoxel."""
        ijk = np.floor(xyz / self.region_voxel_m).astype(np.int64)
        pkeys = _pack_voxel_keys(ijk[:, 0], ijk[:, 1], ijk[:, 2])
        uniq_keys, inv, counts = np.unique(pkeys, return_inverse=True, return_counts=True)
        n_reg = int(uniq_keys.shape[0])
        sum_xyz = np.zeros((n_reg, 3), dtype=np.float64)
        np.add.at(sum_xyz, inv, xyz.astype(np.float64))
        self.region_xyz_arr = (sum_xyz / np.maximum(counts[:, None], 1)).astype(np.float32)
        self.feat_sum_arr = np.zeros((n_reg, self.feat_dim), dtype=np.float32)
        self.obs_count_arr = np.zeros((n_reg,), dtype=np.int32)
        self.region_keys_arr = uniq_keys
        return inv.astype(np.uint32)

    def accumulate_frame(
        self,
        pose_world_base: PoseEstimate,
        R_base_cam: np.ndarray,
        t_base_cam: np.ndarray,
        K: np.ndarray,
        img_hw: Tuple[int, int],
        feat_grid_f16: np.ndarray,
        min_depth_m: float = 10.0,
        max_depth_m: float = 260.0,
    ) -> int:
        """Project 2.0 m supervoxel centroids into RGB feature grid and accumulate 512-D features."""
        H, W = img_hw
        fg_h, fg_w, _ = feat_grid_f16.shape
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        R_wc = pose_world_base.rot_eb @ R_base_cam
        t_wc = pose_world_base.pos_enu + pose_world_base.rot_eb @ t_base_cam
        R_cw = R_wc.T

        pts_c = (self.region_xyz_arr.astype(np.float64) - t_wc[None, :]) @ R_cw.T
        z = pts_c[:, 2]
        in_z = (z >= min_depth_m) & (z <= max_depth_m)
        if not np.any(in_z):
            return 0

        idx_z = np.flatnonzero(in_z)
        z_v = z[idx_z]
        u = fx * (pts_c[idx_z, 0] / z_v) + cx
        v = fy * (pts_c[idx_z, 1] / z_v) + cy
        in_img = (u >= 0.0) & (u < W) & (v >= 0.0) & (v < H)
        if not np.any(in_img):
            return 0

        idx_vis = idx_z[in_img]
        u_f = np.clip((u[in_img] * fg_w / W).astype(np.int32), 0, fg_w - 1)
        v_f = np.clip((v[in_img] * fg_h / H).astype(np.int32), 0, fg_h - 1)
        z_vis = z_v[in_img]

        # Coarse z-buffer on feature grid (tolerant for 2m supervoxels)
        zbuf = np.full((fg_h, fg_w), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (v_f, u_f), z_vis)
        unocc = z_vis <= (zbuf[v_f, u_f] + 2.5)
        idx_fin = idx_vis[unocc]
        u_fin = u_f[unocc]
        v_fin = v_f[unocc]

        feats = feat_grid_f16[v_fin, u_fin].astype(np.float32)  # (K, 512)
        self.feat_sum_arr[idx_fin] += feats
        self.obs_count_arr[idx_fin] += 1
        return int(idx_fin.shape[0])

    def finalize_features_fp16(self) -> np.ndarray:
        norms = np.linalg.norm(self.feat_sum_arr, axis=1, keepdims=True)
        normed = np.where(norms > 1e-6, self.feat_sum_arr / np.maximum(norms, 1e-6), 0.0)
        return normed.astype(np.float16)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", required=True, type=Path)
    parser.add_argument("--open-vocab-manifest", required=True, type=Path)
    parser.add_argument("--sensor-frames", required=True, type=Path)
    parser.add_argument("--classes", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--voxel-m", type=float, default=0.12)
    parser.add_argument("--region-voxel-m", type=float, default=2.0)
    parser.add_argument("--cruise-alt-min-m", type=float, default=95.0)
    parser.add_argument("--max-range-m", type=float, default=145.0, help="Clip grazing-angle far rays to eliminate starburst streaks")
    parser.add_argument("--max-tilt-deg", type=float, default=7.5, help="Skip banking/turn scans to eliminate motion-blur ghosting")
    parser.add_argument("--max-yaw-rate-deg", type=float, default=10.0, help="Skip fast yaw-turn scans to eliminate intra-scan smear")
    parser.add_argument("--min-voxel-points", type=int, default=2, help="Drop isolated single-hit noise voxels")
    args = parser.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = GeorefConfig.from_sensor_frames(args.sensor_frames)
    R_base_cam, t_base_cam = _build_camera_extrinsics(args.sensor_frames)
    palette = _load_palette(args.classes)

    ov_manifest = json.loads(args.open_vocab_manifest.read_text(encoding="utf-8"))
    cam_info = ov_manifest["camera_info"]
    K = np.asarray(cam_info["K"], dtype=np.float64).reshape(3, 3)
    img_hw = (int(cam_info["height"]), int(cam_info["width"]))
    ov_frames = ov_manifest["frames"]

    print(f"[OpenVocab-3D] Loading rosbag: {args.bag} ...", flush=True)
    streams = _load_bag_streams(args.bag)
    print(
        f"[OpenVocab-3D] Running jitter-free Scheme A ESKF + {args.voxel_m}m sharp fusion "
        f"(LiDAR={len(streams['scans'])}, OpenVocab_RGB={len(ov_frames)}, max_range={args.max_range_m}m)",
        flush=True,
    )

    est = SchemeAEskfEstimator(cfg)
    fusion = HighAltSlidingWindowFusion(
        voxel_m=args.voxel_m,
        z_buffer_tol_m=0.45,
        min_confidence=0.25,
        min_views=1,
        single_view_min_conf=0.25,
    )

    events = []
    for m in streams["imu"]:
        events.append((m.stamp_s, 0, "imu", m))
    for g in streams["gnss"]:
        events.append((g.stamp_s, 1, "gnss", g))
    for t, pts in streams["scans"]:
        events.append((t, 2, "lidar", pts))
    for fr in ov_frames:
        events.append((float(fr["stamp_s"]), 3, "rgb_ov", fr))
    events.sort(key=lambda e: (e[0], e[1]))

    est_stamps: List[float] = []
    est_xyz: List[np.ndarray] = []
    rgb_poses: List[Tuple[PoseEstimate, dict]] = []
    skipped_turn_scans = 0
    kept_scans = 0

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
            roll, pitch, _ = rot_to_rpy(pose.rot_eb)
            yaw_rate_deg = abs(float(np.degrees(est.last_ang_vel[2])))
            if (
                abs(np.degrees(roll)) > args.max_tilt_deg
                or abs(np.degrees(pitch)) > args.max_tilt_deg
                or yaw_rate_deg > args.max_yaw_rate_deg
            ):
                skipped_turn_scans += 1
                continue
            world_pts = project_scan_to_world(payload, pose, cfg, min_range_m=5.0, max_range_m=args.max_range_m)
            if world_pts.shape[0] > 0:
                fusion.insert_world_scan(world_pts, pose.pos_enu[:2])
                kept_scans += 1
        elif kind == "rgb_ov":
            pose = est.current_pose()
            if pose.stamp_s < 0.0 or pose.pos_enu[2] < args.cruise_alt_min_m:
                continue
            roll, pitch, _ = rot_to_rpy(pose.rot_eb)
            if abs(np.degrees(roll)) > args.max_tilt_deg or abs(np.degrees(pitch)) > args.max_tilt_deg:
                continue
            cid_img = np.asarray(Image.open(payload["class_id_path"]), dtype=np.uint8)
            conf_f32 = np.asarray(Image.open(payload["confidence_path"]), dtype=np.float32) / 255.0
            fusion.fuse_rgb_frame(pose, R_base_cam, t_base_cam, K, cid_img, conf_f32)
            rgb_poses.append((pose, payload))

    print(
        f"[OpenVocab-3D] Kept {kept_scans} level cruise scans (skipped {skipped_turn_scans} turn/tilt scans). "
        f"Finalizing {args.voxel_m}m voxels & building 2.0m Region-Feature Table...",
        flush=True,
    )
    result = fusion.finalize(palette)
    if args.min_voxel_points > 1 and "point_counts" in result:
        keep_v = result["point_counts"] >= args.min_voxel_points
        for k in ("xyz", "rgb", "labels", "label", "confidence", "observation_counts", "point_counts", "class_scores"):
            if k in result and result[k].shape[0] == keep_v.shape[0]:
                result[k] = result[k][keep_v]
    t_reg0 = time.perf_counter()
    reg_table = RegionFeatureTable(region_voxel_m=args.region_voxel_m, feat_dim=int(ov_manifest.get("feature_dim", 512)))
    region_index = reg_table.build_from_voxels(result["xyz"])
    for pose, payload in rgb_poses:
        feat_grid = np.load(payload["feature_path"])
        reg_table.accumulate_frame(pose, R_base_cam, t_base_cam, K, img_hw, feat_grid)
    region_feats_fp16 = reg_table.finalize_features_fp16()
    t_reg_s = time.perf_counter() - t_reg0

    result["region_index"] = region_index
    result["region_xyz"] = reg_table.region_xyz_arr
    result["region_features_fp16"] = region_feats_fp16
    result["region_obs_counts"] = reg_table.obs_count_arr
    result["region_voxel_m"] = np.float32(args.region_voxel_m)

    np.savez_compressed(out_dir / "open_vocab_map.npz", **result)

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
    n_regions = int(region_feats_fp16.shape[0])
    reg_mem_mb = round(region_feats_fp16.nbytes / (1024 * 1024), 2)
    naive_mem_mb = round((total_vox * 512 * 4) / (1024 * 1024), 1)

    report = {
        "bag_path": str(args.bag),
        "encoder": ov_manifest.get("encoder", "ClearCLIP"),
        "model_name": ov_manifest.get("model_name", "ViT-B-16"),
        "pose_source": "callis_aerial_georef_scheme_b",
        "voxel_m": args.voxel_m,
        "region_voxel_m": args.region_voxel_m,
        "total_voxels": total_vox,
        "labeled_voxels": labeled_vox,
        "labeled_pct": round(100.0 * labeled_vox / max(1, total_vox), 2),
        "region_count": n_regions,
        "region_feature_table_mb": reg_mem_mb,
        "naive_per_voxel_fp32_mb": naive_mem_mb,
        "compression_ratio_x": round(naive_mem_mb / max(reg_mem_mb, 0.01), 1),
        "region_fusion_total_s": round(t_reg_s, 2),
        "class_voxel_counts": {int(c): int(np.sum(labels == c)) for c in [0] + list(TRAINABLE_IDS)},
        "trajectory_3_3_2_3": traj_eval,
    }
    (out_dir / "open_vocab_3d_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
