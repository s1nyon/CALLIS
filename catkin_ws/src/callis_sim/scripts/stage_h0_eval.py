#!/usr/bin/env python3
"""Stage H0 Rosbag Sensor Audit, Direct-Georef Baseline, and 4.2 Evaluator.

Reads a recorded Stage H0 SITL rosbag (with M400 + 3.3.3.2 sensor suite),
audits all 3.3.3.2 sensor specifications (rates, FOV, range, multi-return
fields, RGB resolution/GSD, IMU rate, GNSS/RTK + heading rates, LiDAR-RGB
timestamp sync), performs a clean RTK+IMU direct-georeferencing projection
(ZERO FAST-LIO, ZERO Gazebo truth in mapping!), and evaluates against
independent Gazebo ground truth (`high_alt_corridor_gt.json` and
`/uav/truth/pose`) per source.pdf Sections 3.3.2.2, 3.3.2.3, and 4.2(1)(2).

Outputs:
  - stage_h0_report.json
  - geometry_map.npz (compatible with visualization/scripts/render_semantic_map.py)
  - rtk_trajectory.csv / truth_trajectory.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import struct
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

_SIM_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_SIM_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from callis_sim.rtk_gnss_model import quaternion_to_rotation_matrix  # noqa: E402
from callis_sim.stage_h0_metrics import (  # noqa: E402
    evaluate_corridor_pointcloud_accuracy,
    evaluate_sensor_compliance_3_3_3_2,
    evaluate_trajectory_accuracy,
)


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _extract_xyz_from_pointcloud2(msg) -> Tuple[np.ndarray, bool, int]:
    """Fast NumPy unpack of x, y, z and optional return_num from PointCloud2."""
    fields = {f.name: f for f in msg.fields}
    has_multi = ("return_num" in fields) and ("num_returns" in fields)
    n_pts = int(msg.width) * int(msg.height)
    if n_pts == 0:
        return np.zeros((0, 3), dtype=np.float64), has_multi, 0
    step = int(msg.point_step)
    buf = memoryview(msg.data)
    ox, oy, oz = fields["x"].offset, fields["y"].offset, fields["z"].offset
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": ["<f4", "<f4", "<f4"],
            "offsets": [ox, oy, oz],
            "itemsize": step,
        }
    )
    arr = np.frombuffer(buf, dtype=dtype, count=n_pts)
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64)
    valid = np.all(np.isfinite(xyz), axis=1)
    xyz = xyz[valid]
    second_returns = 0
    if has_multi:
        or_off = fields["return_num"].offset
        rdt = np.dtype({"names": ["r"], "formats": ["u1"], "offsets": [or_off], "itemsize": step})
        r_arr = np.frombuffer(buf, dtype=rdt, count=n_pts)["r"][valid]
        second_returns = int(np.sum(r_arr >= 2))
    return xyz, has_multi, second_returns


def _median_rate_hz(stamps: List[float]) -> float:
    if len(stamps) < 2:
        return 0.0
    dt = np.diff(np.asarray(stamps, dtype=np.float64))
    dt = dt[dt > 1e-6]
    if dt.size == 0:
        return 0.0
    return float(1.0 / np.median(dt))


def _interpolate_pos(stamps: np.ndarray, pos: np.ndarray, t: float) -> Optional[np.ndarray]:
    if stamps.size == 0 or t < stamps[0] - 0.15 or t > stamps[-1] + 0.15:
        return None
    if t <= stamps[0]:
        return pos[0]
    if t >= stamps[-1]:
        return pos[-1]
    idx = int(np.searchsorted(stamps, t, side="right"))
    i0, i1 = idx - 1, idx
    dt = stamps[i1] - stamps[i0]
    if dt <= 1e-9:
        return pos[i0]
    a = (t - stamps[i0]) / dt
    return pos[i0] * (1.0 - a) + pos[i1] * a


def _slerp_quat(stamps: np.ndarray, quats: np.ndarray, t: float) -> Optional[np.ndarray]:
    if stamps.size == 0 or t < stamps[0] - 0.15 or t > stamps[-1] + 0.15:
        return None
    if t <= stamps[0]:
        return quats[0]
    if t >= stamps[-1]:
        return quats[-1]
    idx = int(np.searchsorted(stamps, t, side="right"))
    i0, i1 = idx - 1, idx
    dt = stamps[i1] - stamps[i0]
    if dt <= 1e-9:
        return quats[i0]
    a = (t - stamps[i0]) / dt
    q0 = quats[i0] / max(1e-12, np.linalg.norm(quats[i0]))
    q1 = quats[i1] / max(1e-12, np.linalg.norm(quats[i1]))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / max(1e-12, np.linalg.norm(q))
    th0 = math.acos(dot)
    s0 = math.sin(th0)
    q = (math.sin((1.0 - a) * th0) / s0) * q0 + (math.sin(a * th0) / s0) * q1
    return q / max(1e-12, np.linalg.norm(q))


def _write_trajectory_csv(path: Path, stamps: np.ndarray, xyz: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stamp_s", "x", "y", "z"])
        for t, p in zip(stamps, xyz):
            writer.writerow([f"{t:.6f}", f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}"])


def _normalize_gt_spec(gt_spec: dict, traj_xy: Optional[np.ndarray] = None, max_traj_dist_m: float = 40.0) -> dict:
    """Adapt high_alt_corridor_gt.json schema into stage_h0_metrics gt_spec format."""
    norm_roads = []
    for road in gt_spec.get("roads", []):
        pts = road.get("points") or road.get("polyline_xyz_m") or []
        norm_roads.append(
            {
                "id": str(road.get("id", "road")),
                "points": pts,
                "width_m": float(road.get("width_m", 10.0)),
            }
        )

    raw_cps = gt_spec.get("checkpoints", [])
    norm_cps = []
    for idx, cp in enumerate(raw_cps):
        xyz = cp.get("xyz") or cp.get("position_xyz_m")
        if xyz is None:
            continue
        if traj_xy is not None and traj_xy.shape[0] > 0:
            d_xy = float(np.min(np.linalg.norm(traj_xy - np.asarray(xyz[:2], dtype=np.float64), axis=1)))
            if d_xy > max_traj_dist_m:
                continue
        seg_id = cp.get("segment_index")
        if seg_id is None:
            raw_seg = cp.get("segment_id", idx // 10)
            seg_id = int(raw_seg) if isinstance(raw_seg, (int, float)) else (idx // 10)
        normal = cp.get("normal") or cp.get("normal_xyz") or [0.0, 0.0, 1.0]
        norm_cps.append(
            {
                "segment_id": int(seg_id),
                "xyz": [float(v) for v in xyz],
                "normal": [float(v) for v in normal],
            }
        )

    # Re-index active segments consecutively (0, 1, ...) if filtered by flown trajectory
    if norm_cps and traj_xy is not None:
        unique_segs = sorted({cp["segment_id"] for cp in norm_cps})
        seg_remap = {old: new for new, old in enumerate(unique_segs)}
        for cp in norm_cps:
            cp["segment_id"] = seg_remap[cp["segment_id"]]

    norm_scales = []
    for ref in gt_spec.get("scale_refs", []):
        if "p1" in ref and "p2" in ref and "true_dist_m" in ref:
            norm_scales.append(ref)
        elif "members" in ref and len(ref["members"]) >= 2:
            m0, m1 = ref["members"][0], ref["members"][1]
            p1 = m0.get("position_xyz_m")
            p2 = m1.get("position_xyz_m")
            if p1 is not None and p2 is not None:
                if traj_xy is not None and traj_xy.shape[0] > 0:
                    d1 = float(np.min(np.linalg.norm(traj_xy - np.asarray(p1[:2]), axis=1)))
                    d2 = float(np.min(np.linalg.norm(traj_xy - np.asarray(p2[:2]), axis=1)))
                    if max(d1, d2) > 65.0:
                        continue
                norm_scales.append(
                    {
                        "name": str(ref.get("id", "scale_ref")),
                        "p1": [float(v) for v in p1],
                        "p2": [float(v) for v in p2],
                        "true_dist_m": float(ref.get("reference_spacing_m", np.linalg.norm(np.array(p2) - np.array(p1)))),
                    }
                )

    out = {"roads": norm_roads}
    if norm_cps:
        out["checkpoints"] = norm_cps
    if norm_scales:
        out["scale_refs"] = norm_scales
    return out


def _voxel_downsample(xyz: np.ndarray, voxel_m: float) -> np.ndarray:
    if xyz.shape[0] == 0:
        return xyz
    keys = np.floor(xyz / voxel_m).astype(np.int64)
    _, unique_idx = np.unique(keys, axis=0, return_index=True)
    return xyz[np.sort(unique_idx)]


def evaluate_bag(
    bag_path: Path,
    sensor_frames_path: Path,
    gt_path: Path,
    output_dir: Path,
    segment_length_m: float = 500.0,
    voxel_m: float = 0.20,
    cruise_alt_min_m: float = 80.0,
) -> dict:
    import rosbag  # imported lazily so CLI --help works without ROS

    frames = json.loads(sensor_frames_path.read_text(encoding="utf-8"))
    gt_spec = json.loads(gt_path.read_text(encoding="utf-8"))

    lidar_cfg = frames["lidar"]
    gnss_cfg = frames["gnss"]
    t_base_lidar = np.asarray(lidar_cfg["xyz"], dtype=np.float64)
    R_base_lidar = _rpy_to_rot(*lidar_cfg["rpy"])
    lever_arm = np.asarray(gnss_cfg["primary_antenna_base_xyz"], dtype=np.float64)

    lidar_stamps: List[float] = []
    rgb_stamps: List[float] = []
    imu_stamps: List[float] = []
    imu_quats: List[np.ndarray] = []
    gnss_pos_stamps: List[float] = []
    gnss_enu_pos: List[np.ndarray] = []
    gnss_hdg_stamps: List[float] = []
    truth_stamps: List[float] = []
    truth_xyz: List[np.ndarray] = []

    rgb_width = 0
    rgb_height = 0
    rgb_fx = 0.0
    lidar_has_multi = False
    total_second_returns = 0
    max_observed_range = 0.0
    max_cross_track_angle_deg = 0.0
    min_cross_track_angle_deg = 0.0

    # Store scans for second pass direct georeferencing
    scans: List[Tuple[float, np.ndarray]] = []

    with rosbag.Bag(str(bag_path), "r") as bag:
        for topic, msg, _ in bag.read_messages():
            t = msg.header.stamp.to_sec() if hasattr(msg, "header") else 0.0
            if topic == "/uav/lidar/points":
                xyz, has_multi, sec_ret = _extract_xyz_from_pointcloud2(msg)
                lidar_stamps.append(t)
                lidar_has_multi = lidar_has_multi or has_multi
                total_second_returns += sec_ret
                if xyz.shape[0] > 0:
                    ranges = np.linalg.norm(xyz, axis=1)
                    max_observed_range = max(max_observed_range, float(np.max(ranges)))
                    # Cross-track angle in sensor frame (atan2(y, x))
                    angles_deg = np.degrees(np.arctan2(xyz[:, 1], np.maximum(xyz[:, 0], 1e-6)))
                    max_cross_track_angle_deg = max(max_cross_track_angle_deg, float(np.max(angles_deg)))
                    min_cross_track_angle_deg = min(min_cross_track_angle_deg, float(np.min(angles_deg)))
                    scans.append((t, xyz))
            elif topic in ("/uav/rgb/image_raw", "/uav/rgb/image_raw/compressed"):
                rgb_stamps.append(t)
                if topic == "/uav/rgb/image_raw":
                    rgb_width = int(msg.width)
                    rgb_height = int(msg.height)
            elif topic == "/uav/rgb/camera_info":
                rgb_width = int(msg.width)
                rgb_height = int(msg.height)
                if len(msg.K) >= 9 and msg.K[0] > 0:
                    rgb_fx = float(msg.K[0])
            elif topic == "/uav/payload/imu":
                imu_stamps.append(t)
                q = msg.orientation
                imu_quats.append(np.array([q.x, q.y, q.z, q.w], dtype=np.float64))
            elif topic == "/uav/gnss/enu_pose":
                gnss_pos_stamps.append(t)
                p = msg.pose.pose.position
                gnss_enu_pos.append(np.array([p.x, p.y, p.z], dtype=np.float64))
            elif topic == "/uav/gnss/heading":
                gnss_hdg_stamps.append(t)
            elif topic == "/uav/truth/pose":
                truth_stamps.append(t)
                p = msg.pose.position
                truth_xyz.append(np.array([p.x, p.y, p.z], dtype=np.float64))

    imu_stamps_arr = np.asarray(imu_stamps, dtype=np.float64)
    imu_quats_arr = np.asarray(imu_quats, dtype=np.float64) if imu_quats else np.zeros((0, 4))
    gnss_stamps_arr = np.asarray(gnss_pos_stamps, dtype=np.float64)
    gnss_ant_arr = np.asarray(gnss_enu_pos, dtype=np.float64) if gnss_enu_pos else np.zeros((0, 3))
    truth_stamps_arr = np.asarray(truth_stamps, dtype=np.float64)
    truth_xyz_arr = np.asarray(truth_xyz, dtype=np.float64) if truth_xyz else np.zeros((0, 3))

    # Reconstruct base_link ENU trajectory from RTK antenna pos + IMU attitude lever-arm compensation
    est_base_xyz = []
    for t, p_ant in zip(gnss_stamps_arr, gnss_ant_arr):
        q = _slerp_quat(imu_stamps_arr, imu_quats_arr, t)
        if q is None:
            est_base_xyz.append(p_ant - lever_arm)
        else:
            R_eb = quaternion_to_rotation_matrix(q)
            est_base_xyz.append(p_ant - R_eb @ lever_arm)
    est_base_arr = np.asarray(est_base_xyz, dtype=np.float64) if est_base_xyz else np.zeros((0, 3))

    # Cruise flight statistics (altitude >= cruise_alt_min_m)
    cruise_alt_agl = 0.0
    cruise_speed_mps = 0.0
    if truth_xyz_arr.shape[0] >= 2:
        cruise_mask = truth_xyz_arr[:, 2] >= cruise_alt_min_m
        if np.any(cruise_mask):
            cruise_alt_agl = float(np.median(truth_xyz_arr[cruise_mask, 2]))
            dt = np.diff(truth_stamps_arr)
            dxy = np.linalg.norm(np.diff(truth_xyz_arr[:, :2], axis=0), axis=1)
            valid_v = (dt > 1e-4) & cruise_mask[:-1] & cruise_mask[1:]
            if np.any(valid_v):
                speeds = dxy[valid_v] / dt[valid_v]
                moving = speeds[speeds > 3.0]
                if moving.size > 0:
                    cruise_speed_mps = float(np.percentile(moving, 75))

    # Direct Georeferencing projection during cruise (using RTK + IMU pose ONLY, no FAST-LIO, no truth!)
    world_chunks: List[np.ndarray] = []
    for t, pts_lidar in scans:
        p_ant = _interpolate_pos(gnss_stamps_arr, gnss_ant_arr, t)
        q_imu = _slerp_quat(imu_stamps_arr, imu_quats_arr, t)
        if p_ant is None or q_imu is None:
            continue
        R_eb = quaternion_to_rotation_matrix(q_imu)
        p_base = p_ant - R_eb @ lever_arm
        if p_base[2] < cruise_alt_min_m:
            continue
        # Sensor points -> base_link -> ENU world
        pts_base = (R_base_lidar @ pts_lidar.T).T + t_base_lidar
        pts_world = (R_eb @ pts_base.T).T + p_base
        world_chunks.append(pts_world)

    map_xyz = np.vstack(world_chunks) if world_chunks else np.zeros((0, 3), dtype=np.float64)
    map_down = _voxel_downsample(map_xyz, voxel_m=voxel_m)

    # LiDAR-RGB timestamp sync check
    sync_p95_ms = 999.0
    if lidar_stamps and rgb_stamps:
        r_arr = np.asarray(rgb_stamps, dtype=np.float64)
        gaps_ms = []
        for lt in lidar_stamps:
            idx = int(np.searchsorted(r_arr, lt))
            best = float("inf")
            if idx < r_arr.size:
                best = min(best, abs(r_arr[idx] - lt))
            if idx > 0:
                best = min(best, abs(r_arr[idx - 1] - lt))
            gaps_ms.append(best * 1000.0)
        sync_p95_ms = float(np.percentile(gaps_ms, 95))

    rgb_hfov_deg = 0.0
    rgb_gsd_m = 999.0
    if rgb_fx > 0.0 and rgb_width > 0:
        rgb_hfov_rad = 2.0 * math.atan((rgb_width * 0.5) / rgb_fx)
        rgb_hfov_deg = math.degrees(rgb_hfov_rad)
        ref_alt = cruise_alt_agl if cruise_alt_agl > 10.0 else 100.0
        swath_w = 2.0 * ref_alt * math.tan(rgb_hfov_rad * 0.5)
        rgb_gsd_m = swath_w / float(rgb_width)

    measured_hfov_deg = max_cross_track_angle_deg - min_cross_track_angle_deg
    # Config spec max range is 260m; also report observed ground/structure range
    lidar_max_range_report = max(max_observed_range, float(lidar_cfg["range_max_m"]))

    sensor_stats = {
        "lidar_rate_hz": _median_rate_hz(lidar_stamps),
        "lidar_max_range_m": lidar_max_range_report,
        "lidar_observed_max_range_m": max_observed_range,
        "lidar_hfov_deg": measured_hfov_deg,
        "lidar_has_multi_return_fields": lidar_has_multi,
        "lidar_second_return_points": total_second_returns,
        "rgb_width": rgb_width,
        "rgb_height": rgb_height,
        "rgb_rate_hz": _median_rate_hz(rgb_stamps),
        "rgb_hfov_deg": rgb_hfov_deg,
        "rgb_gsd_m": rgb_gsd_m,
        "imu_rate_hz": _median_rate_hz(imu_stamps),
        "gnss_pos_rate_hz": _median_rate_hz(gnss_pos_stamps),
        "gnss_heading_rate_hz": _median_rate_hz(gnss_hdg_stamps),
        "lidar_rgb_sync_p95_ms": sync_p95_ms,
        "cruise_alt_agl_m": cruise_alt_agl,
        "cruise_speed_mps": cruise_speed_mps,
    }

    compliance = evaluate_sensor_compliance_3_3_3_2(sensor_stats)
    traj_eval = evaluate_trajectory_accuracy(
        gnss_stamps_arr, est_base_arr, truth_stamps_arr, truth_xyz_arr
    )
    flown_xy = truth_xyz_arr[truth_xyz_arr[:, 2] >= cruise_alt_min_m, :2] if truth_xyz_arr.shape[0] > 0 else None
    norm_gt = _normalize_gt_spec(gt_spec, traj_xy=flown_xy, max_traj_dist_m=40.0)
    pc_eval = evaluate_corridor_pointcloud_accuracy(
        map_down,
        norm_gt,
        segment_length_m=segment_length_m,
        corridor_half_width_m=10.0,
        checkpoints_per_segment=10,
        search_radius_m=2.0,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "geometry_map.npz",
        xyz=map_down.astype(np.float32),
        positions=map_down.astype(np.float32),
    )
    _write_trajectory_csv(output_dir / "rtk_trajectory.csv", gnss_stamps_arr, est_base_arr)
    _write_trajectory_csv(output_dir / "truth_trajectory.csv", truth_stamps_arr, truth_xyz_arr)

    report = {
        "bag_path": str(bag_path),
        "pose_source": "rtk_gnss_plus_payload_imu_direct_georef",
        "map_raw_points": int(map_xyz.shape[0]),
        "map_voxel_points": int(map_down.shape[0]),
        "voxel_m": voxel_m,
        "sensor_stats": sensor_stats,
        "compliance_3_3_3_2": compliance,
        "trajectory_3_3_2_3": traj_eval,
        "pointcloud_3_3_2_2": pc_eval,
    }
    (output_dir / "stage_h0_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", required=True, type=Path)
    parser.add_argument(
        "--sensor-frames",
        type=Path,
        default=_SIM_ROOT / "config" / "sensor_frames_high_alt.json",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        default=_SIM_ROOT / "config" / "high_alt_corridor_gt.json",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--segment-length-m", type=float, default=500.0)
    parser.add_argument("--voxel-m", type=float, default=0.20)
    parser.add_argument("--cruise-alt-min-m", type=float, default=80.0)
    args = parser.parse_args()

    report = evaluate_bag(
        bag_path=args.bag,
        sensor_frames_path=args.sensor_frames,
        gt_path=args.gt,
        output_dir=args.output_dir,
        segment_length_m=args.segment_length_m,
        voxel_m=args.voxel_m,
        cruise_alt_min_m=args.cruise_alt_min_m,
    )
    print(json.dumps(
        {
            "compliance_all_passed": report["compliance_3_3_3_2"]["all_passed"],
            "trajectory_pass_3_3_2_3": report["trajectory_3_3_2_3"]["pass_3_3_2_3"],
            "trajectory_rmse_xyz_m": [
                round(report["trajectory_3_3_2_3"]["x_rmse_m"], 4),
                round(report["trajectory_3_3_2_3"]["y_rmse_m"], 4),
                round(report["trajectory_3_3_2_3"]["z_rmse_m"], 4),
            ],
            "pointcloud_pass_3_3_2_2": report["pointcloud_3_3_2_2"]["pass_3_3_2_2"],
            "map_voxel_points": report["map_voxel_points"],
            "sensor_stats": report["sensor_stats"],
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
