#!/usr/bin/env python3
"""Callis v2.0 Stage H1 Multi-Scheme & Multi-Scenario Rosbag Benchmark.

Compares Scheme A (ESKF), Scheme B (POS + Gated Local Point-to-Plane Refinement),
and Scheme C (6-DoF Fixed-Lag Factor Graph with Huber Kernels) — plus the Stage H0
raw RTK+IMU interpolation baseline — on a real recorded Stage H0 SITL rosbag across
4 scenarios:
  1. nominal_rtk_fix       (raw recorded sensors)
  2. rtk_float_window      (15 s RTK-Float degradation during cruise)
  3. gnss_multipath_spikes (unflagged 3.5-5.5 m GNSS multipath outliers on 4% epochs)
  4. gnss_outage_5s        (5 s complete GNSS blackout during 12 m/s cruise)

Evaluates every run against independent Gazebo ground truth (/uav/truth/pose and
high_alt_corridor_gt.json) using callis_sim.stage_h0_metrics (Sections 3.3.2.2,
3.3.2.3, and 4.2). ZERO ground truth is used by any estimator.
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

_PKG_ROOT = Path(__file__).resolve().parents[1]
_SIM_ROOT = _PKG_ROOT.parent / "callis_sim"
for p in (str(_PKG_ROOT / "src"), str(_SIM_ROOT / "src"), str(_SIM_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from callis_aerial_georef.georef_utils import (  # noqa: E402
    GeorefConfig,
    GnssMeasurement,
    ImuMeasurement,
    PoseEstimate,
    project_scan_to_world,
    quat_to_rot,
    voxel_downsample,
    yaw_from_rot,
)
from callis_aerial_georef.scheme_a_eskf import SchemeAEskfEstimator  # noqa: E402
from callis_aerial_georef.scheme_b_pos_refinement import SchemeBPosRefinementEstimator  # noqa: E402
from callis_aerial_georef.scheme_c_factor_graph import SchemeCFactorGraphEstimator  # noqa: E402
from callis_sim.stage_h0_metrics import (  # noqa: E402
    evaluate_corridor_pointcloud_accuracy,
    evaluate_trajectory_accuracy,
)
from stage_h0_eval import _extract_xyz_from_pointcloud2, _normalize_gt_spec  # noqa: E402


def _load_bag_streams(bag_path: Path) -> dict:
    import rosbag

    imu_msgs: List[ImuMeasurement] = []
    gnss_pos: List[Tuple[float, np.ndarray, np.ndarray]] = []
    gnss_vel: List[Tuple[float, np.ndarray, np.ndarray]] = []
    gnss_hdg: List[Tuple[float, float]] = []
    gnss_fix: List[Tuple[float, int]] = []
    scans: List[Tuple[float, np.ndarray]] = []
    truth_stamps: List[float] = []
    truth_xyz: List[np.ndarray] = []

    with rosbag.Bag(str(bag_path), "r") as bag:
        for topic, msg, _ in bag.read_messages(
            topics=[
                "/uav/payload/imu",
                "/uav/gnss/enu_pose",
                "/uav/gnss/velocity",
                "/uav/gnss/heading",
                "/uav/gnss/rtk_fix",
                "/uav/lidar/points",
                "/uav/truth/pose",
            ]
        ):
            t = msg.header.stamp.to_sec()
            if topic == "/uav/payload/imu":
                q = np.array(
                    [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w],
                    dtype=np.float64,
                )
                imu_msgs.append(
                    ImuMeasurement(
                        stamp_s=t,
                        ang_vel=np.array(
                            [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z],
                            dtype=np.float64,
                        ),
                        lin_acc=np.array(
                            [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z],
                            dtype=np.float64,
                        ),
                        quat_xyzw=q if np.linalg.norm(q) > 0.5 else None,
                    )
                )
            elif topic == "/uav/gnss/enu_pose":
                p = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z], dtype=np.float64)
                cov = np.asarray(msg.pose.covariance, dtype=np.float64).reshape(6, 6)
                std = np.sqrt(np.maximum(np.diag(cov)[0:3], 1e-4))
                gnss_pos.append((t, p, std))
            elif topic == "/uav/gnss/velocity":
                v = np.array([msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z], dtype=np.float64)
                cov = np.asarray(msg.twist.covariance, dtype=np.float64).reshape(6, 6)
                std = np.sqrt(np.maximum(np.diag(cov)[0:3], 1e-4))
                gnss_vel.append((t, v, std))
            elif topic == "/uav/gnss/heading":
                q = np.array([msg.quaternion.x, msg.quaternion.y, msg.quaternion.z, msg.quaternion.w], dtype=np.float64)
                gnss_hdg.append((t, yaw_from_rot(quat_to_rot(q))))
            elif topic == "/uav/gnss/rtk_fix":
                gnss_fix.append((t, int(msg.status.status)))
            elif topic == "/uav/lidar/points":
                xyz, _, _ = _extract_xyz_from_pointcloud2(msg)
                scans.append((t, xyz))
            elif topic == "/uav/truth/pose":
                truth_stamps.append(t)
                truth_xyz.append(np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=np.float64))

    # Merge GNSS sub-topics into aligned 10 Hz GnssMeasurement epochs
    vel_idx = 0
    hdg_idx = 0
    fix_idx = 0
    gnss_msgs: List[GnssMeasurement] = []
    for t, p, p_std in gnss_pos:
        while vel_idx + 1 < len(gnss_vel) and abs(gnss_vel[vel_idx + 1][0] - t) <= abs(gnss_vel[vel_idx][0] - t):
            vel_idx += 1
        while hdg_idx + 1 < len(gnss_hdg) and abs(gnss_hdg[hdg_idx + 1][0] - t) <= abs(gnss_hdg[hdg_idx][0] - t):
            hdg_idx += 1
        while fix_idx + 1 < len(gnss_fix) and abs(gnss_fix[fix_idx + 1][0] - t) <= abs(gnss_fix[fix_idx][0] - t):
            fix_idx += 1

        v = gnss_vel[vel_idx][1] if gnss_vel and abs(gnss_vel[vel_idx][0] - t) < 0.1 else None
        v_std = gnss_vel[vel_idx][2] if v is not None else None
        hdg = gnss_hdg[hdg_idx][1] if gnss_hdg and abs(gnss_hdg[hdg_idx][0] - t) < 0.1 else None
        fix = gnss_fix[fix_idx][1] if gnss_fix and abs(gnss_fix[fix_idx][0] - t) < 0.1 else 2

        gnss_msgs.append(
            GnssMeasurement(
                stamp_s=t,
                pos_enu=p,
                pos_std=p_std,
                vel_enu=v,
                vel_std=v_std,
                heading_rad=hdg,
                heading_std_rad=math.radians(0.15),
                fix_status=fix,
            )
        )

    return {
        "imu": imu_msgs,
        "gnss": gnss_msgs,
        "scans": scans,
        "truth_stamps": np.asarray(truth_stamps, dtype=np.float64),
        "truth_xyz": np.asarray(truth_xyz, dtype=np.float64),
    }


def _apply_scenario_perturbation(gnss_raw: List[GnssMeasurement], scenario: str, seed: int = 2026) -> List[GnssMeasurement]:
    """Create a deterministic copy of GNSS stream with controlled stress-test perturbations."""
    rng = np.random.default_rng(seed)
    out: List[GnssMeasurement] = []
    if not gnss_raw:
        return out
    t0 = gnss_raw[0].stamp_s
    float_drift = np.zeros(3, dtype=np.float64)

    for g in gnss_raw:
        t_rel = g.stamp_s - t0
        p = g.pos_enu.copy() if g.pos_enu is not None else None
        p_std = g.pos_std.copy() if g.pos_std is not None else np.array([0.02, 0.02, 0.03])
        v = g.vel_enu.copy() if g.vel_enu is not None else None
        v_std = g.vel_std.copy() if g.vel_std is not None else np.array([0.04, 0.04, 0.06])
        hdg = g.heading_rad
        fix = g.fix_status

        if scenario == "rtk_float_window" and 55.0 <= t_rel <= 70.0 and p is not None:
            # First-order Gauss-Markov float drift (tau = 8 s) + white noise
            alpha = math.exp(-0.1 / 8.0)
            float_drift = alpha * float_drift + math.sqrt(1.0 - alpha * alpha) * rng.normal(0.0, [0.30, 0.30, 0.45])
            p = p + float_drift + rng.normal(0.0, [0.10, 0.10, 0.15])
            p_std = np.array([0.35, 0.35, 0.50], dtype=np.float64)
            fix = 1
        elif scenario == "gnss_multipath_spikes" and 25.0 <= t_rel <= 120.0 and p is not None:
            # 4% unflagged multipath jumps (3.5-5.5 m) with unchanged reported covariance!
            if rng.random() < 0.04:
                direction = rng.normal(0.0, 1.0, 3)
                direction /= max(1e-9, float(np.linalg.norm(direction)))
                mag = float(rng.uniform(3.5, 5.5))
                p = p + direction * mag
        elif scenario == "gnss_outage_5s" and 60.0 <= t_rel <= 65.0:
            p = None
            v = None
            hdg = None
            fix = -1

        out.append(
            GnssMeasurement(
                stamp_s=g.stamp_s,
                pos_enu=p,
                pos_std=p_std,
                vel_enu=v,
                vel_std=v_std,
                heading_rad=hdg,
                heading_std_rad=g.heading_std_rad,
                fix_status=fix,
            )
        )
    return out


def _run_scheme(
    scheme_name: str,
    cfg: GeorefConfig,
    imu_msgs: List[ImuMeasurement],
    gnss_msgs: List[GnssMeasurement],
    scans: List[Tuple[float, np.ndarray]],
    voxel_m: float = 0.20,
    cruise_alt_min_m: float = 80.0,
) -> dict:
    """Run a single scheme chronologically over IMU, GNSS, and LiDAR events."""
    if scheme_name == "scheme_a":
        est = SchemeAEskfEstimator(cfg)
    elif scheme_name == "scheme_b":
        est = SchemeBPosRefinementEstimator(cfg)
    elif scheme_name == "scheme_c":
        est = SchemeCFactorGraphEstimator(cfg)
    else:
        raise ValueError(f"Unknown scheme: {scheme_name}")

    # Build time-sorted event list: (stamp, priority, kind, payload)
    # priority: 0=IMU, 1=GNSS, 2=LiDAR
    events = []
    for m in imu_msgs:
        events.append((m.stamp_s, 0, "imu", m))
    for g in gnss_msgs:
        events.append((g.stamp_s, 1, "gnss", g))
    for t, pts in scans:
        events.append((t, 2, "lidar", pts))
    events.sort(key=lambda e: (e[0], e[1]))

    est_stamps: List[float] = []
    est_xyz: List[np.ndarray] = []
    world_chunks: List[np.ndarray] = []
    epoch_times_ms: List[float] = []

    for stamp, _, kind, payload in events:
        if kind == "imu":
            est.predict_imu(payload)
        elif kind == "gnss":
            t0 = time.perf_counter()
            pose = est.update_gnss(payload)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if pose is not None and pose.stamp_s >= 0.0:
                est_stamps.append(stamp)
                est_xyz.append(pose.pos_enu.copy())
                if scheme_name in ("scheme_a", "scheme_c"):
                    epoch_times_ms.append(dt_ms)
        elif kind == "lidar":
            pose = est.current_pose()
            if pose.stamp_s < 0.0 or pose.pos_enu[2] < cruise_alt_min_m:
                continue
            t0 = time.perf_counter()
            if isinstance(est, SchemeBPosRefinementEstimator):
                pose, world_pts = est.refine_and_project_scan(payload, prior_pose=pose)
            else:
                world_pts = project_scan_to_world(payload, pose, cfg)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if scheme_name == "scheme_b":
                epoch_times_ms.append(dt_ms)
            if world_pts.shape[0] > 0:
                world_chunks.append(world_pts)

    if world_chunks:
        map_pts = voxel_downsample(np.vstack(world_chunks), voxel_m)
    else:
        map_pts = np.zeros((0, 3), dtype=np.float64)

    times_arr = np.asarray(epoch_times_ms, dtype=np.float64) if epoch_times_ms else np.array([0.0])
    mean_ms = float(np.mean(times_arr))
    p95_ms = float(np.percentile(times_arr, 95))
    return {
        "est_stamps": np.asarray(est_stamps, dtype=np.float64),
        "est_xyz": np.asarray(est_xyz, dtype=np.float64) if est_xyz else np.zeros((0, 3)),
        "map_pts": map_pts,
        "mean_epoch_ms": mean_ms,
        "p95_epoch_ms": p95_ms,
        "effective_hz": float(1000.0 / max(mean_ms, 1e-3)),
        "pass_10hz": bool(p95_ms < 100.0),
    }


def _write_csv(path: Path, stamps: np.ndarray, xyz: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stamp_s", "x", "y", "z"])
        for t, p in zip(stamps, xyz):
            w.writerow([f"{t:.6f}", f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}"])


def _format_markdown_report(summary: dict) -> str:
    lines = [
        "# Callis v2.0 Stage H1 多方案高空建图对比评测报告",
        "",
        f"- **数据来源**：`{summary['bag_path']}`（M400 105 m AGL / 12 m/s 实录 SITL 飞行，独立 Gazebo 真值仅用于 4.2 评测，算法端零真值、零 `FAST-LIO`）",
        "- **对比方案**：",
        "  - **Scheme A (`scheme_a`)**：GNSS/RTK + IMU 15 维紧耦合 ESKF（杆臂补偿 + 双天线航向 + 卡方粗差门控）",
        "  - **Scheme B (`scheme_b`)**：Scheme A POS 先验 + 严格门控局部滑窗点云精修（仅精修 `z/roll/pitch`，防平直路面拉偏 XY）",
        "  - **Scheme C (`scheme_c`)**：轻量级 6-DoF 固定滞后因子图平滑器（20 帧滑窗 LM 优化 + Huber 鲁棒核）",
        "",
        "## 1. 全工况量化对比表",
        "",
        "| 工况 | 方案 | 轨迹 XY RMSE (m) | 轨迹 Z RMSE (m) | 最大 XY 误差 (m) | 3.3.2.3 | 点云 RMSE (m) | 重影 P95 (m) | 3.3.2.2 | 耗时 P95 (ms) | ≥10 Hz |",
        "| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for sc_name, sc_data in summary["scenarios"].items():
        for sch in ("scheme_a", "scheme_b", "scheme_c"):
            r = sc_data[sch]
            tr = r["trajectory_3_3_2_3"]
            pc = r["pointcloud_3_3_2_2"]
            rt = r["runtime"]
            lines.append(
                f"| `{sc_name}` | `{sch}` | {tr['xy_rmse_m']:.4f} | {tr['z_rmse_m']:.4f} | "
                f"{tr['max_xy_err_m']:.3f} | {'PASS' if tr['pass_3_3_2_3'] else 'FAIL'} | "
                f"{pc['overall_rmse_m']:.4f} | {pc['ghosting_z_p95_m']:.4f} | "
                f"{'PASS' if pc['pass_3_3_2_2'] else 'FAIL'} | {rt['p95_epoch_ms']:.2f} | "
                f"{'PASS' if rt['pass_10hz'] else 'FAIL'} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Callis Stage H1 multi-scheme benchmark")
    parser.add_argument("--bag", required=True, help="Path to Stage H0 recorded flight.bag")
    parser.add_argument(
        "--sensor-frames",
        default=str(_SIM_ROOT / "config" / "sensor_frames_high_alt.json"),
    )
    parser.add_argument(
        "--gt",
        default=str(_SIM_ROOT / "config" / "high_alt_corridor_gt.json"),
    )
    parser.add_argument("--out", required=True, help="Output directory for Stage H1 benchmark artifacts")
    parser.add_argument("--voxel", type=float, default=0.20)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = GeorefConfig.from_sensor_frames(Path(args.sensor_frames))
    raw_gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))

    print(f"[Stage H1] Loading rosbag: {args.bag} ...", flush=True)
    streams = _load_bag_streams(Path(args.bag))
    print(
        f"[Stage H1] Loaded IMU={len(streams['imu'])}, GNSS={len(streams['gnss'])}, "
        f"LiDAR={len(streams['scans'])}, Truth={len(streams['truth_stamps'])}",
        flush=True,
    )

    gt_spec = _normalize_gt_spec(raw_gt, traj_xy=streams["truth_xyz"][:, :2])
    _write_csv(out_dir / "truth_trajectory.csv", streams["truth_stamps"], streams["truth_xyz"])

    scenarios = ["nominal_rtk_fix", "rtk_float_window", "gnss_multipath_spikes", "gnss_outage_5s"]
    schemes = ["scheme_a", "scheme_b", "scheme_c"]

    summary = {
        "bag_path": str(args.bag),
        "voxel_m": args.voxel,
        "scenarios": {},
    }

    for sc in scenarios:
        gnss_sc = _apply_scenario_perturbation(streams["gnss"], sc)
        summary["scenarios"][sc] = {}
        for sch in schemes:
            print(f"[Stage H1] Running scenario={sc} scheme={sch} ...", flush=True)
            res = _run_scheme(
                sch,
                cfg,
                streams["imu"],
                gnss_sc,
                streams["scans"],
                voxel_m=args.voxel,
            )
            traj_eval = evaluate_trajectory_accuracy(
                res["est_stamps"], res["est_xyz"], streams["truth_stamps"], streams["truth_xyz"]
            )
            pc_eval = evaluate_corridor_pointcloud_accuracy(
                res["map_pts"], gt_spec, segment_length_m=500.0
            )
            summary["scenarios"][sc][sch] = {
                "map_voxel_points": int(res["map_pts"].shape[0]),
                "trajectory_3_3_2_3": traj_eval,
                "pointcloud_3_3_2_2": {
                    "overall_rmse_m": pc_eval["overall_rmse_m"],
                    "max_segment_rmse_m": pc_eval["max_segment_rmse_m"],
                    "frac_lt_0p3m": pc_eval["frac_lt_0p3m"],
                    "frac_lt_0p5m": pc_eval["frac_lt_0p5m"],
                    "ghosting_z_p50_m": pc_eval["ghosting_z_p50_m"],
                    "ghosting_z_p95_m": pc_eval["ghosting_z_p95_m"],
                    "max_scale_rel_error": pc_eval["max_scale_rel_error"],
                    "pass_3_3_2_2": pc_eval["pass_3_3_2_2"],
                },
                "runtime": {
                    "mean_epoch_ms": res["mean_epoch_ms"],
                    "p95_epoch_ms": res["p95_epoch_ms"],
                    "effective_hz": res["effective_hz"],
                    "pass_10hz": res["pass_10hz"],
                },
            }
            print(
                f"  -> XY_RMSE={traj_eval['xy_rmse_m']:.4f}m Z_RMSE={traj_eval['z_rmse_m']:.4f}m "
                f"PC_RMSE={pc_eval['overall_rmse_m']:.4f}m GhostP95={pc_eval['ghosting_z_p95_m']:.4f}m "
                f"P95_ms={res['p95_epoch_ms']:.2f}ms",
                flush=True,
            )

            # Save maps & trajectories for nominal and multipath stress-test for 3D visualization
            if sc in ("nominal_rtk_fix", "gnss_multipath_spikes"):
                sub = out_dir / f"{sc}_{sch}"
                sub.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(sub / "geometry_map.npz", xyz=res["map_pts"].astype(np.float32))
                _write_csv(sub / "trajectory.csv", res["est_stamps"], res["est_xyz"])

    (out_dir / "stage_h1_comparison.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_md = _format_markdown_report(summary)
    (out_dir / "stage_h1_report.md").write_text(report_md, encoding="utf-8")
    print("\n" + report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
