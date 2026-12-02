#!/usr/bin/env python3
"""Unit tests for Callis v2.0 Stage H1 callis_aerial_georef (Schemes A, B, C)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PKG_ROOT / "src"))

from callis_aerial_georef.georef_utils import (  # noqa: E402
    GRAVITY_ENU,
    GeorefConfig,
    GnssMeasurement,
    ImuMeasurement,
    exp_so3,
    log_so3,
    project_scan_to_world,
    quat_to_rot,
    rot_to_quat,
    rpy_to_rot,
    yaw_from_rot,
)
from callis_aerial_georef.scheme_a_eskf import SchemeAEskfEstimator  # noqa: E402
from callis_aerial_georef.scheme_b_pos_refinement import SchemeBPosRefinementEstimator  # noqa: E402
from callis_aerial_georef.scheme_c_factor_graph import SchemeCFactorGraphEstimator  # noqa: E402


def _simulate_cruise_trajectory(duration_s: float = 12.0, imu_hz: float = 200.0, gnss_hz: float = 10.0):
    """Generate a synthetic 105 m AGL, 12 m/s curved cruise trajectory with exact IMU + GNSS."""
    dt = 1.0 / imu_hz
    n_steps = int(duration_s * imu_hz)
    gnss_stride = max(1, int(round(imu_hz / gnss_hz)))
    cfg = GeorefConfig()
    rng = np.random.default_rng(12345)

    imu_list = []
    gnss_list = []
    truth_list = []

    for k in range(n_steps + 1):
        t = k * dt
        # Smooth forward flight with gentle sinusoidal yaw & altitude undulation
        x = 12.0 * t
        y = 15.0 * math.sin(0.15 * t)
        z = 105.0 + 1.5 * math.sin(0.2 * t)
        vx = 12.0
        vy = 15.0 * 0.15 * math.cos(0.15 * t)
        vz = 1.5 * 0.2 * math.cos(0.2 * t)
        ax = 0.0
        ay = -15.0 * (0.15 ** 2) * math.sin(0.15 * t)
        az = -1.5 * (0.2 ** 2) * math.sin(0.2 * t)

        roll = 0.03 * math.sin(0.3 * t)
        pitch = -0.02 + 0.02 * math.cos(0.25 * t)
        yaw = math.atan2(vy, vx)
        R = rpy_to_rot(roll, pitch, yaw)

        # Finite-difference body angular rate
        if k > 0:
            R_prev = truth_list[-1][3]
            w_body = log_so3(R_prev.T @ R) / dt
        else:
            w_body = np.zeros(3, dtype=np.float64)

        a_enu = np.array([ax, ay, az], dtype=np.float64)
        f_body = R.T @ (a_enu - GRAVITY_ENU)

        # Add surveying-grade IMU noise
        w_meas = w_body + np.array([0.001, -0.001, 0.0008]) + rng.normal(0.0, 0.0015, 3)
        a_meas = f_body + np.array([0.02, -0.015, 0.02]) + rng.normal(0.0, 0.02, 3)
        q_meas = rot_to_quat(R @ exp_so3(rng.normal(0.0, math.radians(0.05), 3)))

        imu_list.append(ImuMeasurement(stamp_s=t, ang_vel=w_meas, lin_acc=a_meas, quat_xyzw=q_meas))
        truth_list.append((t, np.array([x, y, z]), np.array([vx, vy, vz]), R))

        if k % gnss_stride == 0:
            p_ant = np.array([x, y, z]) + R @ cfg.lever_arm_gnss + rng.normal(0.0, [0.02, 0.02, 0.03])
            v_ant = np.array([vx, vy, vz]) + R @ np.cross(w_body, cfg.lever_arm_gnss) + rng.normal(0.0, 0.04, 3)
            hdg = yaw + float(rng.normal(0.0, math.radians(0.12)))
            gnss_list.append(
                GnssMeasurement(
                    stamp_s=t,
                    pos_enu=p_ant,
                    pos_std=np.array([0.02, 0.02, 0.03]),
                    vel_enu=v_ant,
                    vel_std=np.array([0.04, 0.04, 0.06]),
                    heading_rad=hdg,
                    heading_std_rad=math.radians(0.15),
                    fix_status=2,
                )
            )
    return cfg, imu_list, gnss_list, truth_list


class TestAerialGeoref(unittest.TestCase):
    def test_so3_roundtrip(self) -> None:
        for vec in ([0.0, 0.0, 0.0], [0.1, -0.2, 0.3], [1.2, -0.7, 0.5], [0.0, 0.0, 3.1]):
            v = np.array(vec, dtype=np.float64)
            R = exp_so3(v)
            self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-10))
            v_back = log_so3(R)
            self.assertTrue(np.allclose(v, v_back, atol=1e-7))
            q = rot_to_quat(R)
            R_q = quat_to_rot(q)
            self.assertTrue(np.allclose(R, R_q, atol=1e-10))

    def test_scheme_a_eskf_nominal_and_spike_rejection(self) -> None:
        cfg, imu_list, gnss_list, truth_list = _simulate_cruise_trajectory(duration_s=10.0)
        est = SchemeAEskfEstimator(cfg)
        gnss_by_t = {round(g.stamp_s, 4): g for g in gnss_list}

        # Inject a 5 m GNSS multipath spike at t = 5.0 s
        spike_key = round(5.0, 4)
        gnss_by_t[spike_key].pos_enu = gnss_by_t[spike_key].pos_enu + np.array([5.0, -4.0, 3.0])

        errs = []
        for imu, (t, p_true, _, _) in zip(imu_list, truth_list):
            pose = est.predict_imu(imu)
            g = gnss_by_t.get(round(t, 4))
            if g is not None:
                pose = est.update_gnss(g)
            if pose is not None and t >= 1.0:
                errs.append(pose.pos_enu - p_true)

        errs_arr = np.asarray(errs)
        xy_rmse = float(np.sqrt(np.mean(errs_arr[:, 0] ** 2 + errs_arr[:, 1] ** 2)))
        z_rmse = float(np.sqrt(np.mean(errs_arr[:, 2] ** 2)))
        self.assertGreaterEqual(est.gnss_rejected_updates, 1)
        self.assertLess(xy_rmse, 0.08)
        self.assertLess(z_rmse, 0.08)

    def test_scheme_c_factor_graph_huber_resilience(self) -> None:
        cfg, imu_list, gnss_list, truth_list = _simulate_cruise_trajectory(duration_s=8.0)
        est = SchemeCFactorGraphEstimator(cfg)
        gnss_by_t = {round(g.stamp_s, 4): g for g in gnss_list}

        # Inject two 4 m multipath spikes
        for t_sp in (3.0, 6.0):
            key = round(t_sp, 4)
            gnss_by_t[key].pos_enu = gnss_by_t[key].pos_enu + np.array([4.0, 3.0, -2.5])

        errs = []
        for imu, (t, p_true, _, _) in zip(imu_list, truth_list):
            est.predict_imu(imu)
            g = gnss_by_t.get(round(t, 4))
            if g is not None:
                pose = est.update_gnss(g)
                if pose is not None and t >= 1.0:
                    errs.append(pose.pos_enu - p_true)

        errs_arr = np.asarray(errs)
        xy_rmse = float(np.sqrt(np.mean(errs_arr[:, 0] ** 2 + errs_arr[:, 1] ** 2)))
        z_rmse = float(np.sqrt(np.mean(errs_arr[:, 2] ** 2)))
        self.assertGreaterEqual(est.huber_downweighted_count, 2)
        self.assertLess(xy_rmse, 0.15)
        self.assertLess(z_rmse, 0.15)

    def test_scheme_b_refinement_reduces_z_and_roll_error(self) -> None:
        cfg = GeorefConfig()
        est = SchemeBPosRefinementEstimator(cfg)
        # Initialize at (0, 0, 105)
        est.update_gnss(
            GnssMeasurement(
                stamp_s=0.0,
                pos_enu=np.array([0.0, 0.0, 105.0]) + cfg.lever_arm_gnss,
                heading_rad=0.0,
                fix_status=2,
            )
        )
        # Generate a flat ground plane at z = 0 in LiDAR frame (x_lidar = 105 m down)
        xs_world = np.linspace(-30.0, 30.0, 45)
        ys_world = np.linspace(-50.0, 50.0, 65)
        gx, gy = np.meshgrid(xs_world, ys_world)
        world_ground = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(gx.size)))
        pose0 = est.current_pose()
        # Convert ground points to LiDAR frame for pose0
        pts_base = (world_ground - pose0.pos_enu) @ pose0.rot_eb
        pts_lidar = (pts_base - cfg.t_base_lidar) @ cfg.R_base_lidar

        # Seed submap with 3 clean scans
        for _ in range(3):
            est.refine_and_project_scan(pts_lidar, prior_pose=pose0)

        # Now feed a scan with a +0.18 m Z bias and +0.20 deg roll perturbation in prior pose
        perturbed = est.current_pose()
        perturbed.pos_enu[2] += 0.18
        perturbed.rot_eb = exp_so3(np.array([math.radians(0.20), 0.0, 0.0])) @ perturbed.rot_eb

        refined_pose, refined_cloud = est.refine_and_project_scan(pts_lidar, prior_pose=perturbed)
        self.assertTrue(refined_pose.refinement_applied)
        # Refined cloud z RMSE should be dramatically smaller than perturbed z error
        prior_cloud = project_scan_to_world(pts_lidar, perturbed, cfg)
        prior_z_rmse = float(np.sqrt(np.mean(prior_cloud[:, 2] ** 2)))
        refined_z_rmse = float(np.sqrt(np.mean(refined_cloud[:, 2] ** 2)))
        self.assertLess(refined_z_rmse, prior_z_rmse * 0.5)


if __name__ == "__main__":
    unittest.main()
