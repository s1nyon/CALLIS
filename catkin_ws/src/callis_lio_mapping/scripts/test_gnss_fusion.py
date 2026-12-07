#!/usr/bin/env python3
"""Unit tests for callis_lio_mapping GNSS-LIO pose-graph fusion."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gnss_fusion_core as core  # noqa: E402


class TestGnssFusionCore(unittest.TestCase):
    def test_lla_to_enu_roundtrip_scales(self) -> None:
        lat0, lon0, alt0 = 47.3977419, 8.5456339, 535.32
        enu0 = core.lla_to_enu(lat0, lon0, alt0, lat0, lon0, alt0)
        np.testing.assert_allclose(enu0, [0.0, 0.0, 0.0], atol=1e-9)

        # ~111 m north (+0.001 deg lat)
        enu_n = core.lla_to_enu(lat0 + 0.001, lon0, alt0 + 10.0, lat0, lon0, alt0)
        self.assertAlmostEqual(enu_n[0], 0.0, places=3)
        self.assertTrue(110.0 < enu_n[1] < 112.0)
        self.assertAlmostEqual(enu_n[2], 10.0, places=1)

    def test_closed_loop_drift_elimination_with_tilted_lidar(self) -> None:
        # 20 deg nose-down MID-360 mounting
        t_base_lidar = core.make_se3(
            core.rpy_to_rot(0.0, math.radians(20.0), 0.0),
            [0.0002, -0.0017, 0.085],
        )
        graph = core.LioGnssPoseGraph(
            t_base_lidar=t_base_lidar,
            keyframe_dist_m=2.0,
            min_align_baseline_m=5.0,
            min_align_pairs=6,
        )

        # Simulate a 200 m square closed loop at 7 m AGL with heavy LIO drift (~5 m XY, ~4 m Z)
        n_steps = 200
        true_yaw_offset = math.radians(12.0)
        r_true = core.rot_z(true_yaw_offset)
        r_bl = t_base_lidar[:3, :3]
        t_bl_inv = core.invert_se3(t_base_lidar)

        def loop_pos(frac: float) -> np.ndarray:
            s = frac * 4.0
            if s < 1.0:
                return np.array([50.0 * s, 0.0, 7.0])
            if s < 2.0:
                return np.array([50.0, 50.0 * (s - 1.0), 7.0])
            if s < 3.0:
                return np.array([50.0 * (3.0 - s), 50.0, 7.0])
            return np.array([0.0, 50.0 * (4.0 - s), 7.0])

        rng = np.random.default_rng(7)
        last_p = None
        for i in range(n_steps + 1):
            frac = i / float(n_steps)
            stamp_ns = int((i + 1) * 500_000_000)
            p_true_map = loop_pos(frac)
            # Inject GNSS with realistic 0.15 m noise + two 18 m outliers
            gnss_obs = p_true_map + rng.normal(0.0, [0.15, 0.15, 0.20])
            if i in (60, 140):
                gnss_obs = p_true_map + np.array([18.0, -15.0, 9.0])
            graph.add_gnss_enu(stamp_ns, gnss_obs)

            # Construct drifted raw LIO pose in camera_init
            drift_level = np.array([4.5 * frac, -3.0 * frac, 4.0 * frac])
            p_level_drifted = r_true.T @ p_true_map + drift_level
            r_level = r_true.T @ r_bl
            t_lio = t_bl_inv @ core.make_se3(r_level, p_level_drifted)
            q_lio = core.rot_to_quat_xyzw(t_lio[:3, :3])
            last_p, _, _ = graph.add_lio_odom(stamp_ns, t_lio[:3, 3], q_lio)

        self.assertTrue(graph.aligned)
        self.assertIsNotNone(last_p)
        closure_xy = float(math.hypot(last_p[0], last_p[1]))
        closure_z = float(abs(last_p[2] - 7.0))
        self.assertLess(closure_xy, 0.6, f"Expected XY closure <0.6 m, got {closure_xy:.3f} m")
        self.assertLess(closure_z, 0.6, f"Expected Z closure <0.6 m, got {closure_z:.3f} m")

        payload = graph.keyframe_poses_payload()
        self.assertTrue(payload["aligned"])
        self.assertGreater(len(payload["frames"]), 20)
        self.assertIn("p_map", payload["frames"][0])
        self.assertIn("q_map", payload["frames"][0])

    def test_lio_degeneracy_guard_flags_jump(self) -> None:
        graph = core.LioGnssPoseGraph()
        graph.add_lio_odom(1_000_000_000, [0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0])
        self.assertFalse(graph.lio_degraded)
        graph.add_lio_odom(1_100_000_000, [30.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0])
        self.assertTrue(graph.lio_degraded)
        self.assertIsNotNone(graph.lio_degraded_reason)

    def test_noisy_single_point_gnss_progressive_realign_and_loop_closure(self) -> None:
        t_base_lidar = core.make_se3(
            core.rpy_to_rot(0.0, math.radians(20.0), 0.0),
            [0.0002, -0.0017, 0.085],
        )
        noise_cfg = core.SyntheticGnssNoiseConfig(
            enabled=True, seed=42, xy_std_m=1.2, z_std_m=2.0,
            xy_rw_std_m_per_sqrt_s=0.05, z_rw_std_m_per_sqrt_s=0.08,
            outlier_prob=0.02, outlier_std_m=12.0,
        )
        graph = core.LioGnssPoseGraph(
            t_base_lidar=t_base_lidar,
            keyframe_dist_m=2.0,
            min_align_baseline_m=5.0,
            min_align_pairs=6,
            synthetic_noise=noise_cfg,
        )
        n_steps = 240
        true_yaw_offset = math.radians(15.0)
        r_true = core.rot_z(true_yaw_offset)
        r_bl = t_base_lidar[:3, :3]
        t_bl_inv = core.invert_se3(t_base_lidar)

        def loop_pos(frac: float) -> np.ndarray:
            s = frac * 4.0
            if s < 1.0:
                return np.array([60.0 * s, 0.0, 7.0])
            if s < 2.0:
                return np.array([60.0, 60.0 * (s - 1.0), 7.0])
            if s < 3.0:
                return np.array([60.0 * (3.0 - s), 60.0, 7.0])
            return np.array([0.0, 60.0 * (4.0 - s), 7.0])

        truth_by_kf = []
        for i in range(n_steps + 1):
            frac = i / float(n_steps)
            stamp_ns = int((i + 1) * 500_000_000)
            p_true = loop_pos(frac)
            graph.add_gnss_enu(stamp_ns, p_true)
            drift_level = np.array([3.5 * frac, -2.5 * frac, 2.5 * frac])
            p_level = r_true.T @ p_true + drift_level
            r_level = r_true.T @ r_bl
            t_lio = t_bl_inv @ core.make_se3(r_level, p_level)
            prev_n = len(graph.keyframes)
            graph.add_lio_odom(stamp_ns, t_lio[:3, 3], core.rot_to_quat_xyzw(t_lio[:3, :3]))
            if len(graph.keyframes) > prev_n:
                truth_by_kf.append(p_true)

        self.assertTrue(graph.aligned)
        # Add a verified loop closure between first and last keyframes (true closure = 0)
        ok = graph.add_loop_closure(0, len(graph.keyframes) - 1, [0.0, 0.0, 0.0], 0.0)
        self.assertTrue(ok)
        opt = graph.optimize()
        self.assertEqual(opt["loop_closure_count"], 1)

        est = np.asarray([kf.p_map for kf in graph.keyframes])
        truth = np.asarray(truth_by_kf)
        err_3d = np.linalg.norm(est - truth, axis=1)
        rmse_3d = float(np.sqrt(np.mean(err_3d ** 2)))
        z_std = float(np.std(est[:, 2]))
        yaw_err_deg = abs(math.degrees(core.wrap_angle(graph.alignment_yaw_rad - true_yaw_offset)))
        self.assertLess(yaw_err_deg, 2.0, f"Progressive alignment yaw error too large: {yaw_err_deg:.2f} deg")
        self.assertLess(rmse_3d, 0.90, f"Noisy single-point GNSS 3D RMSE too high: {rmse_3d:.3f} m")
        self.assertLess(z_std, 0.45, f"Cruise Z std under 2m GNSS noise too high: {z_std:.3f} m")
        self.assertLess(opt["solve_ms"], 150.0, f"Optimizer too slow: {opt['solve_ms']:.1f} ms")


if __name__ == "__main__":
    unittest.main()
