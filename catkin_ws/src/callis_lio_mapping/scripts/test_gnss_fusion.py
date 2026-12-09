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

    def _make_aligned_graph(self):
        """Build a small aligned trajectory with exact LIO + GNSS samples."""
        graph = core.LioGnssPoseGraph(
            keyframe_dist_m=1.0,
            keyframe_time_s=0.5,
            min_align_baseline_m=5.0,
            min_align_pairs=6,
        )
        stamp_ns = 0
        for i in range(30):
            stamp_ns = (i + 1) * 500_000_000
            p_true = np.array([float(i), 0.2 * float(i), 7.0], dtype=np.float64)
            graph.add_gnss_enu(stamp_ns, p_true)
            graph.add_lio_odom(stamp_ns, p_true, [0.0, 0.0, 0.0, 1.0])
        return graph, stamp_ns

    def test_lio_jump_returns_gnss_fallback_not_poison_pose(self) -> None:
        graph, stamp_ns = self._make_aligned_graph()
        self.assertTrue(graph.aligned)
        self.assertIsNotNone(graph._last_healthy_pose)
        _, healthy_q = graph._last_healthy_pose

        jump_stamp = stamp_ns + 500_000_000
        fallback_gnss = np.array([29.5, 5.9, 7.1], dtype=np.float64)
        graph.add_gnss_enu(jump_stamp, fallback_gnss)

        # 0.5 s jump from z=7 m to the historical z=-82.82 m divergence.
        p_out, q_out, optimized = graph.add_lio_odom(
            jump_stamp, [29.0, 5.8, -82.82], [0.0, 0.0, 0.0, 1.0]
        )
        self.assertTrue(graph.lio_degraded)
        self.assertFalse(optimized)
        np.testing.assert_allclose(p_out, fallback_gnss, atol=1e-6)
        np.testing.assert_allclose(q_out, healthy_q, atol=1e-9)
        # The diverged t_lio must never be forward-propagated into the output.
        self.assertGreater(p_out[2], -10.0)

    def test_lio_jump_without_gnss_holds_last_healthy_pose(self) -> None:
        graph, stamp_ns = self._make_aligned_graph()
        self.assertTrue(graph.aligned)
        healthy_p, healthy_q = graph._last_healthy_pose

        # No fresh GNSS within max_gnss_gap_s (0.6 s), so fall back to memory.
        jump_stamp = stamp_ns + 5_000_000_000
        p_out, q_out, optimized = graph.add_lio_odom(
            jump_stamp, [29.0, 5.8, -82.82], [0.0, 0.0, 0.0, 1.0]
        )
        self.assertTrue(graph.lio_degraded)
        self.assertFalse(optimized)
        np.testing.assert_allclose(p_out, healthy_p, atol=1e-9)
        np.testing.assert_allclose(q_out, healthy_q, atol=1e-9)

    def test_lio_degeneracy_stays_latched_beyond_ten_seconds(self) -> None:
        graph, stamp_ns = self._make_aligned_graph()
        self.assertTrue(graph.aligned)

        # Linger at the diverged z=-82.82 m for 12.5 s while GNSS stays fresh.
        # A dt-scaled jump threshold (old 25*dt) would wrongly clear the flag
        # after a few seconds and re-accept the diverged pose.
        for k in range(1, 26):
            t_ns = stamp_ns + k * 500_000_000
            graph.add_gnss_enu(t_ns, np.array([29.0 + 0.01 * k, 5.8, 7.0]))
            p_out, _, optimized = graph.add_lio_odom(
                t_ns, [29.0, 5.8, -82.82], [0.0, 0.0, 0.0, 1.0]
            )
            self.assertTrue(graph.lio_degraded, f"lio_degraded cleared at +{k * 0.5:.1f} s")
            self.assertFalse(optimized)
            self.assertGreater(p_out[2], -10.0)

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

    def test_default_vertical_sigmas_and_large_graph_optimize_params(self) -> None:
        graph = core.LioGnssPoseGraph()
        # FAST-LIO's smooth local vertical odometry is trusted, while GNSS Z keeps
        # only gentle long-term authority so adjacent keyframes are not yanked.
        self.assertAlmostEqual(graph.odom_sigma_z_m, 0.06, places=9)
        self.assertAlmostEqual(graph.gnss_sigma_z_m, 0.75, places=9)
        self.assertEqual(graph.optimize_stride_large, 8)
        self.assertEqual(graph.optimize_large_kf_thresh, 150)
        self.assertEqual(graph._kfs_since_opt, 0)

        kf = core.Keyframe(
            kf_id=0,
            stamp_ns=0,
            t_lio=np.eye(4),
            t_level=np.eye(4),
            p_map=np.zeros(3),
            q_map=np.array([0.0, 0.0, 0.0, 1.0]),
        )
        self.assertAlmostEqual(kf.gnss_sigma_z, 0.75, places=9)

    def test_vertical_smoothness_under_gnss_z_jitter(self) -> None:
        """+-1 m single-point GNSS Z jitter must not warp a smooth level flight."""
        graph = core.LioGnssPoseGraph(
            keyframe_dist_m=100.0,  # Force one keyframe per 0.5 s sample.
            keyframe_time_s=0.5,
            min_align_baseline_m=5.0,
            min_align_pairs=6,
            odom_sigma_z_m=0.05,
            gnss_sigma_z_m=0.90,
        )
        rng = np.random.default_rng(2024)
        true_z = 7.0
        raw_gnss_z: list[float] = []
        n_steps = 80
        for i in range(n_steps):
            stamp_ns = (i + 1) * 500_000_000
            # Perfectly smooth level LIO odometry: X/Y move, Z stays at 7 m.
            p_true = np.array([1.0 * i, 0.02 * i, true_z], dtype=np.float64)
            gnss = p_true.copy()
            gnss[2] = true_z + rng.uniform(-1.0, 1.0)
            raw_gnss_z.append(float(gnss[2]))
            graph.add_gnss_enu(stamp_ns, gnss)
            graph.add_lio_odom(stamp_ns, p_true, [0.0, 0.0, 0.0, 1.0])

        self.assertTrue(graph.aligned)
        self.assertGreaterEqual(len(graph.keyframes), 60)

        # Skip the initial alignment transient; the fused map Z must stay flat.
        fused_z = np.asarray([kf.p_map[2] for kf in graph.keyframes[10:]])
        fused_rmse = float(np.sqrt(np.mean((fused_z - true_z) ** 2)))
        fused_max_err = float(np.max(np.abs(fused_z - true_z)))
        raw_rmse = float(np.sqrt(np.mean((np.asarray(raw_gnss_z) - true_z) ** 2)))

        self.assertGreater(raw_rmse, 0.45, "Test did not inject enough GNSS Z jitter")
        self.assertLess(
            fused_rmse,
            0.40,
            f"Fused Z RMSE under +-1 m GNSS jitter too high: {fused_rmse:.3f} m",
        )
        self.assertLess(
            fused_rmse,
            0.5 * raw_rmse,
            f"Fused Z RMSE {fused_rmse:.3f} m not much smaller than raw {raw_rmse:.3f} m",
        )
        self.assertLess(
            fused_max_err,
            0.60,
            f"Fused Z warped by {fused_max_err:.3f} m under +-1 m GNSS jitter",
        )

    def test_optimize_stride_throttles_large_graph_but_loop_closure_forces_optimize(self) -> None:
        graph = core.LioGnssPoseGraph(
            keyframe_dist_m=100.0,  # Force one keyframe per 0.5 s sample.
            keyframe_time_s=0.5,
            min_align_baseline_m=5.0,
            min_align_pairs=6,
            optimize_large_kf_thresh=12,
            optimize_stride_large=3,
        )
        calls = {"count": 0}
        original_optimize = graph.optimize

        def counting_optimize(*args, **kwargs):
            calls["count"] += 1
            return original_optimize(*args, **kwargs)

        graph.optimize = counting_optimize  # type: ignore[method-assign]

        calls_at_threshold = 0
        n_steps = 28
        for i in range(n_steps):
            stamp_ns = (i + 1) * 500_000_000
            p_true = np.array([1.0 * i, 0.0, 7.0], dtype=np.float64)
            graph.add_gnss_enu(stamp_ns, p_true)
            graph.add_lio_odom(stamp_ns, p_true, [0.0, 0.0, 0.0, 1.0])
            if len(graph.keyframes) == 12:
                self.assertTrue(graph.aligned)
                calls_at_threshold = calls["count"]
                # Alignment completes on keyframe 6, then every new keyframe up
                # to the threshold is optimized (6..12 -> 7 calls).
                self.assertEqual(calls_at_threshold, 7)

        self.assertTrue(graph.aligned)
        self.assertEqual(len(graph.keyframes), n_steps)
        # 16 keyframes past the threshold at stride 3 -> exactly 5 optimizations,
        # instead of one per keyframe.
        self.assertEqual(calls["count"] - calls_at_threshold, 5)
        self.assertLess(calls["count"] - calls_at_threshold, n_steps - 12)
        # The final keyframe is off-stride, so a pending optimization is queued.
        self.assertEqual(graph._kfs_since_opt, 1)

        before_loop = calls["count"]
        version_before = graph.keyframe_version
        self.assertTrue(
            graph.add_loop_closure(0, len(graph.keyframes) - 1, [0.0, 0.0, 0.0], 0.0)
        )
        # add_loop_closure() must optimize immediately, bypassing the stride.
        self.assertEqual(calls["count"], before_loop + 1)
        self.assertEqual(graph._kfs_since_opt, 0)
        self.assertGreater(graph.keyframe_version, version_before)
        self.assertEqual(graph.last_opt["loop_closure_count"], 1)


    def test_urban_canyon_gnss_outage_and_multipath_stress(self) -> None:
        """GNSS blackout + heavy multipath stress in a synthetic urban canyon."""
        lat0, lon0, alt0 = 31.2304, 121.4737, 12.0  # Shanghai-style low-alt datum

        def enu_to_lla(p_enu: np.ndarray) -> tuple[float, float, float]:
            lat_rad = math.radians(lat0)
            sin_lat = math.sin(lat_rad)
            n_rad = core.WGS84_A / math.sqrt(1.0 - core.WGS84_E2 * sin_lat * sin_lat)
            m_rad = (
                core.WGS84_A
                * (1.0 - core.WGS84_E2)
                / (1.0 - core.WGS84_E2 * sin_lat * sin_lat) ** 1.5
            )
            lat = lat0 + math.degrees(float(p_enu[1]) / m_rad)
            lon = lon0 + math.degrees(float(p_enu[0]) / (n_rad * math.cos(lat_rad)))
            return lat, lon, alt0 + float(p_enu[2])

        noise_cfg = core.SyntheticGnssNoiseConfig(
            enabled=True,
            seed=7,
            xy_std_m=1.2,
            outlier_prob=0.15,
            outlier_std_m=12.0,
            outage_intervals_s=((10.0, 22.0),),
        )
        graph = core.LioGnssPoseGraph(
            keyframe_dist_m=1.0,
            keyframe_time_s=0.5,
            min_align_baseline_m=5.0,
            min_align_pairs=6,
            synthetic_noise=noise_cfg,
        )

        def route(t_s: float) -> np.ndarray:
            # L-shaped canyon run at ~1.5 m/s with a corner inside the blackout.
            if t_s <= 20.0:
                return np.array([1.5 * t_s, 0.0, 7.0])
            if t_s <= 40.0:
                return np.array([30.0, 1.5 * (t_s - 20.0), 7.0])
            return np.array([30.0 - 1.5 * (t_s - 40.0), 30.0, 7.0])

        # add_gnss_lla anchors the local ENU frame at the first fix, so the
        # resulting map frame is offset by the first true position.
        map_origin = route(0.5)
        n_steps = 90
        true_yaw_offset = math.radians(10.0)
        r_true = core.rot_z(true_yaw_offset)

        fused_by_stamp: dict[int, np.ndarray] = {}
        truth_by_stamp: dict[int, np.ndarray] = {}
        aligned_by_stamp: dict[int, bool] = {}
        blackout_errors: list[float] = []
        any_nonfinite = False

        for i in range(n_steps + 1):
            t_s = (i + 1) * 0.5
            stamp_ns = int(t_s * 1e9)
            p_true = route(t_s)
            lat, lon, alt = enu_to_lla(p_true)
            graph.add_gnss_lla(stamp_ns, lat, lon, alt)

            drift_level = np.array([0.6, -0.4, 0.3]) * (t_s / 45.0)
            p_level = r_true.T @ p_true + drift_level
            t_lio = core.make_se3(r_true.T, p_level)
            p_out, _, _ = graph.add_lio_odom(
                stamp_ns, t_lio[:3, 3], core.rot_to_quat_xyzw(t_lio[:3, :3])
            )
            fused_by_stamp[stamp_ns] = p_out.copy()
            truth_by_stamp[stamp_ns] = p_true
            aligned_by_stamp[stamp_ns] = bool(graph.aligned)
            if not np.all(np.isfinite(p_out)):
                any_nonfinite = True
            rel_s = t_s - 0.5
            if 10.0 <= rel_s <= 22.0:
                fused_xy = (p_out + map_origin)[:2]
                blackout_errors.append(float(np.linalg.norm(fused_xy - p_true[:2])))

        self.assertFalse(any_nonfinite, "Fused pose became non-finite")
        self.assertGreater(graph.gnss_outage_dropped, 0, "No GNSS fixes were dropped")
        # The blackout must actually remove fixes from the measurement buffer.
        self.assertTrue(graph.gnss_buffer)
        self.assertIsNotNone(graph._first_gnss_stamp_ns)
        for stamp_ns, *_ in graph.gnss_buffer:
            rel_s = (stamp_ns - graph._first_gnss_stamp_ns) * 1e-9
            self.assertFalse(
                10.0 <= rel_s <= 22.0, f"Outage fix leaked into buffer at rel={rel_s:.2f}s"
            )

        # The LIO-only dead-reckoning through the 12 s outage must stay bounded.
        self.assertTrue(blackout_errors, "Blackout window was never exercised")
        max_blackout_err = max(blackout_errors)
        self.assertLess(
            max_blackout_err, 2.0, f"Fused XY error in blackout too high: {max_blackout_err:.2f} m"
        )

        # Raw single-point GNSS (multipath included) versus fused, post-alignment.
        anchor = map_origin
        raw_sq: list[float] = []
        for stamp_ns, enu, _, _ in graph.gnss_buffer:
            raw_xy = np.asarray(enu, dtype=np.float64)[:2] + anchor[:2]
            raw_sq.append(float(np.sum((raw_xy - truth_by_stamp[stamp_ns][:2]) ** 2)))
        raw_rmse = float(np.sqrt(np.mean(raw_sq))) if raw_sq else 0.0

        fused_sq: list[float] = []
        for stamp_ns, p_out in fused_by_stamp.items():
            if aligned_by_stamp[stamp_ns]:
                fused_xy = (p_out + map_origin)[:2]
                fused_sq.append(float(np.sum((fused_xy - truth_by_stamp[stamp_ns][:2]) ** 2)))
        self.assertGreater(len(fused_sq), 40, "Too few aligned fused samples")
        fused_rmse = float(np.sqrt(np.mean(fused_sq)))

        fused_max = max(
            np.linalg.norm(fused_by_stamp[s][:2] + map_origin[:2] - truth_by_stamp[s][:2])
            for s in fused_by_stamp
            if aligned_by_stamp[s]
        )
        raw_max = max(raw_sq) ** 0.5

        self.assertGreater(graph.gnss_rejected, 0, "Multipath outliers were never gated")
        self.assertGreater(raw_max, 15.0, "Test did not inject real multipath spikes")
        # Spikes that survived the noise generator are either gated or damped by
        # the Huber robust kernel: the fused error never inherits their magnitude.
        self.assertLess(fused_max, 3.0, f"Multipath spike leaked into fuse: {fused_max:.2f} m")
        self.assertLess(fused_rmse, 1.3, f"Fused XY RMSE too high: {fused_rmse:.3f} m")
        self.assertLess(
            fused_rmse,
            0.25 * raw_rmse,
            f"Fused RMSE {fused_rmse:.3f} m not significantly below raw {raw_rmse:.3f} m",
        )

        stats = graph.stats_dict()
        self.assertEqual(stats["gnss_outage_dropped"], graph.gnss_outage_dropped)
        self.assertTrue(stats["synthetic_noise_enabled"])


if __name__ == "__main__":
    unittest.main()
