#!/usr/bin/env python3
"""Unit tests for the Stage H0 independent ground-truth metrics.

Run from this directory with::

    python3 -m unittest -v test_stage_h0_metrics

The test module only requires the Python standard library and NumPy.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np


_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.abspath(os.path.join(_HERE, "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from callis_sim.stage_h0_metrics import (  # noqa: E402
    evaluate_corridor_pointcloud_accuracy,
    evaluate_sensor_compliance_3_3_3_2,
    evaluate_trajectory_accuracy,
)


def _patch_cloud(checkpoints, z_for_index=None, half_extent=0.4, step=0.2):
    """Build a small dense planar patch around every checkpoint."""
    offsets = np.arange(-half_extent, half_extent + 1e-9, step)
    rows = []
    for index, checkpoint in enumerate(checkpoints):
        x, y, checkpoint_z = checkpoint["xyz"]
        z = checkpoint_z if z_for_index is None else z_for_index(index, checkpoint)
        for dx in offsets:
            for dy in offsets:
                rows.append((x + dx, y + dy, z))
    return np.asarray(rows, dtype=float)


class TestTrajectoryAccuracy(unittest.TestCase):
    def setUp(self):
        self.stamps = np.arange(0.0, 1.0 + 1e-9, 0.01)
        self.truth = np.column_stack(
            (
                0.2 * self.stamps,
                np.zeros_like(self.stamps),
                100.0 + 0.5 * self.stamps,
            )
        )

    def test_exact_trajectory_passes_with_zero_error(self):
        result = evaluate_trajectory_accuracy(
            self.stamps, self.truth, self.stamps, self.truth
        )
        self.assertEqual(result["matched_samples"], self.stamps.size)
        for key in (
            "x_rmse_m",
            "y_rmse_m",
            "z_rmse_m",
            "xy_rmse_m",
            "max_xy_err_m",
            "max_z_err_m",
        ):
            self.assertAlmostEqual(result[key], 0.0, places=12)
        self.assertTrue(result["pass_3_3_2_3"])

    def test_xy_bias_fails_3_3_2_3(self):
        estimate = self.truth.copy()
        estimate[:, 0] += 0.31
        result = evaluate_trajectory_accuracy(
            self.stamps, estimate, self.stamps, self.truth
        )
        self.assertAlmostEqual(result["x_rmse_m"], 0.31, places=9)
        self.assertAlmostEqual(result["y_rmse_m"], 0.0, places=12)
        self.assertAlmostEqual(result["xy_rmse_m"], 0.31, places=9)
        self.assertFalse(result["pass_3_3_2_3"])

    def test_y_bias_fails_even_when_x_is_exact(self):
        estimate = self.truth.copy()
        estimate[:, 1] += 0.305
        result = evaluate_trajectory_accuracy(
            self.stamps, estimate, self.stamps, self.truth
        )
        self.assertAlmostEqual(result["y_rmse_m"], 0.305, places=9)
        self.assertFalse(result["pass_3_3_2_3"])

    def test_z_bias_fails_3_3_2_3(self):
        estimate = self.truth.copy()
        estimate[:, 2] += 0.55
        result = evaluate_trajectory_accuracy(
            self.stamps, estimate, self.stamps, self.truth
        )
        self.assertAlmostEqual(result["z_rmse_m"], 0.55, places=9)
        self.assertAlmostEqual(result["max_z_err_m"], 0.55, places=9)
        self.assertFalse(result["pass_3_3_2_3"])

    def test_truth_samples_are_linearly_interpolated(self):
        truth_stamps = np.array([0.0, 0.1, 0.2])
        truth_xyz = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        )
        estimate_stamps = np.array([0.05, 0.15])
        estimate_xyz = np.array(
            [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]]
        )
        result = evaluate_trajectory_accuracy(
            estimate_stamps, estimate_xyz, truth_stamps, truth_xyz
        )
        self.assertEqual(result["matched_samples"], 2)
        self.assertAlmostEqual(result["x_rmse_m"], 0.0, places=12)
        self.assertTrue(result["pass_3_3_2_3"])

    def test_sparse_truth_gap_is_rejected(self):
        truth_stamps = np.array([0.0, 0.5, 1.0])
        truth_xyz = np.zeros((3, 3))
        result = evaluate_trajectory_accuracy(
            np.array([0.25]), np.zeros((1, 3)), truth_stamps, truth_xyz
        )
        self.assertEqual(result["matched_samples"], 0)
        self.assertEqual(result["x_rmse_m"], float("inf"))
        self.assertFalse(result["pass_3_3_2_3"])

    def test_exact_truth_timestamp_is_accepted_despite_sparse_gap(self):
        truth_stamps = np.array([0.0, 0.5])
        truth_xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        result = evaluate_trajectory_accuracy(
            np.array([0.0]), np.zeros((1, 3)), truth_stamps, truth_xyz
        )
        self.assertEqual(result["matched_samples"], 1)
        self.assertAlmostEqual(result["x_rmse_m"], 0.0, places=12)

    def test_estimates_outside_truth_span_are_not_matched(self):
        result = evaluate_trajectory_accuracy(
            np.array([-0.1, 1.1]),
            np.zeros((2, 3)),
            self.stamps,
            self.truth,
        )
        self.assertEqual(result["matched_samples"], 0)
        self.assertFalse(result["pass_3_3_2_3"])

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            evaluate_trajectory_accuracy(
                self.stamps[:-1], self.truth, self.stamps, self.truth
            )
        with self.assertRaises(ValueError):
            evaluate_trajectory_accuracy(
                self.stamps, self.truth[:, :2], self.stamps, self.truth
            )


class TestCorridorPointCloudAccuracy(unittest.TestCase):
    @staticmethod
    def _straight_gt(length_m, width_m=20.0, extra=None):
        spec = {
            "roads": [
                {
                    "id": "road-0",
                    "points": [[0.0, 0.0, 0.0], [float(length_m), 0.0, 0.0]],
                    "width_m": float(width_m),
                }
            ]
        }
        if extra:
            spec.update(extra)
        return spec

    @staticmethod
    def _explicit_checkpoints(count, segment_ids, bad_indices=(), bad_z=0.4):
        rows = []
        for index in range(count):
            # Ground-truth checkpoints stay on the true road surface; bad_z is
            # used by the synthetic map, not by the truth.
            rows.append(
                {
                    "segment_id": int(segment_ids[index]),
                    "xyz": [10.0 + 30.0 * index, 0.0, 0.0],
                    "normal": [0.0, 0.0, 1.0],
                }
            )
        return rows

    @staticmethod
    def _bad_cloud(checkpoints, bad_indices, bad_z):
        bad_indices = set(bad_indices)
        return _patch_cloud(
            checkpoints,
            z_for_index=lambda index, _checkpoint: (
                bad_z if index in bad_indices else 0.0
            ),
        )

    def test_perfect_map_and_1000m_segmentation(self):
        gt = self._straight_gt(3000.0)
        empty = np.empty((0, 3))
        probe = evaluate_corridor_pointcloud_accuracy(empty, gt)
        self.assertEqual(probe["checkpoint_count"], 30)
        self.assertEqual(len(probe["segments"]), 3)
        self.assertEqual(
            [segment["length_m"] for segment in probe["segments"]],
            [1000.0, 1000.0, 1000.0],
        )
        self.assertFalse(probe["pass_3_3_2_2"])

        cloud = _patch_cloud(probe["checkpoints"])
        result = evaluate_corridor_pointcloud_accuracy(cloud, gt)
        self.assertEqual(result["checkpoint_count"], 30)
        self.assertEqual(result["matched_checkpoints"], 30)
        self.assertAlmostEqual(result["frac_lt_0p3m"], 1.0)
        self.assertAlmostEqual(result["frac_lt_0p5m"], 1.0)
        self.assertAlmostEqual(result["overall_rmse_m"], 0.0, places=9)
        self.assertAlmostEqual(result["max_segment_rmse_m"], 0.0, places=9)
        self.assertAlmostEqual(result["ghosting_z_p50_m"], 0.0, places=9)
        self.assertAlmostEqual(result["ghosting_z_p95_m"], 0.0, places=9)
        self.assertTrue(result["pass_3_3_2_2"])

    def test_fraction_boundary_passes_at_above_70_percent(self):
        # 22/30 = 0.733 < 0.3 m, 30/30 < 0.5 m; worst segment RMSE = 0.358 m.
        checkpoints = self._explicit_checkpoints(
            30, [index // 10 for index in range(30)], bad_indices=set(range(8))
        )
        gt = self._straight_gt(
            3000.0, extra={"checkpoints": checkpoints}
        )
        cloud = self._bad_cloud(checkpoints, range(8), 0.4)
        result = evaluate_corridor_pointcloud_accuracy(cloud, gt)
        self.assertAlmostEqual(result["frac_lt_0p3m"], 22.0 / 30.0)
        self.assertAlmostEqual(result["frac_lt_0p5m"], 1.0)
        self.assertAlmostEqual(result["max_segment_rmse_m"], np.sqrt(8 * 0.16 / 10))
        self.assertTrue(result["pass_3_3_2_2"])

    def test_exactly_70_percent_fraction_passes(self):
        # 21/30 is exactly the 70% inclusive threshold.
        checkpoints = self._explicit_checkpoints(
            30, [index // 10 for index in range(30)], bad_indices=set(range(9))
        )
        gt = self._straight_gt(
            3000.0, extra={"checkpoints": checkpoints}
        )
        result = evaluate_corridor_pointcloud_accuracy(
            self._bad_cloud(checkpoints, range(9), 0.4), gt
        )
        self.assertAlmostEqual(result["frac_lt_0p3m"], 0.70)
        self.assertAlmostEqual(result["frac_lt_0p5m"], 1.0)
        self.assertTrue(result["pass_3_3_2_2"])

    def test_exactly_95_percent_fraction_passes(self):
        # 38/40 is exactly the 95% inclusive threshold.
        checkpoints = self._explicit_checkpoints(
            40, [index // 10 for index in range(40)], bad_indices=set(range(2))
        )
        gt = self._straight_gt(
            4000.0, extra={"checkpoints": checkpoints}
        )
        result = evaluate_corridor_pointcloud_accuracy(
            self._bad_cloud(checkpoints, range(2), 0.6), gt
        )
        self.assertAlmostEqual(result["frac_lt_0p3m"], 0.95)
        self.assertAlmostEqual(result["frac_lt_0p5m"], 0.95)
        self.assertTrue(result["pass_3_3_2_2"])

    def test_70_percent_fraction_fails_below_threshold(self):
        # 20/30 = 0.667 < 0.70, while every point is still inside 0.5 m.
        checkpoints = self._explicit_checkpoints(
            30, [index // 10 for index in range(30)], bad_indices=set(range(10))
        )
        gt = self._straight_gt(
            3000.0, extra={"checkpoints": checkpoints}
        )
        result = evaluate_corridor_pointcloud_accuracy(
            self._bad_cloud(checkpoints, range(10), 0.4), gt
        )
        self.assertAlmostEqual(result["frac_lt_0p3m"], 20.0 / 30.0)
        self.assertAlmostEqual(result["frac_lt_0p5m"], 1.0)
        self.assertLess(result["frac_lt_0p3m"], 0.70)
        self.assertFalse(result["pass_3_3_2_2"])

    def test_95_percent_fraction_fails_with_coarse_outliers(self):
        # 22/30 = 0.733 passes the 70% check, but 22/30 < 0.95 fails the
        # 0.5 m check because the outliers are at 0.6 m.
        checkpoints = self._explicit_checkpoints(
            30,
            [index // 10 for index in range(30)],
            bad_indices=set(range(8)),
            bad_z=0.6,
        )
        gt = self._straight_gt(
            3000.0, extra={"checkpoints": checkpoints}
        )
        result = evaluate_corridor_pointcloud_accuracy(
            self._bad_cloud(checkpoints, range(8), 0.6), gt
        )
        self.assertAlmostEqual(result["frac_lt_0p3m"], 22.0 / 30.0)
        self.assertAlmostEqual(result["frac_lt_0p5m"], 22.0 / 30.0)
        self.assertLess(result["frac_lt_0p5m"], 0.95)
        self.assertFalse(result["pass_3_3_2_2"])

    def test_max_segment_rmse_can_fail_independently(self):
        # One very short segment has a single 1.2 m outlier; 99 other points
        # are perfect.  Global fractions pass, but the worst segment RMSE > 1 m.
        segment_ids = [0] + [1] * 50 + [2] * 49
        checkpoints = self._explicit_checkpoints(
            100, segment_ids, bad_indices={0}, bad_z=1.2
        )
        gt = self._straight_gt(
            3000.0, extra={"checkpoints": checkpoints}
        )
        result = evaluate_corridor_pointcloud_accuracy(
            self._bad_cloud(checkpoints, {0}, 1.2), gt
        )
        self.assertAlmostEqual(result["frac_lt_0p3m"], 0.99)
        self.assertAlmostEqual(result["frac_lt_0p5m"], 0.99)
        self.assertAlmostEqual(result["max_segment_rmse_m"], 1.2, places=9)
        self.assertGreaterEqual(result["max_segment_rmse_m"], 1.0)
        self.assertFalse(result["pass_3_3_2_2"])

    def test_narrow_road_checkpoints_stay_on_road(self):
        gt = self._straight_gt(1000.0, width_m=6.0)
        probe = evaluate_corridor_pointcloud_accuracy(np.empty((0, 3)), gt)
        lateral = [abs(point["xyz"][1]) for point in probe["checkpoints"]]
        self.assertLessEqual(max(lateral), 3.0 + 1e-9)
        result = evaluate_corridor_pointcloud_accuracy(
            _patch_cloud(probe["checkpoints"]), gt
        )
        self.assertAlmostEqual(result["frac_lt_0p3m"], 1.0)
        self.assertTrue(result["pass_3_3_2_2"])

    def test_explicit_checkpoints_override_automatic_sampling(self):
        checkpoints = [
            {"segment_id": 0, "xyz": [100.0, 0.0, 0.0], "normal": [0, 0, 1]},
            {"segment_id": 0, "xyz": [200.0, 5.0, 0.0], "normal": [0, 0, 1]},
        ]
        gt = self._straight_gt(1000.0, extra={"checkpoints": checkpoints})
        result = evaluate_corridor_pointcloud_accuracy(
            _patch_cloud(checkpoints), gt
        )
        self.assertEqual(result["checkpoint_count"], 2)
        self.assertEqual(result["segments"][0]["checkpoint_count"], 2)
        self.assertEqual(len(result["segments"]), 1)

    def test_double_layer_ghosting_is_detected(self):
        gt = self._straight_gt(100.0)
        x = np.arange(0.0, 100.0 + 1e-9, 0.5)
        y = np.arange(-10.0, 10.0 + 1e-9, 0.5)
        xx, yy = np.meshgrid(x, y)
        lower = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, -0.3)))
        upper = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 0.3)))
        cloud = np.vstack((lower, upper))
        result = evaluate_corridor_pointcloud_accuracy(cloud, gt)
        self.assertAlmostEqual(result["ghosting_z_p50_m"], 0.6, places=6)
        self.assertAlmostEqual(result["ghosting_z_p95_m"], 0.6, places=6)
        self.assertGreaterEqual(result["ghosting_cell_count"], 1)
        # A symmetric double layer still has its local plane at z=0, so the
        # geometric accuracy check is independently satisfied.
        self.assertAlmostEqual(result["frac_lt_0p3m"], 1.0)
        self.assertTrue(result["pass_3_3_2_2"])

    def test_clean_single_layer_has_no_ghosting(self):
        gt = self._straight_gt(100.0)
        x = np.arange(0.0, 100.0 + 1e-9, 0.5)
        y = np.arange(-10.0, 10.0 + 1e-9, 0.5)
        xx, yy = np.meshgrid(x, y)
        cloud = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
        result = evaluate_corridor_pointcloud_accuracy(cloud, gt)
        self.assertAlmostEqual(result["ghosting_z_p50_m"], 0.0, places=9)
        self.assertAlmostEqual(result["ghosting_z_p95_m"], 0.0, places=9)
        self.assertTrue(result["pass_3_3_2_2"])

    def test_scale_references_are_measured(self):
        gt = self._straight_gt(
            1000.0,
            extra={
                "scale_refs": [
                    {
                        "name": "exact",
                        "p1": [0.0, 0.0, 0.0],
                        "p2": [10.0, 0.0, 0.0],
                        "true_dist_m": 10.0,
                    },
                    {
                        "name": "ten_percent_short",
                        "p1": [0.0, 0.0, 0.0],
                        "p2": [20.0, 0.0, 0.0],
                        "true_dist_m": 22.0,
                    },
                ]
            },
        )
        cloud = np.array(
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]
        )
        result = evaluate_corridor_pointcloud_accuracy(cloud, gt)
        refs = {item["name"]: item for item in result["scale_refs"]}
        self.assertAlmostEqual(refs["exact"]["rel_error"], 0.0, places=12)
        self.assertAlmostEqual(
            refs["ten_percent_short"]["rel_error"], 2.0 / 22.0, places=9
        )
        self.assertAlmostEqual(
            result["max_scale_rel_error"], 2.0 / 22.0, places=9
        )

    def test_missing_map_support_is_infinite_residual(self):
        gt = self._straight_gt(1000.0)
        result = evaluate_corridor_pointcloud_accuracy(np.empty((0, 3)), gt)
        self.assertEqual(result["matched_checkpoints"], 0)
        self.assertEqual(result["overall_rmse_m"], float("inf"))
        self.assertEqual(result["max_segment_rmse_m"], float("inf"))
        self.assertEqual(result["frac_lt_0p3m"], 0.0)
        self.assertFalse(result["pass_3_3_2_2"])


class TestSensorCompliance(unittest.TestCase):
    @staticmethod
    def _compliant():
        return {
            "lidar_rate_hz": 10.0,
            "lidar_max_range_m": 250.0,
            "lidar_hfov_deg": 70.0,
            "lidar_has_multi_return_fields": True,
            "rgb_width": 1024,
            "rgb_height": 1024,
            "rgb_rate_hz": 10.0,
            "rgb_hfov_deg": 70.0,
            "rgb_gsd_m": 0.10,
            "imu_rate_hz": 200.0,
            "gnss_pos_rate_hz": 5.0,
            "gnss_heading_rate_hz": 5.0,
            "lidar_rgb_sync_p95_ms": 20.0,
            "cruise_alt_agl_m": 100.0,
            "cruise_speed_mps": 10.0,
        }

    def test_compliant_sensor_suite_passes(self):
        result = evaluate_sensor_compliance_3_3_3_2(self._compliant())
        self.assertTrue(result["all_passed"])
        self.assertEqual(result["failed_checks"], [])
        self.assertEqual(result["failed_check_count"], 0)
        self.assertGreaterEqual(result["check_count"], 13)
        for name, item in result["checks"].items():
            self.assertTrue(item["passed"], msg=name)
            self.assertEqual(item["status"], "pass")
            self.assertTrue(result[f"pass_{name}"])

    def test_each_violation_is_reported(self):
        violations = {
            "lidar_rate_hz": 9.49,
            "lidar_max_range_m": 200.0,
            "lidar_hfov_deg": 69.9,
            "lidar_has_multi_return_fields": False,
            "rgb_width": 1023,
            "rgb_height": 1023,
            "rgb_rate_hz": 9.49,
            "rgb_hfov_deg": 69.9,
            "rgb_gsd_m": 0.15,
            "imu_rate_hz": 194.9,
            "gnss_pos_rate_hz": 1.0,
            "gnss_heading_rate_hz": 1.0,
            "lidar_rgb_sync_p95_ms": 25.1,
            "cruise_alt_agl_m": 97.9,
            "cruise_speed_mps": 9.79,
        }
        for field, value in violations.items():
            with self.subTest(field=field):
                stats = self._compliant()
                stats[field] = value
                result = evaluate_sensor_compliance_3_3_3_2(stats)
                self.assertFalse(result["all_passed"])
                self.assertIn(field, result["failed_checks"])
                self.assertFalse(result["checks"][field]["passed"])
                self.assertEqual(result["checks"][field]["status"], "fail")

    def test_inclusive_and_exclusive_boundaries(self):
        cases = [
            ("lidar_rate_hz", 9.5, True),
            ("lidar_max_range_m", 200.0, False),
            ("lidar_max_range_m", 200.0001, True),
            ("lidar_hfov_deg", 70.0, True),
            ("rgb_width", 1024, True),
            ("rgb_height", 1024, True),
            ("rgb_rate_hz", 9.5, True),
            ("rgb_hfov_deg", 70.0, True),
            ("rgb_gsd_m", 0.15, False),
            ("imu_rate_hz", 195.0, True),
            ("gnss_pos_rate_hz", 1.0, False),
            ("gnss_pos_rate_hz", 1.0001, True),
            ("gnss_heading_rate_hz", 1.0, False),
            ("lidar_rgb_sync_p95_ms", 25.0, True),
            ("lidar_rgb_sync_p95_ms", 25.1, False),
            ("cruise_alt_agl_m", 98.0, True),
            ("cruise_alt_agl_m", 97.9, False),
            ("cruise_speed_mps", 9.8, True),
            ("cruise_speed_mps", 9.79, False),
        ]
        for field, value, expected in cases:
            with self.subTest(field=field, value=value):
                stats = self._compliant()
                stats[field] = value
                result = evaluate_sensor_compliance_3_3_3_2(stats)
                self.assertEqual(
                    result["checks"][field]["passed"],
                    expected,
                    msg=f"{field}={value}",
                )
                self.assertEqual(result["all_passed"], expected)

    def test_missing_or_invalid_values_fail(self):
        for field in (
            "lidar_rate_hz",
            "rgb_width",
            "imu_rate_hz",
            "lidar_rgb_sync_p95_ms",
            "cruise_alt_agl_m",
        ):
            with self.subTest(field=field):
                stats = self._compliant()
                stats.pop(field)
                result = evaluate_sensor_compliance_3_3_3_2(stats)
                self.assertFalse(result["all_passed"])
                self.assertIn(field, result["failed_checks"])
                self.assertIsNone(result["checks"][field]["measured"])

        stats = self._compliant()
        stats["lidar_rate_hz"] = float("nan")
        result = evaluate_sensor_compliance_3_3_3_2(stats)
        self.assertFalse(result["all_passed"])
        self.assertFalse(result["checks"]["lidar_rate_hz"]["passed"])

    def test_thresholds_are_reported(self):
        result = evaluate_sensor_compliance_3_3_3_2(self._compliant())
        self.assertEqual(result["checks"]["lidar_rate_hz"]["threshold"], ">= 9.5 Hz")
        self.assertEqual(
            result["checks"]["lidar_rgb_sync_p95_ms"]["threshold"],
            "<= 25.0 ms",
        )
        self.assertEqual(
            result["checks"]["cruise_speed_mps"]["threshold"], ">= 9.8 m/s"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)