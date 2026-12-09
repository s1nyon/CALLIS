#!/usr/bin/env python3
"""Unit tests for the ROS-free submap loop-closure module.

Run directly with::

    python3 test_submap_loop_closure.py -v

The tests cover: exact 4-DoF recovery on an L-shaped street corner, rejection
of a featureless straight ground strip, rejection of non-overlapping clouds,
temporal/index pre-gates, the horizontal correction gate, the NumPy nearest
neighbour fallback, and an end-to-end SubmapLoopDetector detection.
"""

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import submap_loop_closure as slc


DEG = math.pi / 180.0


def _rot_z(points: np.ndarray, yaw: float) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)
    out = np.array(points, dtype=np.float64, copy=True)
    x = out[..., 0].copy()
    y = out[..., 1].copy()
    out[..., 0] = c * x - s * y
    out[..., 1] = s * x + c * y
    return out


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def make_l_corner_cloud(seed: int = 7, n: int = 1600) -> np.ndarray:
    """L-shaped building corner (two vertical walls) plus a ground patch."""

    rng = np.random.default_rng(seed)
    n_ground = int(round(n * 0.35))
    n_wall_x = (n - n_ground) // 2
    n_wall_y = n - n_ground - n_wall_x

    # Wall running along +X at y=-4, and wall running along +Y at x=-4.
    x1 = rng.uniform(-5.0, 5.0, n_wall_x)
    y1 = np.full(n_wall_x, -4.0)
    z1 = rng.uniform(0.05, 3.0, n_wall_x)

    x2 = np.full(n_wall_y, -4.0)
    y2 = rng.uniform(-4.0, 4.0, n_wall_y)
    z2 = rng.uniform(0.05, 3.0, n_wall_y)

    x3 = rng.uniform(-5.0, 5.0, n_ground)
    y3 = rng.uniform(-4.0, 4.0, n_ground)
    z3 = np.zeros(n_ground)

    points = np.column_stack(
        [
            np.concatenate([x1, x2, x3]),
            np.concatenate([y1, y2, y3]),
            np.concatenate([z1, z2, z3]),
        ]
    )
    points += rng.normal(0.0, 0.008, points.shape)
    return points


def make_flat_strip(seed: int = 11, n: int = 1000) -> np.ndarray:
    """A long, narrow ground strip: no side walls, weakly constrained along X."""

    rng = np.random.default_rng(seed)
    x = rng.uniform(-20.0, 20.0, n)
    y = rng.uniform(-1.0, 1.0, n)
    z = rng.normal(0.0, 0.01, n)
    return np.column_stack([x, y, z])


def make_known_pair(
    seed: int = 7,
    n: int = 1600,
    dx: float = 0.6,
    dy: float = -0.4,
    dz: float = 0.35,
    dyaw_deg: float = 5.0,
):
    """Return ``(src, tgt)`` for which ``Rz(dyaw) src + t`` equals ``tgt``."""

    tgt = make_l_corner_cloud(seed=seed, n=n)
    dyaw = dyaw_deg * DEG
    translation = np.array([dx, dy, dz], dtype=np.float64)
    src = _rot_z(tgt - translation, -dyaw)
    return src, tgt, translation, dyaw


def add_static_pair(
    detector: slc.SubmapLoopDetector,
    base_cloud: np.ndarray,
    p_j: np.ndarray,
    yaw_j: float,
    kf_i: int = 100,
    kf_j: int = 140,
    stamp_i_ns: int = 0,
    stamp_j_ns: int = 30_000_000_000,
) -> np.ndarray:
    """Add keyframe i at the origin and keyframe j at a true pose.

    Returns the local cloud stored for keyframe j.  The caller may then replace
    the stored map pose with a biased prediction to exercise ICP correction.
    """

    detector.add_keyframe_scan(kf_i, stamp_i_ns, base_cloud, np.zeros(3), 0.0)
    local_j = _rot_z(base_cloud - p_j, -yaw_j)
    detector.add_keyframe_scan(kf_j, stamp_j_ns, local_j, p_j, yaw_j)
    return local_j


class TestVoxelDownsample(unittest.TestCase):
    def test_shape_cap_and_determinism(self):
        rng = np.random.default_rng(3)
        points = rng.normal(size=(5000, 3))
        out1 = slc.voxel_downsample(points, voxel_m=0.25, max_points=1200)
        out2 = slc.voxel_downsample(points, voxel_m=0.25, max_points=1200)
        self.assertEqual(out1.ndim, 2)
        self.assertEqual(out1.shape[1], 3)
        self.assertLessEqual(out1.shape[0], 1200)
        self.assertGreater(out1.shape[0], 0)
        np.testing.assert_array_equal(out1, out2)

    def test_empty_and_invalid_rows(self):
        empty = slc.voxel_downsample(np.empty((0, 3)), 0.25, 1200)
        self.assertEqual(empty.shape, (0, 3))
        points = np.array(
            [[0.0, 0.0, 0.0], [np.nan, 1.0, 2.0], [0.1, 0.1, 0.1]],
            dtype=np.float64,
        )
        out = slc.voxel_downsample(points, 0.25, 1200)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreater(out.shape[0], 0)


class TestRegister4DoF(unittest.TestCase):
    def test_known_l_corner_transform(self):
        src, tgt, translation, dyaw = make_known_pair()
        result = slc.register_4dof_icp(
            src, tgt, max_corresp_m=1.2, max_iters=15
        )

        estimated = np.array([result["dx"], result["dy"], result["dz"]])
        trans_err = float(np.linalg.norm(estimated - translation))
        yaw_err_deg = abs(_wrap(result["dyaw"] - dyaw)) / DEG

        self.assertLess(trans_err, 0.05, f"translation error {trans_err:.4f} m")
        self.assertLess(yaw_err_deg, 0.5, f"yaw error {yaw_err_deg:.3f} deg")
        self.assertGreater(result["fitness"], 0.8)
        self.assertLess(result["rmse_m"], 0.1)
        self.assertGreaterEqual(result["inlier_count"], 3)
        self.assertGreater(result["xy_eigen_ratio"], 0.08)

    def test_flat_strip_is_degenerate(self):
        strip = make_flat_strip()
        result = slc.register_4dof_icp(strip, strip, max_iters=10)

        self.assertGreater(result["fitness"], 0.9)
        self.assertLess(result["xy_eigen_ratio"], 0.08)
        self.assertLess(result["rmse_m"], 0.05)

    def test_non_overlapping_clouds_rejected(self):
        rng = np.random.default_rng(21)
        tgt = rng.uniform(-3.0, 3.0, size=(500, 3))
        src = tgt + np.array([50.0, 0.0, 0.0])
        result = slc.register_4dof_icp(src, tgt, max_corresp_m=1.2, max_iters=15)

        self.assertEqual(result["inlier_count"], 0)
        self.assertLess(result["fitness"], 0.1)
        self.assertFalse(result["converged"])

    def test_numpy_nearest_neighbour_fallback(self):
        src, tgt, translation, dyaw = make_known_pair(n=500)
        saved_tree = slc.cKDTree
        slc.cKDTree = None
        try:
            result = slc.register_4dof_icp(
                src,
                tgt,
                max_corresp_m=1.2,
                max_iters=15,
                init_dx=float(translation[0]),
                init_dy=float(translation[1]),
                init_dz=float(translation[2]),
                init_dyaw=dyaw,
            )
        finally:
            slc.cKDTree = saved_tree

        self.assertGreater(result["fitness"], 0.8)
        self.assertLess(result["rmse_m"], 0.1)
        self.assertLess(abs(result["dx"] - translation[0]), 0.05)
        self.assertLess(abs(_wrap(result["dyaw"] - dyaw)), 1.0 * DEG)


class TestSubmapLoopDetector(unittest.TestCase):
    def test_end_to_end_detection_with_biased_prior(self):
        base = make_l_corner_cloud()
        true_p = np.array([0.6, -0.4, 0.35])
        true_yaw = 5.0 * DEG
        detector = slc.SubmapLoopDetector(slc.LoopClosureConfig())
        local_j = add_static_pair(detector, base, true_p, true_yaw)

        # Overwrite kf_j with a deliberately biased prior pose.  ICP must
        # recover the true relative edge while the local cloud stays fixed.
        biased_p = true_p + np.array([0.20, -0.15, 0.12])
        biased_yaw = true_yaw + 2.5 * DEG
        detector.add_keyframe_scan(
            140, 30_000_000_000, local_j, biased_p, biased_yaw
        )

        edge = detector.detect_loop(140)
        self.assertIsNotNone(edge)
        assert edge is not None
        self.assertTrue(edge.accepted, edge.reject_reason)
        self.assertEqual(edge.kf_i, 100)
        self.assertEqual(edge.kf_j, 140)
        self.assertEqual(edge.rel_dp_in_i_frame.shape, (3,))
        self.assertLess(
            float(np.linalg.norm(edge.rel_dp_in_i_frame - true_p)), 0.05
        )
        self.assertLess(abs(_wrap(edge.rel_dyaw_rad - true_yaw)) / DEG, 0.5)
        self.assertGreater(edge.fitness, 0.55)
        self.assertLess(edge.rmse_m, 0.35)
        self.assertEqual(edge.reject_reason, "")

    def test_min_index_gap_returns_none(self):
        base = make_l_corner_cloud(n=800)
        detector = slc.SubmapLoopDetector(slc.LoopClosureConfig(min_kf_gap=15))
        detector.add_keyframe_scan(10, 0, base, np.zeros(3), 0.0)
        detector.add_keyframe_scan(
            20,
            30_000_000_000,
            _rot_z(base - np.array([0.6, -0.4, 0.35]), -5.0 * DEG),
            np.array([0.6, -0.4, 0.35]),
            5.0 * DEG,
        )
        self.assertIsNone(detector.detect_loop(20))

    def test_min_time_gap_returns_none(self):
        base = make_l_corner_cloud(n=800)
        detector = slc.SubmapLoopDetector(slc.LoopClosureConfig(min_kf_gap=5))
        detector.add_keyframe_scan(10, 0, base, np.zeros(3), 0.0)
        detector.add_keyframe_scan(
            40,
            10_000_000_000,
            base,
            np.zeros(3),
            0.0,
        )
        self.assertIsNone(detector.detect_loop(40))

    def test_search_radius_and_z_gates_return_none(self):
        base = make_l_corner_cloud(n=800)
        detector = slc.SubmapLoopDetector(
            slc.LoopClosureConfig(min_kf_gap=5, search_radius_xy_m=8.0)
        )
        detector.add_keyframe_scan(10, 0, base, np.zeros(3), 0.0)
        detector.add_keyframe_scan(
            40, 30_000_000_000, base, np.array([20.0, 0.0, 0.0]), 0.0
        )
        self.assertIsNone(detector.detect_loop(40))

        detector_z = slc.SubmapLoopDetector(
            slc.LoopClosureConfig(min_kf_gap=5, max_z_diff_m=1.0)
        )
        detector_z.add_keyframe_scan(10, 0, base, np.zeros(3), 0.0)
        detector_z.add_keyframe_scan(
            40, 30_000_000_000, base, np.array([0.0, 0.0, 5.0]), 0.0
        )
        self.assertIsNone(detector_z.detect_loop(40))

    def test_fieldless_strip_rejected_as_degenerate(self):
        strip = make_flat_strip()
        detector = slc.SubmapLoopDetector(slc.LoopClosureConfig())
        detector.add_keyframe_scan(1, 0, strip, np.zeros(3), 0.0)
        detector.add_keyframe_scan(20, 30_000_000_000, strip, np.zeros(3), 0.0)

        edge = detector.detect_loop(20)
        self.assertIsNotNone(edge)
        assert edge is not None
        self.assertFalse(edge.accepted)
        self.assertEqual(edge.reject_reason, "degenerate_xy_geometry")

    def test_non_overlapping_cloud_rejected(self):
        rng = np.random.default_rng(31)
        cloud_a = rng.uniform(-3.0, 3.0, size=(600, 3))
        cloud_b = cloud_a + np.array([60.0, 0.0, 0.0])
        detector = slc.SubmapLoopDetector(slc.LoopClosureConfig())
        detector.add_keyframe_scan(1, 0, cloud_a, np.zeros(3), 0.0)
        detector.add_keyframe_scan(20, 30_000_000_000, cloud_b, np.zeros(3), 0.0)

        edge = detector.detect_loop(20)
        self.assertIsNotNone(edge)
        assert edge is not None
        self.assertFalse(edge.accepted)
        self.assertEqual(edge.reject_reason, "low_inlier_ratio")

    def test_large_xy_correction_gate(self):
        base = make_l_corner_cloud()
        true_p = np.array([0.6, -0.4, 0.35])
        true_yaw = 5.0 * DEG
        detector = slc.SubmapLoopDetector(
            slc.LoopClosureConfig(max_corr_xy_m=0.05)
        )
        local_j = add_static_pair(detector, base, true_p, true_yaw)
        biased_p = true_p + np.array([0.20, -0.15, 0.0])
        detector.add_keyframe_scan(
            140, 30_000_000_000, local_j, biased_p, true_yaw
        )

        edge = detector.detect_loop(140)
        self.assertIsNotNone(edge)
        assert edge is not None
        self.assertFalse(edge.accepted)
        self.assertEqual(edge.reject_reason, "xy_correction_too_large")

    def test_pose_dict_override_is_used(self):
        base = make_l_corner_cloud()
        true_p = np.array([0.6, -0.4, 0.35])
        true_yaw = 5.0 * DEG
        detector = slc.SubmapLoopDetector(slc.LoopClosureConfig())
        local_j = add_static_pair(detector, base, true_p, true_yaw)
        # Store the correct pose but pass a biased pose dictionary.
        detector.add_keyframe_scan(
            140, 30_000_000_000, local_j, true_p, true_yaw
        )
        poses = {
            100: (np.zeros(3), 0.0),
            140: (true_p + np.array([0.18, 0.12, 0.0]), true_yaw + 2.0 * DEG),
        }

        edge = detector.detect_loop(140, poses)
        self.assertIsNotNone(edge)
        assert edge is not None
        self.assertTrue(edge.accepted, edge.reject_reason)
        self.assertLess(
            float(np.linalg.norm(edge.rel_dp_in_i_frame - true_p)), 0.05
        )
        self.assertLess(abs(_wrap(edge.rel_dyaw_rad - true_yaw)) / DEG, 0.5)

    def test_opposite_heading_forward_fov_revisit_needs_multi_kf_target(self):
        """A forward-only sensor revisiting at 180 deg heading relies on multi-KF target submap."""
        # Build a realistic 4-building city intersection so XY + yaw are well-constrained.
        parts = []
        gx, gy = np.meshgrid(np.arange(-14.0, 16.0, 0.45), np.arange(-8.0, 8.1, 0.45))
        parts.append(np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]))
        for bx0, bx1, by0, by1 in [
            (-10.0, -4.0, 3.5, 8.0),
            (-10.0, -4.0, -8.0, -3.5),
            (1.0, 8.0, 3.5, 8.0),
            (1.0, 8.0, -8.0, -3.5),
        ]:
            for yw in (by0, by1):
                xs, zs = np.meshgrid(np.arange(bx0, bx1 + 0.1, 0.4), np.arange(0.3, 4.5, 0.4))
                parts.append(np.column_stack([xs.ravel(), np.full(xs.size, yw), zs.ravel()]))
            for xw in (bx0, bx1):
                ys, zs = np.meshgrid(np.arange(by0, by1 + 0.1, 0.4), np.arange(0.3, 4.5, 0.4))
                parts.append(np.column_stack([np.full(ys.size, xw), ys.ravel(), zs.ravel()]))
        world_pts = np.vstack(parts)

        def forward_fov_scan(pos: np.ndarray, yaw: float) -> np.ndarray:
            rel = world_pts - pos
            local = _rot_z(rel, -yaw)
            # Simulate a 20-deg forward-tilted sensor that mostly sees x_local in [1.0, 12.0]
            mask = (local[:, 0] >= 1.0) & (local[:, 0] <= 12.0) & (np.abs(local[:, 1]) <= 8.5)
            return local[mask]

        # First pass moving +X (yaw=0): keyframes 100..107 spaced 2.5 m apart from x=-12.5 to x=+5.0.
        # Anchor kf=105 at x=0.0 sees x_world in [1.0, 12.0].
        pass1_poses = {
            100 + k: (np.array([-12.5 + 2.5 * k, 0.0, 3.0]), 0.0)
            for k in range(8)
        }
        # Revisit pass moving -X (yaw=pi) near kf=105 (true x=0.3, y=0.2, z=3.1):
        # forward FOV sees x_world in [-11.7, -0.7], which has ZERO overlap with single-scan kf=105
        # ([1.0, 12.0]), but strong overlap with the multi-KF target submap!
        true_p_j = np.array([0.3, 0.2, 3.1])
        true_yaw_j = math.pi
        scan_j = forward_fov_scan(true_p_j, true_yaw_j)
        drifted_p_j = true_p_j + np.array([0.45, -0.35, 0.20])
        drifted_yaw_j = _wrap(true_yaw_j + 4.0 * DEG)

        # Single-scan target (target_window_kfs=0) cannot match opposite-heading forward FOV
        single_det = slc.SubmapLoopDetector(
            slc.LoopClosureConfig(
                target_window_kfs=0,
                max_candidates=1,
                search_radius_xy_m=10.0,
                min_inlier_ratio=0.45,
                max_inlier_rmse_m=0.35,
            )
        )
        for kfid, (p, y) in pass1_poses.items():
            single_det.add_keyframe_scan(kfid, kfid * 1_000_000_000, forward_fov_scan(p, y), p, y)
        single_det.add_keyframe_scan(160, 200_000_000_000, scan_j, drifted_p_j, drifted_yaw_j)
        single_edge = single_det.detect_loop(160)
        self.assertTrue(single_edge is None or not single_edge.accepted)

        # Multi-KF target (target_window_kfs=3, max_candidates=5) closes the loop accurately!
        multi_det = slc.SubmapLoopDetector(
            slc.LoopClosureConfig(
                target_window_kfs=3,
                max_candidates=5,
                search_radius_xy_m=10.0,
                min_inlier_ratio=0.45,
                max_inlier_rmse_m=0.35,
                max_corr_xy_m=2.5,
                max_corr_yaw_deg=15.0,
            )
        )
        for kfid, (p, y) in pass1_poses.items():
            multi_det.add_keyframe_scan(kfid, kfid * 1_000_000_000, forward_fov_scan(p, y), p, y)
        multi_det.add_keyframe_scan(160, 200_000_000_000, scan_j, drifted_p_j, drifted_yaw_j)
        edge = multi_det.detect_loop(160)
        self.assertIsNotNone(edge)
        assert edge is not None
        self.assertTrue(edge.accepted, edge.reject_reason)
        p_i_true, yaw_i_true = pass1_poses[edge.kf_i]
        expected_dp = _rot_z(true_p_j - p_i_true, -yaw_i_true)
        expected_dyaw = _wrap(true_yaw_j - yaw_i_true)
        self.assertLess(float(np.linalg.norm(edge.rel_dp_in_i_frame - expected_dp)), 0.25)
        self.assertLess(abs(_wrap(edge.rel_dyaw_rad - expected_dyaw)) / DEG, 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)