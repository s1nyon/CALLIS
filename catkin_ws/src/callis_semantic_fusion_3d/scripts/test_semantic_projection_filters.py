"""Unit tests for the NumPy semantic projection filters."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from semantic_projection_filters import (  # noqa: E402
    apply_height_prior_to_votes,
    denoise_isolated_voxel_labels,
    dilated_zbuffer_visibility,
    distance_vote_weight,
    erode_semantic_boundaries,
    estimate_local_ground_z,
)


class TestErodeSemanticBoundaries(unittest.TestCase):
    def test_radius_zero_is_a_copy(self):
        labels = np.array(
            [[1, 1, 2], [1, 2, 2], [3, 3, 3]], dtype=np.uint8
        )
        result = erode_semantic_boundaries(labels, radius_px=0)

        self.assertIsNot(result, labels)
        np.testing.assert_array_equal(result, labels)
        result[0, 0] = 9
        self.assertEqual(labels[0, 0], 1)

    def test_class_transition_is_eroded_with_expected_width(self):
        labels = np.full((7, 8), 1, dtype=np.uint8)
        labels[:, 4:] = 2

        result = erode_semantic_boundaries(labels, radius_px=1)

        expected = labels.copy()
        expected[:, 3:5] = 255
        np.testing.assert_array_equal(result, expected)

        wider = erode_semantic_boundaries(labels, radius_px=2)
        expected_wider = labels.copy()
        expected_wider[:, 2:6] = 255
        np.testing.assert_array_equal(wider, expected_wider)

    def test_uniform_image_is_not_eroded_at_image_edges(self):
        labels = np.full((6, 9), 4, dtype=np.uint8)

        result = erode_semantic_boundaries(labels, radius_px=2)

        np.testing.assert_array_equal(result, labels)

    def test_unknown_and_ignore_pixels_are_never_overwritten(self):
        labels = np.array(
            [
                [0, 1, 1, 1, 255, 2],
                [0, 1, 1, 1, 255, 2],
                [0, 0, 1, 1, 255, 2],
            ],
            dtype=np.uint8,
        )
        result = erode_semantic_boundaries(labels, radius_px=1)

        self.assertTrue(np.all(result[labels == 0] == 0))
        self.assertTrue(np.all(result[labels == 255] == 255))
        self.assertEqual(result.dtype, np.uint8)


class TestDilatedZbufferVisibility(unittest.TestCase):
    def test_dilation_closes_gap_and_blocks_far_background(self):
        height, width = 7, 9
        u = np.array([3, 5, 4], dtype=np.int64)
        v = np.array([3, 3, 3], dtype=np.int64)
        z = np.array([1.0, 1.0, 5.0], dtype=np.float64)

        without_dilation = dilated_zbuffer_visibility(
            u, v, z, height, width, tolerance_m=0.25, dilate_radius_px=0
        )
        with_dilation = dilated_zbuffer_visibility(
            u, v, z, height, width, tolerance_m=0.25, dilate_radius_px=1
        )

        # The background point sits in the one-pixel hole between the two
        # foreground projections; only the dilated buffer hides it.
        self.assertTrue(without_dilation[2])
        self.assertFalse(with_dilation[2])
        self.assertTrue(np.all(with_dilation[:2]))

    def test_points_on_the_same_sloped_surface_remain_visible(self):
        # The second point is 0.2 m behind the first, inside the 0.25 m slack.
        u = np.array([3, 4], dtype=np.int64)
        v = np.array([2, 2], dtype=np.int64)
        z = np.array([2.0, 2.2], dtype=np.float64)

        keep = dilated_zbuffer_visibility(
            u, v, z, 5, 8, tolerance_m=0.25, dilate_radius_px=1
        )

        np.testing.assert_array_equal(keep, np.array([True, True]))

    def test_empty_projection_returns_empty_bool_mask(self):
        keep = dilated_zbuffer_visibility(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            10,
            10,
        )

        self.assertEqual(keep.shape, (0,))
        self.assertEqual(keep.dtype, np.bool_)


class TestDistanceVoteWeight(unittest.TestCase):
    def test_formula_dtype_and_monotonic_decay(self):
        depths = np.array([0.0, 6.0, 12.0, 24.0, 100.0], dtype=np.float32)

        weights = distance_vote_weight(depths, ref_range_m=12.0)

        expected = 1.0 / (1.0 + (depths / 12.0) ** 2)
        self.assertEqual(weights.dtype, np.float32)
        np.testing.assert_allclose(weights, expected, rtol=1e-6)
        self.assertAlmostEqual(float(weights[2]), 0.5, places=6)
        self.assertTrue(np.all(np.diff(weights) < 0.0))

    def test_non_positive_reference_range_is_rejected(self):
        with self.assertRaises(ValueError):
            distance_vote_weight(np.array([1.0]), ref_range_m=0.0)


class TestDenoiseIsolatedVoxelLabels(unittest.TestCase):
    @staticmethod
    def _cube_keys(size=6):
        coords = np.indices((size, size, size), dtype=np.int64)
        return coords.reshape(3, -1).T

    def test_isolated_voxels_flip_but_compact_and_unknown_voxels_do_not(self):
        keys = self._cube_keys()
        labels = np.full(keys.shape[0], 2, dtype=np.uint8)

        def index(x, y, z):
            return int(np.ravel_multi_index((x, y, z), (6, 6, 6)))

        # Isolated class 1 and class 3 singles embedded in class 2.
        labels[index(3, 3, 3)] = 1
        labels[index(0, 5, 0)] = 3
        # A compact 2x2x2 object: every voxel has 7 same-class neighbours.
        for x in (0, 1):
            for y in (0, 1):
                for z in (0, 1):
                    labels[index(x, y, z)] = 4
        # Unknown voxel fully surrounded by known class 2.
        labels[index(5, 5, 5)] = 0

        cleaned, num_flipped = denoise_isolated_voxel_labels(
            keys, labels, min_agree_neighbors=4, max_self_neighbors=1
        )

        self.assertEqual(num_flipped, 2)
        self.assertEqual(cleaned[index(3, 3, 3)], 2)
        self.assertEqual(cleaned[index(0, 5, 0)], 2)
        self.assertEqual(cleaned[index(5, 5, 5)], 0)
        for x in (0, 1):
            for y in (0, 1):
                for z in (0, 1):
                    self.assertEqual(cleaned[index(x, y, z)], 4)
        # No known voxel may become Unknown.
        self.assertTrue(np.all(cleaned[labels != 0] != 0))
        self.assertEqual(cleaned.dtype, np.uint8)

    def test_lone_known_voxel_in_unknown_space_is_not_erased_or_filled(self):
        keys = np.array(
            [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]],
            dtype=np.int64,
        )
        labels = np.array([1, 0, 0, 0], dtype=np.uint8)

        cleaned, num_flipped = denoise_isolated_voxel_labels(keys, labels)

        self.assertEqual(num_flipped, 0)
        np.testing.assert_array_equal(cleaned, labels)

    def test_vote_requires_a_unique_strict_majority(self):
        # Centre class 3 has four class-1 and four class-2 neighbours: a tie
        # must not be resolved arbitrarily.
        keys = []
        labels = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    keys.append((dx, dy, dz))
                    if (dx, dy, dz) == (0, 0, 0):
                        labels.append(3)
                    elif dz == 1:
                        labels.append(1)
                    elif dz == -1:
                        labels.append(2)
                    elif dy == 1:
                        labels.append(1)
                    elif dy == -1:
                        labels.append(2)
                    elif dx == 1:
                        labels.append(1)
                    else:
                        labels.append(2)

        cleaned, num_flipped = denoise_isolated_voxel_labels(
            np.asarray(keys, dtype=np.int64),
            np.asarray(labels, dtype=np.uint8),
        )

        self.assertEqual(num_flipped, 0)
        self.assertEqual(cleaned[13], 3)

    def test_empty_input_is_safe(self):
        cleaned, num_flipped = denoise_isolated_voxel_labels(
            np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.uint8)
        )

        self.assertEqual(cleaned.shape, (0,))
        self.assertEqual(cleaned.dtype, np.uint8)
        self.assertEqual(num_flipped, 0)


class TestEstimateLocalGroundZ(unittest.TestCase):
    def test_empty_input_returns_empty_float64(self):
        ground_z = estimate_local_ground_z(np.empty((0, 3), dtype=np.float64))

        self.assertEqual(ground_z.shape, (0,))
        self.assertEqual(ground_z.dtype, np.float64)

    def test_flat_ground_is_recovered_and_roof_shares_cell_ground(self):
        gx, gy = np.meshgrid(
            np.linspace(1.0, 5.0, 8), np.linspace(1.0, 5.0, 8)
        )
        ground_xyz = np.column_stack(
            [gx.ravel(), gy.ravel(), np.zeros(gx.size)]
        )
        roof_xyz = np.array([[2.0, 2.0, 10.0], [3.0, 3.0, 10.0]])
        xyz = np.vstack([ground_xyz, roof_xyz])

        ground_z = estimate_local_ground_z(xyz, cell_m=10.0)

        self.assertEqual(ground_z.shape, (xyz.shape[0],))
        self.assertEqual(ground_z.dtype, np.float64)
        np.testing.assert_allclose(ground_z, 0.0, atol=1e-9)

    def test_sparse_cell_falls_back_to_global_percentile(self):
        gx, gy = np.meshgrid(
            np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 5)
        )
        dense_xyz = np.column_stack(
            [gx.ravel(), gy.ravel(), np.zeros(gx.size)]
        )
        sparse_xyz = np.array([[25.0, 25.0, 10.0]])
        xyz = np.vstack([dense_xyz, sparse_xyz])

        ground_z = estimate_local_ground_z(
            xyz, cell_m=10.0, percentile=5.0, min_cell_points=20
        )

        self.assertEqual(ground_z.shape, (xyz.shape[0],))
        np.testing.assert_allclose(ground_z[-1], 0.0, atol=1e-9)

    def test_sloped_ground_is_tracked_per_cell(self):
        xs = np.arange(0.5, 40.0, 1.0)
        ys = np.linspace(0.0, 5.0, 20)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        xyz = np.column_stack(
            [xx.ravel(), yy.ravel(), 0.2 * xx.ravel()]
        )

        ground_z = estimate_local_ground_z(xyz, cell_m=10.0)
        h_ag = xyz[:, 2] - ground_z

        self.assertEqual(ground_z.dtype, np.float64)
        # Each 10 m cell holds a 2 m rise; the 5th-percentile ground must stay
        # near the local minimum rather than collapsing to the global one.
        self.assertTrue(np.all(h_ag >= -1e-9))
        self.assertLess(float(np.max(h_ag)), 2.0)


class TestApplyHeightPriorToVotes(unittest.TestCase):
    @staticmethod
    def _flat_scene():
        gx, gy = np.meshgrid(
            np.linspace(1.0, 5.0, 8), np.linspace(1.0, 5.0, 8)
        )
        ground_xyz = np.column_stack(
            [gx.ravel(), gy.ravel(), np.zeros(gx.size)]
        )
        roof_mixed = np.array(
            [[2.0, 2.0, 10.0], [2.5, 2.5, 10.0], [3.0, 3.0, 10.0]]
        )
        roof_vehicle = np.array([[4.0, 4.0, 10.0]])
        xyz = np.vstack([ground_xyz, roof_mixed, roof_vehicle])

        votes = np.zeros((xyz.shape[0], 9), dtype=np.uint32)
        scores = np.zeros((xyz.shape[0], 9), dtype=np.float32)
        votes[:, [1, 2, 5, 7]] = np.array(
            [2, 3, 2, 1], dtype=np.uint32
        )
        scores[:, [1, 2, 5, 7]] = np.array(
            [0.4, 0.9, 0.5, 0.6], dtype=np.float32
        )
        # The last voxel is a pure high-altitude Vehicle vote.
        votes[-1, :] = 0
        scores[-1, :] = 0.0
        votes[-1, 7] = 5
        scores[-1, 7] = 0.95
        return xyz, votes, scores

    def test_empty_input_is_safe_and_copied(self):
        xyz = np.empty((0, 3), dtype=np.float64)
        votes = np.empty((0, 9), dtype=np.uint32)
        scores = np.empty((0, 9), dtype=np.float32)

        filtered_votes, filtered_scores, observations, suppressed = (
            apply_height_prior_to_votes(
                xyz, votes, scores, class_ids=np.arange(9)
            )
        )

        self.assertEqual(filtered_votes.shape, (0, 9))
        self.assertEqual(filtered_scores.shape, (0, 9))
        self.assertEqual(observations.shape, (0,))
        self.assertEqual(observations.dtype, np.uint32)
        self.assertEqual(suppressed, 0)
        self.assertIsNot(filtered_votes, votes)
        self.assertIsNot(filtered_scores, scores)

    def test_roof_ground_and_vehicle_votes_are_zeroed_building_is_kept(self):
        xyz, votes, scores = self._flat_scene()
        class_ids = np.arange(9)

        filtered_votes, filtered_scores, observations, suppressed = (
            apply_height_prior_to_votes(xyz, votes, scores, class_ids)
        )

        # Ground-level voxels keep every vote.
        np.testing.assert_array_equal(
            filtered_votes[:-4], votes[:-4]
        )
        # The three roof voxels keep only Building (2); Road (1), Sidewalk (5)
        # and Vehicle (7) are cleared.
        for row in range(-4, -1):
            self.assertEqual(filtered_votes[row, 1], 0)
            self.assertEqual(filtered_votes[row, 5], 0)
            self.assertEqual(filtered_votes[row, 7], 0)
            self.assertEqual(filtered_votes[row, 2], 3)
            self.assertEqual(filtered_scores[row, 2], scores[row, 2])
            self.assertEqual(observations[row], 3)

        # A pure high-altitude Vehicle voxel becomes an Unknown observation.
        self.assertTrue(np.all(filtered_votes[-1] == 0))
        self.assertTrue(np.all(filtered_scores[-1] == 0.0))
        self.assertEqual(observations[-1], 0)

        # 3 roof voxels x 3 rejected classes + 1 pure Vehicle entry.
        self.assertEqual(suppressed, 10)
        self.assertEqual(observations.dtype, np.uint32)

    def test_sloped_road_survives_relative_ground_check(self):
        xs = np.arange(0.5, 40.0, 1.0)
        ys = np.linspace(0.0, 5.0, 20)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        xyz = np.column_stack(
            [xx.ravel(), yy.ravel(), 0.2 * xx.ravel()]
        )
        # One vehicle floating 6 m above the slope must still be removed.
        xyz = np.vstack([xyz, [[35.0, 2.0, 0.2 * 35.0 + 6.0]]])

        votes = np.zeros((xyz.shape[0], 9), dtype=np.uint32)
        scores = np.zeros((xyz.shape[0], 9), dtype=np.float32)
        votes[:-1, 1] = 2
        votes[:-1, 5] = 1
        scores[:-1, 1] = 0.8
        scores[:-1, 5] = 0.7
        votes[-1, 7] = 4
        scores[-1, 7] = 0.9

        filtered_votes, _, observations, suppressed = (
            apply_height_prior_to_votes(xyz, votes, scores, np.arange(9))
        )

        # Road and Sidewalk points follow the slope, so none are suppressed.
        self.assertTrue(np.all(filtered_votes[:-1, 1] == 2))
        self.assertTrue(np.all(filtered_votes[:-1, 5] == 1))
        self.assertTrue(np.all(observations[:-1] == 3))
        # Only the floating vehicle entry is rejected.
        self.assertEqual(suppressed, 1)
        self.assertEqual(observations[-1], 0)

    def test_caller_arrays_are_not_modified_in_place(self):
        xyz, votes, scores = self._flat_scene()
        xyz_before = xyz.copy()
        votes_before = votes.copy()
        scores_before = scores.copy()

        filtered_votes, filtered_scores, _, _ = (
            apply_height_prior_to_votes(
                xyz, votes, scores, np.arange(9)
            )
        )

        np.testing.assert_array_equal(xyz, xyz_before)
        np.testing.assert_array_equal(votes, votes_before)
        np.testing.assert_array_equal(scores, scores_before)
        self.assertFalse(np.shares_memory(filtered_votes, votes))
        self.assertFalse(np.shares_memory(filtered_scores, scores))

        filtered_votes[:] = 0
        np.testing.assert_array_equal(votes, votes_before)

    def test_unknown_column_is_never_filled(self):
        xyz, votes, scores = self._flat_scene()
        class_ids = np.arange(9)

        filtered_votes, _, _, _ = apply_height_prior_to_votes(
            xyz, votes, scores, class_ids
        )

        # Unknown (0) had no votes before and must still have none after.
        self.assertTrue(np.all(filtered_votes[:, 0] == 0))
        # Non-ground, non-vehicle classes are untouched everywhere.
        np.testing.assert_array_equal(filtered_votes[:, 2], votes[:, 2])
        np.testing.assert_array_equal(filtered_votes[:, 3], votes[:, 3])
        np.testing.assert_array_equal(filtered_votes[:, 8], votes[:, 8])


class TestCleanGeometryAndSemanticSmoothing(unittest.TestCase):
    def test_isolated_stray_voxels_removed_while_surface_and_multihit_kept(self):
        from semantic_projection_filters import filter_isolated_geometry_voxels

        # 3x3 continuous surface patch (9 voxels, 1 hit each) + 1 isolated 1-hit stray
        # + 1 isolated 3-hit voxel (multi-hit must never be dropped)
        patch = np.array([[x, y, 0] for x in range(3) for y in range(3)], dtype=np.int64)
        stray = np.array([[40, 40, -15]], dtype=np.int64)
        multi = np.array([[80, 80, 10]], dtype=np.int64)
        keys = np.vstack([patch, stray, multi])
        counts = np.array([1] * len(patch) + [1, 3], dtype=np.uint32)

        keep, removed = filter_isolated_geometry_voxels(
            keys, counts, min_neighbors=3, max_point_count_to_filter=1, coarse_scale=2
        )
        self.assertEqual(removed, 1)
        self.assertTrue(np.all(keep[: len(patch)]))
        self.assertFalse(keep[len(patch)])
        self.assertTrue(keep[len(patch) + 1])

    def test_smooth_semantic_labels_cleans_low_conf_speckle_and_preserves_unknown(self):
        from semantic_projection_filters import smooth_semantic_voxel_labels

        # 3x3x1 Building patch with 1 low-confidence Vehicle mislabel at center
        # plus 1 Unknown neighbor that must remain Unknown.
        keys = np.array(
            [[x, y, 0] for x in range(3) for y in range(3)] + [[3, 1, 0]],
            dtype=np.int64,
        )
        labels = np.array([2, 2, 2, 2, 7, 2, 2, 2, 2, 0], dtype=np.uint8)
        obs = np.array([5, 5, 5, 5, 1, 5, 5, 5, 5, 0], dtype=np.uint32)
        conf = np.array([0.9, 0.9, 0.9, 0.9, 0.55, 0.9, 0.9, 0.9, 0.9, 0.0], dtype=np.float32)

        cleaned, n_changed = smooth_semantic_voxel_labels(
            keys, labels, observations=obs, confidence=conf, passes=2
        )
        self.assertEqual(n_changed, 1)
        self.assertEqual(int(cleaned[4]), 2)
        self.assertEqual(int(cleaned[-1]), 0)

    def test_motion_write_gate_blocks_fast_turn_and_steep_tilt(self):
        from live_semantic_fusion import check_motion_write_gate

        q_level = np.array([0.0, 0.0, 0.0, 1.0])
        # 25 deg roll tilt -> blocked when limit is 18 deg
        half_rad = np.deg2rad(25.0) * 0.5
        q_tilted = np.array([np.sin(half_rad), 0.0, 0.0, np.cos(half_rad)])
        ok, reason = check_motion_write_gate(
            0, q_level, 100_000_000, q_tilted, max_angular_vel_rad_s=0.75, max_tilt_deg=18.0
        )
        self.assertFalse(ok)
        self.assertIn("tilt=", reason)

        # Level yaw spin of 0.2 rad in 0.1 s = 2.0 rad/s -> blocked when limit is 0.75
        q_yaw = np.array([0.0, 0.0, np.sin(0.1), np.cos(0.1)])
        ok2, reason2 = check_motion_write_gate(
            0, q_level, 100_000_000, q_yaw, max_angular_vel_rad_s=0.75, max_tilt_deg=18.0
        )
        self.assertFalse(ok2)
        self.assertIn("omega=", reason2)

        # Gentle 0.02 rad in 0.1 s = 0.2 rad/s, level -> allowed
        q_calm = np.array([0.0, 0.0, np.sin(0.01), np.cos(0.01)])
        ok3, _ = check_motion_write_gate(
            0, q_level, 100_000_000, q_calm, max_angular_vel_rad_s=0.75, max_tilt_deg=18.0
        )
        self.assertTrue(ok3)

    def test_underground_filter_drops_drift_arc_and_keeps_ground(self):
        from semantic_projection_filters import filter_underground_voxels

        # 200 flat ground points at z=0.0 + 10 underground drift points at z=-1.8
        rng = np.random.default_rng(7)
        ground = np.column_stack([rng.uniform(0, 20, 200), rng.uniform(0, 20, 200), np.zeros(200)])
        drift = np.column_stack([rng.uniform(-30, -25, 10), rng.uniform(-30, -25, 10), np.full(10, -1.8)])
        pts = np.vstack([ground, drift])
        keep, removed = filter_underground_voxels(pts, max_below_ground_m=0.55)
        self.assertEqual(removed, 10)
        self.assertTrue(np.all(keep[:200]))
        self.assertFalse(np.any(keep[200:]))

        # Tall-building cell (95% roof/facade at z=6..12m + 5% ground at z=0.0m)
        # must NOT lift local ground reference into mid-air and clip real ground!
        bldg_wall = np.column_stack([rng.uniform(40, 48, 190), rng.uniform(0, 8, 190), rng.uniform(6.0, 12.0, 190)])
        bldg_base = np.column_stack([rng.uniform(40, 48, 10), rng.uniform(0, 8, 10), np.zeros(10)])
        pts2 = np.vstack([ground, bldg_wall, bldg_base, drift])
        keep2, removed2 = filter_underground_voxels(pts2, max_below_ground_m=0.55)
        self.assertEqual(removed2, 10)
        self.assertTrue(np.all(keep2[:400]))
        self.assertFalse(np.any(keep2[400:]))

    def test_height_prior_clamps_underground_ghost_tile_to_global_floor(self):
        # Regression test for P0: a localized underground ghost sheet (z=-3.24 m,
        # <2.5% of map, >10% of one 16m tile) must NOT drag that tile's local
        # ground down and flip flat z=-0.20 m Road voxels into Building.
        rng = np.random.default_rng(42)
        bg_road = np.column_stack([
            rng.uniform(-40.0, 40.0, 900),
            rng.uniform(-40.0, 20.0, 900),
            np.full(900, -0.20),
        ])
        tile_road = np.column_stack([
            rng.uniform(0.0, 12.0, 100),
            rng.uniform(36.0, 44.0, 100),
            np.full(100, -0.20),
        ])
        tile_ghost = np.column_stack([
            rng.uniform(2.0, 10.0, 25),
            rng.uniform(38.0, 42.0, 25),
            np.full(25, -3.24),
        ])
        xyz = np.vstack([bg_road, tile_road, tile_ghost])
        n = len(xyz)
        class_ids = np.arange(9, dtype=np.int32)
        votes = np.zeros((n, 9), dtype=np.uint32)
        scores = np.zeros((n, 9), dtype=np.float32)
        votes[:, 1] = 10  # Road
        scores[:, 1] = 9.0

        filtered_votes, _, _, suppressed = apply_height_prior_to_votes(
            xyz,
            votes,
            scores,
            class_ids,
            ground_max_h_m=1.8,
            cell_m=16.0,
        )
        # Road votes on the affected tile (indices 900..999) must stay intact (no Building flip)
        self.assertTrue(np.all(filtered_votes[900:1000, 1] == 10))
        self.assertEqual(int(filtered_votes[900:1000, 2].sum()), 0)
        self.assertEqual(int(suppressed), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)