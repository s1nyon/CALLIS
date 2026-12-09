#!/usr/bin/env python3
"""Unit tests for the ROS-free UGV cooperative semantic layer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ugv_coop_layer as layer


def make_palette() -> np.ndarray:
    palette = np.empty((256, 3), dtype=np.uint8)
    palette[:] = [100, 116, 139]
    palette[0] = [100, 116, 139]
    palette[1] = [220, 40, 40]
    palette[2] = [40, 180, 80]
    palette[3] = [40, 80, 220]
    return palette


def empty_uav(num_classes: int) -> dict:
    return {
        "xyz": np.empty((0, 3), dtype=np.float64),
        "voxel_keys": np.empty((0, 3), dtype=np.int64),
        "counts": np.empty(0, dtype=np.uint32),
        "scores": np.empty((0, num_classes), dtype=np.float32),
        "votes": np.empty((0, num_classes), dtype=np.uint16),
        "observations": np.empty(0, dtype=np.uint32),
        "labels": np.empty(0, dtype=np.uint8),
        "confidence": np.empty(0, dtype=np.float32),
        "colors": np.empty((0, 3), dtype=np.uint8),
    }


def quat_from_yaw(yaw: float) -> np.ndarray:
    half = 0.5 * float(yaw)
    return np.asarray([0.0, 0.0, np.sin(half), np.cos(half)], dtype=np.float64)


def yaw_matrix(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def row_for_key(snapshot: dict, key) -> int:
    keys = np.asarray(snapshot["voxel_keys"])
    rows = np.flatnonzero((keys == np.asarray(key, dtype=np.int64)).all(axis=1))
    return int(rows[0]) if len(rows) else -1


def single_point_scan(x: float, y: float, z: float) -> np.ndarray:
    return np.asarray([[x, y, z]], dtype=np.float64)


class TestVoxelGeometryAndPacking(unittest.TestCase):
    def test_centroid_averaging_and_key_packing(self) -> None:
        store = layer.UgvCoopVoxelStore(
            voxel_m=1.0,
            num_classes=3,
            class_ids=[1, 2, 3],
            max_voxels=100,
        )

        touched, new = store.add_scan(
            np.asarray([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]], dtype=np.float64)
        )
        self.assertEqual((touched, new), (1, 1))
        self.assertEqual(store.size, 1)
        np.testing.assert_allclose(store._xyz[0], [0.5, 0.5, 0.5])
        self.assertEqual(int(store._counts[0]), 2)
        np.testing.assert_array_equal(store._keys[0], [0, 0, 0])

        expected_packed = (
            ((0 + (1 << 20)) << 42)
            | ((0 + (1 << 20)) << 21)
            | (0 + (1 << 20))
        )
        self.assertEqual(store._index[expected_packed], 0)
        self.assertEqual(layer._pack_voxel_keys(store._keys[:1]), [expected_packed])
        np.testing.assert_array_equal(
            layer.pack_voxel_keys(np.asarray([[0, 0, 0]], dtype=np.int64)),
            [expected_packed],
        )

        # Same voxel: running centroid uses the previous count and the new
        # point count, so two zero points move 0.5 -> 0.25.
        touched, new = store.add_scan(
            np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        )
        self.assertEqual((touched, new), (1, 0))
        np.testing.assert_allclose(store._xyz[0], [0.25, 0.25, 0.25])
        self.assertEqual(int(store._counts[0]), 4)

        # Negative indices use the same offset, and the row index is packed.
        touched, new = store.add_scan(
            np.asarray([[-0.2, -0.2, -0.2]], dtype=np.float64)
        )
        self.assertEqual((touched, new), (1, 1))
        self.assertEqual(store.size, 2)
        np.testing.assert_array_equal(store._keys[1], [-1, -1, -1])
        negative_packed = (
            ((-1 + (1 << 20)) << 42)
            | ((-1 + (1 << 20)) << 21)
            | (-1 + (1 << 20))
        )
        self.assertEqual(store._index[negative_packed], 1)
        np.testing.assert_array_equal(
            layer.unpack_voxel_keys(np.asarray([negative_packed], dtype=np.int64)),
            [[-1, -1, -1]],
        )

        self.assertEqual(store.scan_count, 3)
        self.assertEqual(store.total_points_ingested, 5)

    def test_growth_cap_and_snapshot_are_stable(self) -> None:
        store = layer.UgvCoopVoxelStore(
            voxel_m=1.0,
            num_classes=2,
            class_ids=[1, 2],
            max_voxels=2,
        )
        touched, new = store.add_scan(
            np.asarray(
                [[0.1, 0.1, 0.1], [1.1, 0.1, 0.1], [2.1, 0.1, 0.1]],
                dtype=np.float64,
            )
        )
        self.assertEqual((touched, new), (2, 2))
        self.assertEqual(store.size, 2)

        touched, new = store.add_scan(
            np.asarray([[0.2, 0.2, 0.2], [3.2, 0.2, 0.2]], dtype=np.float64)
        )
        self.assertEqual((touched, new), (1, 0))
        self.assertEqual(store.size, 2)

        snapshot = store.snapshot()
        snapshot_xyz = snapshot["xyz"].copy()
        snapshot_counts = snapshot["counts"].copy()
        store.add_scan(np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64))
        np.testing.assert_array_equal(snapshot["xyz"], snapshot_xyz)
        np.testing.assert_array_equal(snapshot["counts"], snapshot_counts)


class TestUgvSemanticVotes(unittest.TestCase):
    def test_semantic_only_vote_survives_uav_merge_and_prunes(self) -> None:
        palette = make_palette()
        store = layer.UgvCoopVoxelStore(
            voxel_m=1.0,
            num_classes=3,
            class_ids=[1, 2, 3],
            source_weight=0.75,
        )
        fallback = np.asarray([[5.2, 5.2, 5.2]], dtype=np.float64)
        result = store.add_semantic_votes(
            np.asarray([[5, 5, 5]], dtype=np.int64),
            [1],
            [0.9],
            xyz_fallback=fallback,
        )
        self.assertEqual(result["created_voxels"], 1)
        self.assertEqual(int(store._counts[0]), 0)
        self.assertEqual(int(store._observations[0]), 1)
        self.assertEqual(int(store._votes[0, 1]), 1)
        # Default does not apply source_weight because callers usually do.
        self.assertAlmostEqual(float(store._scores[0, 1]), 0.9, places=6)

        uav = {
            "xyz": np.asarray([[5.0, 5.0, 5.0]], dtype=np.float64),
            "voxel_keys": np.asarray([[5, 5, 5]], dtype=np.int64),
            "counts": np.asarray([4], dtype=np.uint32),
            "scores": np.asarray([[0.2, 0.0, 0.0]], dtype=np.float32),
            "votes": np.asarray([[1, 0, 0]], dtype=np.uint16),
            "observations": np.asarray([1], dtype=np.uint32),
            "labels": np.asarray([1], dtype=np.uint8),
            "confidence": np.asarray([0.2], dtype=np.float32),
            "colors": palette[np.asarray([1], dtype=np.uint8)],
        }
        merged = layer.merge_with_uav_arrays(
            uav,
            store.snapshot(),
            palette,
            [1, 2, 3],
            min_views=2,
            single_view_min_confidence=0.75,
        )

        self.assertEqual(merged["both_voxels"], 1)
        self.assertEqual(merged["uav_only_voxels"], 0)
        self.assertEqual(merged["ugv_only_voxels"], 0)
        self.assertEqual(int(merged["source_mask"][0]), layer.SOURCE_BOTH)
        # count == 0 ghost contributes semantics only, not geometry.
        np.testing.assert_allclose(merged["xyz"][0], [5.0, 5.0, 5.0])
        self.assertEqual(int(merged["counts"][0]), 4)
        self.assertEqual(int(merged["observations"][0]), 2)
        np.testing.assert_allclose(merged["scores"][0], [0.2, 0.9, 0.0], atol=1e-6)
        np.testing.assert_array_equal(merged["votes"][0], [1, 1, 0])
        self.assertEqual(int(merged["labels"][0]), 2)
        self.assertAlmostEqual(float(merged["confidence"][0]), 0.9, places=6)
        np.testing.assert_array_equal(merged["colors"][0], palette[2])

        # If UAV GNSS reassembly no longer contains that voxel, the count==0
        # semantic-only ghost must be dropped rather than resurrected.
        pruned = layer.merge_with_uav_arrays(
            empty_uav(3),
            store.snapshot(),
            palette,
            [1, 2, 3],
            min_views=2,
            single_view_min_confidence=0.75,
        )
        self.assertEqual(len(pruned["xyz"]), 0)
        self.assertEqual(pruned["ugv_only_voxels"], 0)
        self.assertEqual(pruned["both_voxels"], 0)

    def test_source_weight_and_missing_fallback(self) -> None:
        store = layer.UgvCoopVoxelStore(
            voxel_m=1.0,
            num_classes=2,
            class_ids=[1, 2],
            source_weight=0.5,
        )
        result = store.add_semantic_votes(
            np.asarray([[1, 1, 1]], dtype=np.int64),
            [0],
            [0.8],
            xyz_fallback=np.asarray([[1.1, 1.1, 1.1]], dtype=np.float64),
            apply_source_weight=True,
        )
        self.assertEqual(result["applied_evidence"], 1)
        self.assertAlmostEqual(float(store._scores[0, 0]), 0.4, places=6)

        skipped = store.add_semantic_votes(
            np.asarray([[9, 9, 9]], dtype=np.int64),
            [1],
            [0.7],
        )
        self.assertEqual(skipped["created_voxels"], 0)
        self.assertEqual(skipped["skipped_evidence"], 1)


class TestAirGroundMerge(unittest.TestCase):
    def test_full_merge_weighted_centroid_and_semantic_flip(self) -> None:
        palette = make_palette()
        store = layer.UgvCoopVoxelStore(
            voxel_m=1.0,
            num_classes=3,
            class_ids=[1, 2, 3],
            source_weight=0.75,
        )

        # UGV geometry for the overlapping voxel, centroid (0.8, 0.8, 0.8).
        store.add_scan(
            np.asarray(
                [[0.8, 0.8, 0.8], [0.8, 0.8, 0.8]], dtype=np.float64
            )
        )
        # UGV-only blind-spot voxel, centroid (4.25, 0.25, 0.25).
        store.add_scan(
            np.asarray(
                [[4.25, 0.25, 0.25], [4.25, 0.25, 0.25]], dtype=np.float64
            )
        )
        # Ground near-range votes: class 2 on the overlap, class 3 on the
        # blind spot.  apply_source_weight is False, so scores stay as passed.
        store.add_semantic_votes(
            np.asarray([[0, 0, 0], [4, 0, 0]], dtype=np.int64),
            [1, 2],
            [0.9, 1.0],
            xyz_fallback=np.asarray(
                [[0.8, 0.8, 0.8], [4.25, 0.25, 0.25]], dtype=np.float64
            ),
        )

        uav = {
            "xyz": np.asarray(
                [[0.2, 0.2, 0.2], [10.1, 0.1, 0.1]], dtype=np.float64
            ),
            "voxel_keys": np.asarray([[0, 0, 0], [10, 0, 0]], dtype=np.int64),
            "counts": np.asarray([2, 3], dtype=np.uint32),
            "scores": np.asarray(
                [[0.6, 0.0, 0.0], [1.8, 0.1, 0.0]], dtype=np.float32
            ),
            "votes": np.asarray([[1, 0, 0], [2, 1, 0]], dtype=np.uint16),
            "observations": np.asarray([1, 2], dtype=np.uint32),
            "labels": np.asarray([0, 1], dtype=np.uint8),
            "confidence": np.asarray([0.6, 0.9], dtype=np.float32),
            "colors": np.asarray(
                [palette[0], palette[1]], dtype=np.uint8
            ),
        }

        merged = layer.merge_with_uav_arrays(
            uav,
            store.snapshot(),
            palette,
            [1, 2, 3],
            min_views=1,
            single_view_min_confidence=0.75,
        )

        self.assertEqual(len(merged["xyz"]), 3)
        self.assertEqual(merged["uav_only_voxels"], 1)
        self.assertEqual(merged["both_voxels"], 1)
        self.assertEqual(merged["ugv_only_voxels"], 1)
        np.testing.assert_array_equal(
            merged["source_mask"],
            [layer.SOURCE_BOTH, layer.SOURCE_UAV, layer.SOURCE_UGV],
        )

        # Overlap: weighted geometry (2*0.2 + 2*0.8) / 4 == 0.5.
        np.testing.assert_allclose(merged["xyz"][0], [0.5, 0.5, 0.5])
        self.assertEqual(int(merged["counts"][0]), 4)
        self.assertEqual(int(merged["observations"][0]), 2)
        np.testing.assert_allclose(merged["scores"][0], [0.6, 0.9, 0.0], atol=1e-6)
        np.testing.assert_array_equal(merged["votes"][0], [1, 1, 0])
        # The uncertain UAV class-1 vote is flipped by the strong ground vote.
        self.assertEqual(int(merged["labels"][0]), 2)
        self.assertAlmostEqual(float(merged["confidence"][0]), 0.9, places=6)
        np.testing.assert_array_equal(merged["colors"][0], palette[2])

        # UAV-only row is preserved exactly.
        np.testing.assert_allclose(merged["xyz"][1], [10.1, 0.1, 0.1])
        self.assertEqual(int(merged["counts"][1]), 3)
        self.assertEqual(int(merged["labels"][1]), 1)
        self.assertAlmostEqual(float(merged["confidence"][1]), 0.9, places=6)
        np.testing.assert_array_equal(merged["colors"][1], palette[1])

        # UGV-only blind-spot row is appended with its own geometry and vote.
        np.testing.assert_allclose(merged["xyz"][2], [4.25, 0.25, 0.25])
        self.assertEqual(int(merged["counts"][2]), 2)
        np.testing.assert_allclose(merged["scores"][2], [0.0, 0.0, 1.0], atol=1e-6)
        np.testing.assert_array_equal(merged["votes"][2], [0, 0, 1])
        self.assertEqual(int(merged["labels"][2]), 3)
        self.assertAlmostEqual(float(merged["confidence"][2]), 1.0, places=6)
        np.testing.assert_array_equal(merged["colors"][2], palette[3])


class TestSourceVisualisationAndStats(unittest.TestCase):
    def test_source_mask_colors_and_constants(self) -> None:
        self.assertEqual(layer.SOURCE_UAV | layer.SOURCE_UGV, layer.SOURCE_BOTH)

        masks = np.asarray([0, 1, 2, 3, 4, 255], dtype=np.uint8)
        rgb = layer.source_mask_to_rgb(masks)
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(rgb.shape, (6, 3))
        np.testing.assert_array_equal(
            rgb,
            [
                [100, 116, 139],
                [56, 189, 248],
                [251, 146, 60],
                [52, 211, 153],
                [100, 116, 139],
                [100, 116, 139],
            ],
        )
        np.testing.assert_array_equal(
            layer.source_mask_to_rgb(2), [251, 146, 60]
        )

    def test_compute_source_stats_low_altitude_metrics(self) -> None:
        source_mask = np.asarray([1, 2, 3, 0, 1, 2, 1], dtype=np.uint8)
        xyz = np.asarray(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 2.5],
                [2.0, 0.0, 2.0],
                [3.0, 0.0, 3.0],
                [4.0, 0.0, 0.0],
                [5.0, 0.0, 2.4],
                [6.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        labels = np.asarray([1, 2, 3, 0, 0, 0, 255], dtype=np.uint8)

        stats = layer.compute_source_stats(source_mask, xyz, labels, 2.5)
        self.assertEqual(stats["total_voxels"], 7)
        self.assertEqual(stats["uav_only_voxels"], 3)
        self.assertEqual(stats["ugv_only_voxels"], 2)
        self.assertEqual(stats["both_voxels"], 1)
        self.assertEqual(stats["low_alt_total_voxels"], 6)
        self.assertEqual(stats["low_alt_ugv_only_voxels"], 2)
        self.assertEqual(stats["low_alt_both_voxels"], 1)
        self.assertAlmostEqual(stats["low_alt_labeled_ratio"], 3.0 / 6.0)
        self.assertAlmostEqual(
            stats["low_alt_uav_only_labeled_ratio"], 1.0 / 3.0
        )

        empty = layer.compute_source_stats(
            np.empty(0, dtype=np.uint8),
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.uint8),
        )
        self.assertEqual(empty["total_voxels"], 0)
        self.assertEqual(empty["low_alt_labeled_ratio"], 0.0)
        self.assertEqual(empty["low_alt_uav_only_labeled_ratio"], 0.0)


class TestAnchorRealignment(unittest.TestCase):
    def test_realigns_geometry_and_semantics_to_shifted_uav_keyframes(self) -> None:
        voxel_m = 0.1
        store = layer.UgvCoopVoxelStore(
            voxel_m=voxel_m,
            num_classes=3,
            class_ids=[1, 2, 3],
            max_voxels=1000,
        )
        stamp1 = 1_000_000_000
        stamp2 = 2_000_000_000
        anchor1 = (
            stamp1,
            np.zeros(3, dtype=np.float64),
            np.asarray([0.0, 0.0, 0.0, 1.0]),
        )
        anchor2 = (
            stamp2,
            np.asarray([2.0, 0.0, 0.0]),
            np.asarray([0.0, 0.0, 0.0, 1.0]),
        )
        p1 = np.asarray([0.52, 0.02, 0.02])
        p2 = np.asarray([2.52, 0.02, 0.02])
        q2 = np.asarray([2.05, 0.35, 0.22])

        store.add_scan(p1.reshape(1, 3), anchor_pose=anchor1)
        store.add_scan(p2.reshape(1, 3), anchor_pose=anchor2)
        store.add_semantic_votes(
            np.floor(p1 / voxel_m).astype(np.int64).reshape(1, 3),
            [1],
            [0.9],
            xyz_fallback=p1.reshape(1, 3),
            anchor_pose=anchor1,
        )
        # Semantic-only vote: no UGV geometry at this location.
        store.add_semantic_votes(
            np.floor(q2 / voxel_m).astype(np.int64).reshape(1, 3),
            [2],
            [0.7],
            xyz_fallback=q2.reshape(1, 3),
            anchor_pose=anchor2,
        )

        snapshot = store.snapshot()
        self.assertEqual(len(snapshot["keyframes"]), 2)
        self.assertEqual(len(snapshot["sem_keyframes"]), 2)

        delta = np.asarray([0.35, -0.20, 0.15])
        yaw = 0.05
        rotation = yaw_matrix(yaw)
        quat = quat_from_yaw(yaw)
        anchor2_pos = np.asarray([2.0, 0.0, 0.0])
        opt_stamps = np.asarray([stamp1, stamp2], dtype=np.int64)
        opt_positions = np.asarray([delta, anchor2_pos + delta])
        opt_quats = np.asarray([quat, quat])

        aligned = layer.align_ugv_snapshot_to_uav_keyframes(
            snapshot,
            opt_stamps,
            opt_positions,
            opt_quats,
            voxel_m,
            3,
        )

        expected_p1 = rotation @ p1 + delta
        expected_p2 = (
            rotation @ (p2 - anchor2_pos) + anchor2_pos + delta
        )
        expected_q2 = (
            rotation @ (q2 - anchor2_pos) + anchor2_pos + delta
        )

        for expected, expected_count in (
            (expected_p1, 1),
            (expected_p2, 1),
        ):
            key = np.floor(expected / voxel_m).astype(np.int64)
            row = row_for_key(aligned, key)
            self.assertGreaterEqual(row, 0)
            np.testing.assert_allclose(
                aligned["xyz"][row], expected, atol=1e-4
            )
            self.assertEqual(int(aligned["counts"][row]), expected_count)

        row_p1 = row_for_key(
            aligned, np.floor(expected_p1 / voxel_m).astype(np.int64)
        )
        np.testing.assert_allclose(
            aligned["scores"][row_p1], [0.0, 0.9, 0.0], atol=1e-6
        )
        np.testing.assert_array_equal(aligned["votes"][row_p1], [0, 1, 0])
        self.assertEqual(int(aligned["observations"][row_p1]), 1)

        row_q2 = row_for_key(
            aligned, np.floor(expected_q2 / voxel_m).astype(np.int64)
        )
        self.assertGreaterEqual(row_q2, 0)
        # A semantic-only UAV voxel keeps count == 0 after re-projection.
        self.assertEqual(int(aligned["counts"][row_q2]), 0)
        np.testing.assert_allclose(
            aligned["xyz"][row_q2], expected_q2, atol=1e-4
        )
        np.testing.assert_allclose(
            aligned["scores"][row_q2], [0.0, 0.0, 0.7], atol=1e-6
        )
        np.testing.assert_array_equal(aligned["votes"][row_q2], [0, 0, 1])

        # The pre-reassembly voxel keys must no longer be present.
        self.assertEqual(
            row_for_key(
                aligned, np.floor(p1 / voxel_m).astype(np.int64)
            ),
            -1,
        )
        self.assertEqual(
            row_for_key(
                aligned, np.floor(q2 / voxel_m).astype(np.int64)
            ),
            -1,
        )
        # Alignment returns a clean standard snapshot, not the keyframe lists.
        self.assertEqual(
            set(aligned),
            {
                "xyz",
                "voxel_keys",
                "counts",
                "scores",
                "votes",
                "observations",
            },
        )

    def test_without_keyframes_snapshot_is_returned_unchanged(self) -> None:
        store = layer.UgvCoopVoxelStore(
            voxel_m=1.0, num_classes=2, class_ids=[1, 2]
        )
        store.add_scan(single_point_scan(0.1, 0.1, 0.1))
        snapshot = store.snapshot()
        aligned = layer.align_ugv_snapshot_to_uav_keyframes(
            snapshot,
            np.asarray([1_000_000_000], dtype=np.int64),
            np.zeros((1, 3), dtype=np.float64),
            np.asarray([[0.0, 0.0, 0.0, 1.0]]),
            1.0,
            2,
        )
        self.assertIs(aligned, snapshot)


class TestAntiDoubleLayerMerge(unittest.TestCase):
    def test_vertical_suppression_transfers_votes_to_uav_road(self) -> None:
        palette = make_palette()
        store = layer.UgvCoopVoxelStore(
            voxel_m=1.0, num_classes=3, class_ids=[1, 2, 3]
        )
        # Two UGV road ghosts 1 and 2 voxels below the UAV road surface.
        store.add_scan(single_point_scan(1.5, 0.5, -0.5))
        store.add_scan(single_point_scan(2.5, 0.5, -1.5))
        # A true blind spot far away from any UAV geometry (two hits).
        store.add_scan(
            np.asarray(
                [[10.5, 10.5, 0.5], [10.5, 10.5, 0.5]], dtype=np.float64
            )
        )
        store.add_semantic_votes(
            np.asarray([[1, 0, -1], [2, 0, -2], [10, 10, 0]], dtype=np.int64),
            [1, 1, 2],
            [0.95, 0.9, 1.0],
            xyz_fallback=np.asarray(
                [
                    [1.5, 0.5, -0.5],
                    [2.5, 0.5, -1.5],
                    [10.5, 10.5, 0.5],
                ],
                dtype=np.float64,
            ),
        )

        uav = {
            "xyz": np.asarray(
                [
                    [0.5, 0.5, 0.5],
                    [1.5, 0.5, 0.5],
                    [2.5, 0.5, 0.5],
                    [3.5, 0.5, 0.5],
                ],
                dtype=np.float64,
            ),
            "voxel_keys": np.asarray(
                [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
                dtype=np.int64,
            ),
            "counts": np.asarray([4, 4, 4, 4], dtype=np.uint32),
            "scores": np.asarray(
                [[0.8, 0.0, 0.0]] * 4, dtype=np.float32
            ),
            "votes": np.asarray([[2, 0, 0]] * 4, dtype=np.uint16),
            "observations": np.asarray([2, 2, 2, 2], dtype=np.uint32),
            "labels": np.asarray([1, 1, 1, 1], dtype=np.uint8),
            "confidence": np.asarray([0.8, 0.8, 0.8, 0.8], dtype=np.float32),
            "colors": np.asarray([palette[1]] * 4, dtype=np.uint8),
        }

        merged = layer.merge_with_uav_arrays(
            uav,
            store.snapshot(),
            palette,
            [1, 2, 3],
            min_views=1,
            single_view_min_confidence=0.75,
            ugv_min_points=1,
            suppress_near_uav_z_voxels=3,
        )

        # Both ghosts are suppressed, only the blind spot is appended.
        self.assertEqual(len(merged["xyz"]), 5)
        self.assertEqual(merged["suppressed_near_uav_voxels"], 2)
        self.assertEqual(merged["filtered_sparse_ugv_voxels"], 0)
        self.assertEqual(merged["both_voxels"], 2)
        self.assertEqual(merged["ugv_only_voxels"], 1)
        self.assertEqual(merged["uav_only_voxels"], 2)

        for key, ghost_score in (((1, 0, 0), 0.95), ((2, 0, 0), 0.9)):
            row = row_for_key(merged, key)
            self.assertGreaterEqual(row, 0)
            self.assertEqual(int(merged["source_mask"][row]), layer.SOURCE_BOTH)
            # No duplicate UGV geometry was added to the road voxel.
            self.assertEqual(int(merged["counts"][row]), 4)
            np.testing.assert_allclose(
                merged["xyz"][row], [key[0] + 0.5, 0.5, 0.5]
            )
            np.testing.assert_allclose(
                merged["scores"][row],
                [0.8, ghost_score, 0.0],
                atol=1e-6,
            )
            np.testing.assert_array_equal(
                merged["votes"][row], [2, 1, 0]
            )
            self.assertEqual(int(merged["observations"][row]), 3)
            # Re-finalised from the transferred ground vote.
            self.assertEqual(int(merged["labels"][row]), 2)
            np.testing.assert_array_equal(
                merged["colors"][row], palette[2]
            )

        # The suppressed ghost keys must not survive in the merged map.
        self.assertEqual(row_for_key(merged, (1, 0, -1)), -1)
        self.assertEqual(row_for_key(merged, (2, 0, -2)), -1)

        # The distant blind-spot voxel keeps its own geometry and votes.
        blind_row = row_for_key(merged, (10, 10, 0))
        self.assertGreaterEqual(blind_row, 0)
        self.assertEqual(
            int(merged["source_mask"][blind_row]), layer.SOURCE_UGV
        )
        self.assertEqual(int(merged["counts"][blind_row]), 2)
        np.testing.assert_allclose(
            merged["scores"][blind_row], [0.0, 0.0, 1.0], atol=1e-6
        )
        self.assertEqual(int(merged["labels"][blind_row]), 3)

        # Defaults still reproduce the legacy double-layer append.
        legacy = layer.merge_with_uav_arrays(
            uav,
            store.snapshot(),
            palette,
            [1, 2, 3],
            min_views=1,
            single_view_min_confidence=0.75,
        )
        self.assertEqual(len(legacy["xyz"]), 7)
        self.assertEqual(legacy["suppressed_near_uav_voxels"], 0)
        self.assertEqual(legacy["filtered_sparse_ugv_voxels"], 0)
        self.assertGreaterEqual(row_for_key(legacy, (1, 0, -1)), 0)
        self.assertGreaterEqual(row_for_key(legacy, (2, 0, -2)), 0)

    def test_min_points_filters_sparse_blind_spot_voxels(self) -> None:
        palette = make_palette()
        store = layer.UgvCoopVoxelStore(
            voxel_m=1.0, num_classes=3, class_ids=[1, 2, 3]
        )
        store.add_scan(single_point_scan(5.5, 5.5, 0.5))
        store.add_scan(
            np.asarray(
                [[6.5, 5.5, 0.5], [6.5, 5.5, 0.5]], dtype=np.float64
            )
        )
        store.add_scan(
            np.asarray([[7.5, 5.5, 0.5]] * 3, dtype=np.float64)
        )

        filtered = layer.merge_with_uav_arrays(
            empty_uav(3),
            store.snapshot(),
            palette,
            [1, 2, 3],
            min_views=1,
            single_view_min_confidence=0.75,
            ugv_min_points=2,
        )
        self.assertEqual(len(filtered["xyz"]), 2)
        self.assertEqual(filtered["filtered_sparse_ugv_voxels"], 1)
        self.assertEqual(filtered["suppressed_near_uav_voxels"], 0)
        self.assertEqual(filtered["ugv_only_voxels"], 2)
        self.assertEqual(row_for_key(filtered, (5, 5, 0)), -1)
        self.assertGreaterEqual(row_for_key(filtered, (6, 5, 0)), 0)
        self.assertGreaterEqual(row_for_key(filtered, (7, 5, 0)), 0)

        # The default threshold keeps every UGV-only geometry voxel.
        unfiltered = layer.merge_with_uav_arrays(
            empty_uav(3),
            store.snapshot(),
            palette,
            [1, 2, 3],
            min_views=1,
            single_view_min_confidence=0.75,
        )
        self.assertEqual(len(unfiltered["xyz"]), 3)
        self.assertEqual(unfiltered["filtered_sparse_ugv_voxels"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)