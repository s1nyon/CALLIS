#!/usr/bin/env python3
"""Unit tests for KeyframeSubmapStore local chunking and global reassembly."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import keyframe_submap_store as submap_mod  # noqa: E402
from keyframe_submap_store import KeyframeSubmapStore  # noqa: E402


def _make_pose(x: float, y: float, z: float, yaw: float = 0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[:3, 3] = [x, y, z]
    return T


def _quat_from_yaw(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)], dtype=np.float64)


class TestKeyframeSubmapStore(unittest.TestCase):
    def _build_store(self) -> KeyframeSubmapStore:
        palette = np.zeros((256, 3), dtype=np.uint8)
        palette[0] = [100, 116, 139]
        palette[1] = [128, 64, 128]
        palette[2] = [70, 70, 70]
        # Camera optical Z = LiDAR +Z, X = LiDAR +X, Y = LiDAR +Y (identity for easy geometry)
        t_lidar_camera = np.eye(4, dtype=np.float64)
        return KeyframeSubmapStore(
            voxel_m=0.2,
            class_ids=[1, 2],
            t_lidar_camera=t_lidar_camera,
            palette_256x3=palette,
            camera_max_depth_m=30.0,
            z_buffer_tolerance_m=0.25,
            min_views=1,
            min_confidence=0.35,
            single_view_min_confidence=0.5,
            keyframe_dist_m=3.0,
            keyframe_rot_deg=15.0,
        )

    def test_drift_elimination_on_revisited_road(self):
        """Two passes over the same road drifted by 5 m in Z collapse to one layer after reassembly."""
        store = self._build_store()
        K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
        class_img = np.full((48, 64), 1, dtype=np.uint8)
        conf_img = np.full((48, 64), 230, dtype=np.uint8)

        # Pass 1 at t=0s: UAV at (0, 0, 0), sees a road patch at z=+5 in camera/lidar frame
        t0_lio = _make_pose(0.0, 0.0, 0.0)
        road_local = np.array([[0.0, 0.0, 5.0], [0.2, 0.0, 5.0], [-0.2, 0.0, 5.0]])
        store.add_scan(0, road_local, t0_lio)
        res1 = store.fuse_semantic_frame(0, t0_lio, class_img, conf_img, K)
        self.assertTrue(res1["accepted"])
        self.assertEqual(res1["voted_voxels"], 3)

        # Pass 2 at t=10s: LIO drifted down by 5 m in Z (believes UAV is at (0, 0, -5))
        t1_lio = _make_pose(0.0, 0.0, -5.0)
        road_cam_init_drifted = road_local + np.array([0.0, 0.0, -5.0])
        store.add_scan(10_000_000_000, road_cam_init_drifted, t1_lio)
        res2 = store.fuse_semantic_frame(10_000_000_000, t1_lio, class_img, conf_img, K)
        self.assertTrue(res2["accepted"])
        self.assertEqual(store.chunk_count, 2)

        # Backend GNSS-PGO recovers true poses: both t=0s and t=10s are at (0, 0, 0)!
        stamps = np.array([0, 10_000_000_000], dtype=np.int64)
        positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        quats = np.array([_quat_from_yaw(0.0), _quat_from_yaw(0.0)], dtype=np.float64)

        merged = store.reassemble(stamps, positions, quats)
        # Both passes should collapse into the SAME 3 voxels at z=5.0 (no double layer!)
        self.assertEqual(merged["voxel_count"], 3)
        np.testing.assert_allclose(merged["xyz"][:, 2], 5.0, atol=1e-6)
        self.assertTrue(np.all(merged["labels"] == 1))
        self.assertTrue(np.all(merged["observations"] >= 2))

    def test_cross_chunk_semantic_visibility(self):
        """A semantic frame at chunk 1 should vote on voxels originally scanned in chunk 0."""
        store = self._build_store()
        K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
        class_img = np.full((48, 64), 2, dtype=np.uint8)
        conf_img = np.full((48, 64), 240, dtype=np.uint8)

        # Chunk 0 scanned at x=0, point at (4.0, 0.0, 8.0) in camera_init
        t0 = _make_pose(0.0, 0.0, 0.0)
        store.add_scan(0, np.array([[4.0, 0.0, 8.0]]), t0)

        # UAV moves to x=4.0 -> opens Chunk 1 (Chunk 0 is sealed)
        t1 = _make_pose(4.0, 0.0, 0.0)
        store.add_scan(2_000_000_000, np.array([[4.0, 0.5, 10.0]]), t1)
        self.assertEqual(store.chunk_count, 2)

        # Now camera at x=4.0 looks straight at (4.0, 0.0, 8.0) which lives in sealed Chunk 0!
        res = store.fuse_semantic_frame(2_000_000_000, t1, class_img, conf_img, K)
        self.assertTrue(res["accepted"])
        self.assertGreaterEqual(res["voted_voxels"], 2)

        stamps = np.array([0, 2_000_000_000], dtype=np.int64)
        positions = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float64)
        quats = np.array([_quat_from_yaw(0.0), _quat_from_yaw(0.0)], dtype=np.float64)
        merged = store.reassemble(stamps, positions, quats)
        self.assertEqual(merged["voxel_count"], 2)
        self.assertTrue(np.all(merged["labels"] == 2))

    def test_projection_filters_and_reassemble_denoise(self):
        """Dilated z-buffer blocks background bleed-through and reassemble denoises isolated voxels."""
        palette = np.zeros((256, 3), dtype=np.uint8)
        palette[1] = [59, 130, 246]
        palette[2] = [34, 197, 94]
        store = KeyframeSubmapStore(
            voxel_m=0.10,
            class_ids=[1, 2, 3, 5, 6, 7, 8],
            t_lidar_camera=np.eye(4, dtype=np.float64),
            palette_256x3=palette,
            min_views=1,
            min_confidence=0.35,
            single_view_min_confidence=0.5,
            zbuf_dilate_px=1,
            boundary_erode_px=1,
            weight_ref_range_m=12.0,
            denoise_isolated=True,
        )
        K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
        t0 = _make_pose(0.0, 0.0, 0.0)
        # Foreground at pixel (32, 24), z=5.0m; background 1px right at (33, 24), z=15.0m
        pts = np.array([[0.0, 0.0, 5.0], [0.15, 0.0, 15.0]], dtype=np.float64)
        store.add_scan(0, pts, t0)

        class_img = np.full((48, 64), 1, dtype=np.uint8)
        conf_img = np.full((48, 64), 240, dtype=np.uint8)
        res = store.fuse_semantic_frame(0, t0, class_img, conf_img, K)
        # Only foreground point should receive a vote; background blocked by 1px dilation
        self.assertEqual(res["voted_voxels"], 1)

        stamps = np.array([0, 1_000_000_000], dtype=np.int64)
        positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        quats = np.array([_quat_from_yaw(0.0), _quat_from_yaw(0.0)], dtype=np.float64)
        merged = store.reassemble(stamps, positions, quats)
        self.assertEqual(merged["voxel_count"], 2)
        self.assertEqual(sorted(merged["labels"].tolist()), [0, 1])

    def test_distant_multiview_voxel_survives_steep_distance_weight(self):
        """A consistent voxel at z=16m with weight_ref=12m must not be dropped by reassemble."""
        palette = np.zeros((256, 3), dtype=np.uint8)
        palette[1] = [59, 130, 246]
        store = KeyframeSubmapStore(
            voxel_m=0.10,
            class_ids=[1, 2, 3, 5, 6, 7, 8],
            t_lidar_camera=np.eye(4, dtype=np.float64),
            palette_256x3=palette,
            camera_max_depth_m=22.0,
            min_views=2,
            min_confidence=0.35,
            single_view_min_confidence=0.75,
            weight_ref_range_m=12.0,
        )
        K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
        t0 = _make_pose(0.0, 0.0, 0.0)
        store.add_scan(0, np.array([[0.0, 0.0, 16.0]], dtype=np.float64), t0)
        class_img = np.full((48, 64), 1, dtype=np.uint8)
        conf_img = np.full((48, 64), 217, dtype=np.uint8)  # 0.85 * 1/(1+(16/12)^2) = 0.306 < 0.35
        store.fuse_semantic_frame(0, t0, class_img, conf_img, K)
        store.fuse_semantic_frame(500_000_000, t0, class_img, conf_img, K)
        stamps = np.array([0, 1_000_000_000], dtype=np.int64)
        positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        quats = np.array([_quat_from_yaw(0.0), _quat_from_yaw(0.0)], dtype=np.float64)
        merged = store.reassemble(stamps, positions, quats)
        self.assertEqual(merged["labels"].tolist(), [1])

    def test_scan_range_crop_min_voxel_points_and_snapshot_reassemble(self):
        """Range crop removes near/far clutter, min_voxel_points drops 1-hit noise, and snapshot is detached."""
        palette = np.zeros((256, 3), dtype=np.uint8)
        palette[1] = [59, 130, 246]
        store = KeyframeSubmapStore(
            voxel_m=0.10,
            class_ids=[1, 2],
            t_lidar_camera=np.eye(4, dtype=np.float64),
            palette_256x3=palette,
            scan_min_range_m=0.8,
            scan_max_range_m=26.0,
            min_voxel_points=2,
        )
        t0 = _make_pose(0.0, 0.0, 0.0)
        pts = np.array(
            [
                [0.0, 0.0, 0.3],    # < 0.8 m -> cropped
                [0.0, 0.0, 5.01],   # kept, hit 1 of 2
                [0.0, 0.0, 5.03],   # kept, hit 2 of 2 (same 0.1m voxel)
                [0.0, 0.0, 10.0],   # kept in chunk, 1 hit -> filtered by min_voxel_points=2
                [0.0, 0.0, 35.0],   # > 26.0 m -> cropped
            ],
            dtype=np.float64,
        )
        store.add_scan(0, pts, t0)
        self.assertEqual(store.total_local_voxels, 2)

        snap = store.snapshot_chunks()
        # Mutate live store after snapshot; snapshot reassembly must remain isolated.
        t1 = _make_pose(5.0, 0.0, 0.0)
        store.add_scan(
            1_000_000_000,
            np.array([[5.0, 0.0, 4.01], [5.0, 0.0, 4.02]], dtype=np.float64),
            t1,
        )

        stamps = np.array([0, 1_000_000_000], dtype=np.int64)
        positions = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float64)
        quats = np.array([_quat_from_yaw(0.0), _quat_from_yaw(0.0)], dtype=np.float64)
        merged_snap = store.reassemble(stamps, positions, quats, chunks_snapshot=snap)
        self.assertEqual(merged_snap["voxel_count"], 1)
        self.assertEqual(merged_snap["filtered_sparse_voxels"], 1)
        np.testing.assert_allclose(merged_snap["xyz"][0], [0.0, 0.0, 5.02], atol=1e-6)

        merged_live = store.reassemble(stamps, positions, quats)
        self.assertEqual(merged_live["voxel_count"], 2)


if __name__ == "__main__":
    unittest.main()
