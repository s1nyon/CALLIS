#!/usr/bin/env python3
"""Host-only tests for the live incremental semantic fusion engine.

Run from the repository root::

    PYTHONPATH="$HOME/.local/share/callis/road-python-cu121" \
    python3 -m unittest discover \
      -s catkin_ws/src/callis_semantic_fusion_3d/scripts -p 'test_*.py'
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[3]
sys.path.insert(0, str(SCRIPTS))
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="callis-mpl-"))

import fuse_semantic_classes as offline_fusion
import live_semantic_fusion as live


SENSOR_FRAMES = REPO / "catkin_ws/src/callis_sim/config/sensor_frames_low_alt.json"
CLASS_CONFIG = (REPO / "catkin_ws/src/callis_road_segmentation/config"
                / "semantic_classes_v1.json")
K_100 = np.asarray([[100.0, 0.0, 50.0],
                    [0.0, 100.0, 50.0],
                    [0.0, 0.0, 1.0]], dtype=np.float64)


def make_engine(**overrides):
    values = dict(
        t_lidar_camera=np.eye(4, dtype=np.float64),
        class_config=CLASS_CONFIG,
        voxel_m=0.10,
        min_confidence=0.0,
        min_views=1,
        single_view_min_confidence=0.0,
        z_buffer_tolerance_m=0.25,
    )
    values.update(overrides)
    return live.LiveSemanticMapEngine(**values)


def semantic_frame(class_id, confidence_u8, shape=(100, 100), pixel=(50, 50)):
    class_ids = np.zeros(shape, dtype=np.uint8)
    confidence = np.zeros(shape, dtype=np.uint8)
    class_ids[pixel[0], pixel[1]] = np.uint8(class_id)
    confidence[pixel[0], pixel[1]] = np.uint8(confidence_u8)
    return class_ids, confidence


def _reference_tf_rpy(xyz, rpy):
    roll, pitch, yaw = (float(value) for value in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return matrix


def _reference_tf_quat(xyz, quaternion_xyzw):
    x, y, z, w = (float(value) for value in quaternion_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    rotation = np.asarray([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),
         2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z),
         2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w),
         1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return matrix


def reference_lidar_camera():
    frames = json.loads(SENSOR_FRAMES.read_text(encoding="utf-8"))
    lidar = {**frames["lidar"],
             **frames["lidar"]["installations"]["upright_tilted"]}
    rgb = {**frames["rgb"],
           **frames["rgb"]["installations"]["forward_down_30"]}
    t_base_lidar = _reference_tf_rpy(lidar["xyz"], lidar["rpy"])
    t_base_camera = (_reference_tf_rpy(rgb["xyz"], rgb["rpy"])
                     @ _reference_tf_quat((0.0, 0.0, 0.0),
                                          rgb["optical_quaternion_xyzw"]))
    return t_base_lidar, t_base_camera


class ExtrinsicsTests(unittest.TestCase):
    def test_t_lidar_camera_matches_offline_fusion_convention(self):
        t_base_lidar, t_base_camera = reference_lidar_camera()
        expected = offline_fusion.lidar_camera_transform(
            t_base_lidar, t_base_camera)
        actual = live.load_t_lidar_camera(
            SENSOR_FRAMES, lidar_install="upright_tilted",
            rgb_install="forward_down_30")
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-9)
        self.assertEqual(actual.shape, (4, 4))
        np.testing.assert_allclose(actual[3], [0.0, 0.0, 0.0, 1.0],
                                   rtol=0.0, atol=0.0)

    def test_parser_keeps_documented_defaults(self):
        args = live.build_parser().parse_args([])
        self.assertEqual(args.lidar_install, "upright_tilted")
        self.assertEqual(args.rgb_install, "forward_down_30")
        self.assertEqual(args.map_frame, "callis_map")
        self.assertTrue(args.publish_level_tf)
        self.assertAlmostEqual(args.voxel_m, 0.10)
        self.assertAlmostEqual(args.camera_max_depth_m, 30.0)
        self.assertAlmostEqual(args.z_buffer_tolerance_m, 0.25)
        self.assertEqual(args.min_views, 2)
        self.assertAlmostEqual(args.min_confidence, 0.35)
        self.assertAlmostEqual(args.single_view_min_confidence, 0.75)
        self.assertAlmostEqual(args.max_gap_ms, 220.0)
        self.assertAlmostEqual(args.fusion_rate_hz, 2.5)
        self.assertAlmostEqual(args.publish_rate_hz, 1.5)

    def test_level_tf_flags_toggle(self):
        parser = live.build_parser()
        self.assertFalse(parser.parse_args(["--no-publish-level-tf"]).publish_level_tf)
        self.assertTrue(parser.parse_args(["--publish-level-tf"]).publish_level_tf)
        args = parser.parse_args(["--map-frame", "level_map"])
        self.assertEqual(args.map_frame, "level_map")

    def test_base_lidar_transform_levels_20deg_tilted_ground(self):
        t_base_lidar = live.load_base_lidar_transform(
            SENSOR_FRAMES, "upright_tilted")
        self.assertEqual(t_base_lidar.shape, (4, 4))
        np.testing.assert_allclose(t_base_lidar[3], [0.0, 0.0, 0.0, 1.0],
                                   rtol=0.0, atol=0.0)
        expected = _reference_tf_rpy(
            [0.0002, -0.0017, 0.085], [0.0, math.radians(20.0), 0.0])
        np.testing.assert_allclose(t_base_lidar, expected, rtol=0.0, atol=1e-9)

        # The tilted ground normal (cos20, 0, sin20) becomes level along +X.
        tilted_ground = np.asarray(
            [math.cos(math.radians(20.0)), 0.0, math.sin(math.radians(20.0))])
        levelled = t_base_lidar[:3, :3] @ tilted_ground
        self.assertAlmostEqual(float(levelled[2]), 0.0, places=9)
        np.testing.assert_allclose(levelled, [1.0, 0.0, 0.0], atol=1e-9)

        # The TF quaternion must reproduce R_base_lidar exactly.
        quaternion = live._quaternion_from_matrix(t_base_lidar)
        self.assertAlmostEqual(float(quaternion[1]), math.sin(math.radians(10.0)))
        self.assertAlmostEqual(float(quaternion[3]), math.cos(math.radians(10.0)))
        self.assertAlmostEqual(float(quaternion[0]), 0.0, places=12)
        self.assertAlmostEqual(float(quaternion[2]), 0.0, places=12)
        np.testing.assert_allclose(
            live._quaternion_matrix(quaternion), t_base_lidar[:3, :3],
            rtol=0.0, atol=1e-9)

    def test_base_lidar_transform_original_install_is_identity_rotation(self):
        t_base_lidar = live.load_base_lidar_transform(SENSOR_FRAMES, "original")
        np.testing.assert_allclose(t_base_lidar[:3, :3], np.eye(3),
                                   rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(t_base_lidar[:3, 3],
                                   [0.0002, -0.0017, 0.085], atol=1e-12)


class ScanGroundSanityTests(unittest.TestCase):
    def test_default_engine_tolerates_long_transient_odom_pauses(self):
        engine = make_engine()
        self.assertGreaterEqual(engine.max_gap_ns, int(450_000_000))
        self.assertGreaterEqual(engine.max_odoms, 1800)

    def test_accepts_normal_road_and_building_scan(self):
        rng = np.random.default_rng(11)
        ground = np.column_stack((
            rng.uniform(-25.0, 25.0, 400),
            rng.uniform(-25.0, 25.0, 400),
            rng.uniform(0.0, 0.25, 400),
        ))
        buildings = np.column_stack((
            rng.uniform(-25.0, 25.0, 300),
            rng.uniform(-25.0, 25.0, 300),
            rng.uniform(0.5, 12.0, 300),
        ))
        sane, reason = live.check_scan_ground_sanity(
            np.vstack([ground, buildings]))
        self.assertTrue(sane)
        self.assertEqual(reason, "")

    def test_rejects_tilted_underground_fan_above_threshold(self):
        rng = np.random.default_rng(12)
        healthy = np.column_stack((
            rng.uniform(-10.0, 10.0, 40),
            rng.uniform(-10.0, 10.0, 40),
            rng.uniform(0.0, 4.0, 40),
        ))
        underground = np.column_stack((
            rng.uniform(-10.0, 10.0, 60),
            rng.uniform(-10.0, 10.0, 60),
            np.full(60, -3.5),
        ))
        sane, reason = live.check_scan_ground_sanity(
            np.vstack([healthy, underground]))
        self.assertFalse(sane)
        self.assertIn("underground_frac", reason)
        self.assertIn("-1.10", reason)

    def test_empty_small_and_boundary_scans_are_accepted(self):
        self.assertEqual(live.check_scan_ground_sanity(np.empty((0, 3))),
                         (True, ""))
        self.assertEqual(
            live.check_scan_ground_sanity(np.full((49, 3), -9.0)), (True, ""))

        boundary = np.zeros((100, 3), dtype=np.float64)
        boundary[:20, 2] = -2.0  # exactly 20% -> not above the threshold
        self.assertEqual(live.check_scan_ground_sanity(boundary), (True, ""))
        boundary[20, 2] = -2.0   # 21% -> reject
        sane, reason = live.check_scan_ground_sanity(boundary)
        self.assertFalse(sane)
        self.assertIn("underground_frac", reason)


class ScanInsertionTests(unittest.TestCase):
    def test_incremental_merge_uses_running_centroid_and_counts(self):
        engine = make_engine()
        added = engine.add_scan(np.asarray([
            [0.01, 0.0, 0.0],
            [0.02, 0.0, 0.0],
            [0.15, 0.0, 0.0],
        ]))
        self.assertEqual(added, 2)
        self.assertEqual(engine.voxel_count, 2)
        order = np.argsort(engine.xyz[:, 0])
        self.assertEqual(engine.point_counts[order].tolist(), [2, 1])
        self.assertAlmostEqual(float(engine.xyz[order[0], 0]), 0.015)

        added = engine.add_scan(np.asarray([
            [0.01, 0.0, 0.0],
            [0.03, 0.0, 0.0],
        ]))
        self.assertEqual(added, 0)
        order = np.argsort(engine.xyz[:, 0])
        self.assertEqual(engine.point_counts[order].tolist(), [4, 1])
        self.assertAlmostEqual(float(engine.xyz[order[0], 0]), 0.0175)

    def test_1000_point_scan_is_under_two_milliseconds(self):
        engine = make_engine()
        random = np.random.default_rng(7)
        points = random.uniform([-20.0, -20.0, -6.0],
                                [20.0, 20.0, 14.0], (1000, 3))
        engine.add_scan(points)
        timings = []
        for index in range(4):
            scan = points + np.asarray([index * 40.0, 0.0, 0.0])
            started = time.perf_counter()
            engine.add_scan(scan)
            timings.append((time.perf_counter() - started) * 1000.0)
        self.assertLess(min(timings), 2.0)


class SpatialTileIndexTests(unittest.TestCase):
    """The 8 m tile index must reproduce a brute-force full-map radius scan."""

    @staticmethod
    def _brute_force(engine, cam_xyz, radius_m):
        n = engine.voxel_count
        if n == 0:
            return np.empty(0, dtype=np.int64)
        delta = engine.xyz - np.asarray(cam_xyz, dtype=np.float64).reshape(3)
        squared_distance = np.einsum("ij,ij->i", delta, delta)
        return np.flatnonzero(squared_distance <= float(radius_m) ** 2)

    def _assert_query_matches(self, engine, queries):
        for cam_xyz, radius_m in queries:
            with self.subTest(cam=np.round(cam_xyz, 3).tolist(),
                              radius=radius_m):
                expected = self._brute_force(engine, cam_xyz, radius_m)
                actual = engine._spatial_query_candidates(cam_xyz, radius_m)
                self.assertEqual(actual.dtype, np.int64)
                unique_actual = np.unique(actual)
                self.assertEqual(len(actual), len(unique_actual))
                np.testing.assert_array_equal(unique_actual, expected)

    def test_parser_exposes_pose_and_viz_pacing_with_backward_defaults(self):
        args = live.build_parser().parse_args([])
        self.assertAlmostEqual(args.pose_rate_hz, 20.0)
        self.assertAlmostEqual(args.viz_publish_interval_s, 0.0)
        args = live.build_parser().parse_args([
            "--pose-rate-hz", "40.0",
            "--viz-publish-interval-s", "0.5",
        ])
        self.assertAlmostEqual(args.pose_rate_hz, 40.0)
        self.assertAlmostEqual(args.viz_publish_interval_s, 0.5)

    def test_query_matches_brute_force_after_incremental_add_scan(self):
        for voxel_m in (0.10, 0.05):
            with self.subTest(voxel_m=voxel_m):
                engine = make_engine(voxel_m=voxel_m)
                self.assertEqual(engine._spatial_tile_m, 8.0)
                random = np.random.default_rng(20240517)
                # Six overlapping scans straddling the negative/positive axes.
                for step in range(6):
                    origin = np.asarray([step * 11.0 - 28.0,
                                         (step % 3) * 9.0 - 9.0,
                                         1.5])
                    engine.add_scan(origin + random.uniform(-7.0, 7.0, (600, 3)))
                self.assertGreater(engine.voxel_count, 500)
                self._assert_query_matches(engine, [
                    (np.zeros(3), 30.0),
                    (np.asarray([-14.0, -7.0, 1.0]), 6.5),
                    (np.asarray([12.0, 8.0, 2.0]), 11.0),
                    (np.asarray([-0.5, 0.5, 0.0]), 2.25),
                    (np.asarray([100.0, -100.0, 0.0]), 9.0),
                ])

    def test_query_matches_brute_force_after_replace_map_from_arrays(self):
        source = make_engine(voxel_m=0.08)
        random = np.random.default_rng(99)
        for _ in range(4):
            source.add_scan(random.uniform(-25.0, 25.0, (700, 3)))
        target = make_engine(voxel_m=0.08)
        # Seed stale buckets that the reassembly swap must discard.
        target.add_scan(random.uniform([40.0, 40.0, 0.0],
                                       [60.0, 60.0, 5.0], (400, 3)))
        gen_before = target._tile_stream.generation
        target.replace_map_from_arrays(
            source.xyz,
            source.voxel_keys(),
            source.point_counts,
            source.class_scores,
            source.class_votes,
            source.observations,
            source.labels,
            source.confidence,
            source.colors,
        )
        self.assertEqual(target.voxel_count, source.voxel_count)
        # Periodic GNSS submap reassembly must refresh tiles in-place without
        # bumping generation (which would wipe historical tiles in RViz).
        self.assertEqual(target._tile_stream.generation, gen_before)
        self.assertGreater(target._tile_stream.stats()["pending_refresh"], 0)
        self.assertGreater(target._tile_stream.stats()["pending_deleted"], 0)
        self._assert_query_matches(target, [
            (np.zeros(3), 30.0),
            (np.asarray([-25.0, 10.0, 0.0]), 5.0),
            (np.asarray([30.0, -30.0, 0.0]), 9.0),
        ])

        empty_xyz = np.empty((0, 3), dtype=np.float64)
        empty_keys = np.empty((0, 3), dtype=np.int64)
        target.replace_map_from_arrays(
            empty_xyz,
            empty_keys,
            np.empty(0, dtype=np.uint32),
            np.empty((0, target.num_classes), dtype=np.float32),
            np.empty((0, target.num_classes), dtype=np.uint16),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
        )
        self.assertEqual(target._spatial_buckets, {})
        empty_query = target._spatial_query_candidates([0.0, 0.0, 0.0], 10.0)
        self.assertEqual(empty_query.shape, (0,))
        self.assertEqual(empty_query.dtype, np.int64)

    def test_query_is_exact_and_fast_across_negative_positive_and_empty_regions(self):
        engine = make_engine(voxel_m=0.10)
        starting_empty = engine._spatial_query_candidates(
            [0.0, 0.0, 0.0], 12.0)
        self.assertEqual(starting_empty.shape, (0,))
        self.assertEqual(starting_empty.dtype, np.int64)

        # 400 x 400 sparse ground grid = 160k voxels spanning +/-120 m.
        axis = np.arange(-120.0, 120.0, 0.6)
        grid_x, grid_y = np.meshgrid(axis, axis, indexing="ij")
        points = np.column_stack((
            grid_x.ravel(),
            grid_y.ravel(),
            np.full(grid_x.size, 0.55),
        ))
        engine.add_scan(points)
        self.assertGreater(engine.voxel_count, 150000)

        queries = [
            (np.asarray([-77.0, 63.0, 0.55]), 8.0),    # negative X, positive Y
            (np.asarray([88.0, -91.0, 0.55]), 8.0),    # positive X, negative Y
            (np.asarray([0.0, 0.0, 0.55]), 8.0),       # origin tile boundary
            (np.asarray([500.0, -500.0, 0.55]), 8.0),  # outside the map -> empty
        ]
        self._assert_query_matches(engine, queries)
        outside = engine._spatial_query_candidates([500.0, -500.0, 0.55], 8.0)
        self.assertEqual(outside.shape, (0,))

        camera = np.asarray([0.0, 0.0, 0.55])
        radius = 8.0
        full_timings = []
        spatial_timings = []
        map_xyz = engine.xyz
        for _ in range(10):
            started = time.perf_counter()
            delta = map_xyz - camera
            np.flatnonzero(np.einsum("ij,ij->i", delta, delta) <= radius ** 2)
            full_timings.append((time.perf_counter() - started) * 1000.0)
            started = time.perf_counter()
            engine._spatial_query_candidates(camera, radius)
            spatial_timings.append((time.perf_counter() - started) * 1000.0)
        print("\n160k-voxel radius query: spatial median=%.3f ms "
              "full-scan median=%.3f ms"
              % (float(np.median(spatial_timings)),
                 float(np.median(full_timings))))
        self.assertLess(float(np.median(spatial_timings)), 50.0)


class OdomInterpolationTests(unittest.TestCase):
    def test_exact_slerp_and_linear_position(self):
        engine = make_engine(max_gap_ms=2000.0)
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        engine.add_odom(1_000_000_000, [1.0, 0.0, 0.0],
                        [0.0, 0.0, math.sin(math.pi / 4.0),
                         math.cos(math.pi / 4.0)])
        pose = engine.interpolate_odom(500_000_000)
        self.assertIsNotNone(pose)
        np.testing.assert_allclose(pose[:3, 3], [0.5, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(
            pose[:3, :3],
            np.asarray([[math.cos(math.pi / 4.0), -math.sin(math.pi / 4.0), 0.0],
                        [math.sin(math.pi / 4.0), math.cos(math.pi / 4.0), 0.0],
                        [0.0, 0.0, 1.0]]),
            atol=1e-9)

    def test_max_gap_rejects_unbracketed_pose(self):
        engine = make_engine(max_gap_ms=220.0)
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        engine.add_odom(1_000_000_000, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        self.assertIsNone(engine.interpolate_odom(500_000_000))
        self.assertIsNone(engine.interpolate_odom(1_300_000_000))
        self.assertIsNotNone(engine.interpolate_odom(1_100_000_000))

    def test_bounded_odometry_buffer_keeps_newest(self):
        engine = make_engine(max_odoms=4, max_gap_ms=10_000.0)
        for stamp in range(6):
            engine.add_odom(stamp * 1_000_000_000,
                            [float(stamp), 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(engine.odom_count, 4)
        pose = engine.interpolate_odom(2_000_000_000)
        self.assertIsNotNone(pose)
        self.assertAlmostEqual(float(pose[0, 3]), 2.0)
        pose = engine.interpolate_odom(5_000_000_000)
        self.assertIsNotNone(pose)
        self.assertAlmostEqual(float(pose[0, 3]), 5.0)


class ProjectionTests(unittest.TestCase):
    def _fuse(self, engine, stamp_ns=0):
        class_ids = np.ones((100, 100), dtype=np.uint8)
        confidence = np.full((100, 100), 255, dtype=np.uint8)
        return engine.fuse_semantic_frame(stamp_ns, class_ids, confidence, K_100)

    def test_local_frustum_prefilter_and_image_bounds(self):
        engine = make_engine()
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        engine.add_scan(np.asarray([
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 31.0],
            [100.0, 0.0, 5.0],
        ]))
        result = self._fuse(engine)
        self.assertEqual(result["candidate_voxels"], 1)
        self.assertEqual(result["voted_voxels"], 1)
        observations = dict(zip(
            (tuple(np.round(row, 3)) for row in engine.xyz), engine.observations))
        self.assertEqual(observations[(0.0, 0.0, 5.0)], 1)
        self.assertEqual(observations[(0.0, 0.0, 31.0)], 0)
        self.assertEqual(observations[(100.0, 0.0, 5.0)], 0)

    def test_z_buffer_tolerance_rejects_occluded_surface(self):
        engine = make_engine(voxel_m=0.01, z_buffer_tolerance_m=0.25)
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        engine.add_scan(np.asarray([
            [0.0, 0.0, 5.00],
            [0.0, 0.0, 5.20],
            [0.0, 0.0, 5.26],
        ]))
        self._fuse(engine)
        order = np.argsort(engine.xyz[:, 2])
        self.assertEqual(engine.observations[order].tolist(), [1, 1, 0])

        strict = make_engine(voxel_m=0.01, z_buffer_tolerance_m=0.0)
        strict.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        strict.add_scan(np.asarray([
            [0.0, 0.0, 5.00],
            [0.0, 0.0, 5.20],
            [0.0, 0.0, 5.26],
        ]))
        self._fuse(strict)
        order = np.argsort(strict.xyz[:, 2])
        self.assertEqual(strict.observations[order].tolist(), [1, 0, 0])


class SemanticGateTests(unittest.TestCase):
    def _engine(self):
        engine = make_engine(min_views=2, single_view_min_confidence=0.75)
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        engine.add_scan(np.asarray([[0.0, 0.0, 5.0]]))
        return engine

    def test_single_view_confidence_gate(self):
        low = self._engine()
        low.fuse_semantic_frame(0, *semantic_frame(1, 153), K_100)
        self.assertEqual(low.labels.tolist(), [0])
        self.assertEqual(low.observations.tolist(), [1])

        high = self._engine()
        high.fuse_semantic_frame(0, *semantic_frame(1, 230), K_100)
        self.assertEqual(high.labels.tolist(), [1])
        self.assertGreaterEqual(float(high.confidence[0]), 0.75)

    def test_multi_view_accumulation_accepts_second_observation(self):
        engine = self._engine()
        engine.fuse_semantic_frame(0, *semantic_frame(1, 153), K_100)
        self.assertEqual(engine.labels.tolist(), [0])
        engine.fuse_semantic_frame(1, *semantic_frame(1, 153), K_100)
        self.assertEqual(engine.labels.tolist(), [1])
        self.assertEqual(engine.observations.tolist(), [2])
        self.assertEqual(engine.class_votes[0, 0], 2)

    def test_conflicting_views_remain_unknown_instead_of_inventing_a_label(self):
        engine = self._engine()
        engine.fuse_semantic_frame(0, *semantic_frame(1, 230), K_100)
        engine.fuse_semantic_frame(1, *semantic_frame(2, 230), K_100)
        self.assertEqual(engine.labels.tolist(), [0])
        self.assertEqual(engine.observations.tolist(), [2])

    def test_unknown_grass_and_ignore_ids_never_vote(self):
        engine = make_engine()
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        engine.add_scan(np.asarray([[0.0, 0.0, 5.0]]))
        for class_id in (0, 4, 255):
            engine.fuse_semantic_frame(
                class_id, *semantic_frame(class_id, 255), K_100)
        self.assertEqual(engine.observations.tolist(), [0])
        self.assertEqual(engine.labels.tolist(), [0])
        engine.fuse_semantic_frame(0, *semantic_frame(2, 255), K_100)
        self.assertEqual(engine.observations.tolist(), [1])
        self.assertEqual(engine.labels.tolist(), [2])


class RosAdapterTests(unittest.TestCase):
    class _Field:
        def __init__(self, name, offset, datatype):
            self.name = name
            self.offset = offset
            self.datatype = datatype

    class _Cloud:
        def __init__(self, fields, data):
            self.fields = fields
            self.data = data
            self.width = 2
            self.height = 1
            self.point_step = 16
            self.row_step = 16
            self.is_bigendian = False

    class _Image:
        def __init__(self, data, width, height, step):
            self.data = data
            self.width = width
            self.height = height
            self.step = step
            self.encoding = "mono8"

    def test_pointcloud2_parser_uses_field_offsets_not_field_order(self):
        dtype = np.dtype([("y", "<f4"), ("x", "<f4"), ("z", "<f4")])
        raw = bytearray(2 * 16)
        view = np.ndarray((2,), dtype=dtype, buffer=raw, strides=(16,))
        view["x"] = [1.0, 2.0]
        view["y"] = [10.0, 11.0]
        view["z"] = [20.0, 21.0]
        cloud = self._Cloud([
            self._Field("y", 0, 7),
            self._Field("x", 4, 7),
            self._Field("z", 8, 7),
        ], bytes(raw))
        np.testing.assert_allclose(
            live.pointcloud2_to_xyz(cloud),
            np.asarray([[1.0, 10.0, 20.0], [2.0, 11.0, 21.0]]))

    def test_mono8_image_parser_honours_row_step_padding(self):
        image = self._Image(bytes([1, 2, 99, 4, 5, 99]), 2, 2, 3)
        np.testing.assert_array_equal(
            live.image_to_mono8(image),
            np.asarray([[1, 2], [4, 5]], dtype=np.uint8))


class UgvBandExportTests(unittest.TestCase):
    def test_z_band_filter_keeps_inclusive_finite_points(self):
        xyz = np.asarray([
            [0.0, 0.0, -1.21],
            [1.0, 0.0, -1.20],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 2.30],
            [4.0, 0.0, 2.31],
            [np.nan, 0.0, 0.0],
            [0.0, np.inf, 0.0],
        ], dtype=np.float64)
        labels = np.asarray([1, 2, 3, 7, 8, 1, 2], dtype=np.uint8)
        out_xyz, out_labels = live.extract_ugv_band_points(xyz, labels)
        self.assertEqual(out_xyz.dtype, np.float32)
        self.assertEqual(out_labels.dtype, np.uint8)
        self.assertEqual(out_xyz.shape, (3, 3))
        np.testing.assert_allclose(out_xyz[:, 2], [-1.2, 0.0, 2.3], atol=1e-6)
        np.testing.assert_array_equal(out_labels, [2, 3, 7])

    def test_0p10_voxel_dedup_keeps_lethal_over_road_and_unknown(self):
        # Three returns share one 0.10 m cube: road, unknown, building.
        xyz = np.asarray([
            [1.00, 1.00, 0.50],  # road, observed first
            [1.02, 1.02, 0.52],  # unknown
            [1.04, 1.04, 0.54],  # building, observed last
            [1.20, 1.20, 0.50],  # separate cube: vehicle
        ], dtype=np.float64)
        labels = np.asarray([1, 0, 2, 7], dtype=np.uint8)
        out_xyz, out_labels = live.extract_ugv_band_points(xyz, labels)
        self.assertEqual(len(out_xyz), 2)
        np.testing.assert_array_equal(np.sort(out_labels), [2, 7])
        np.testing.assert_allclose(
            out_xyz[out_labels == 2][0], [1.04, 1.04, 0.54], atol=1e-6)
        np.testing.assert_allclose(
            out_xyz[out_labels == 7][0], [1.20, 1.20, 0.50], atol=1e-6)

    def test_ground_outranks_unknown_and_lethal_outranks_ground(self):
        points = np.asarray([[2.0, 2.0, 0.1], [2.01, 2.01, 0.1]],
                            dtype=np.float64)
        _, labels = live.extract_ugv_band_points(
            points, np.asarray([0, 1], dtype=np.uint8))
        np.testing.assert_array_equal(labels, [1])
        _, labels = live.extract_ugv_band_points(
            points, np.asarray([1, 3], dtype=np.uint8))
        np.testing.assert_array_equal(labels, [3])

    def test_zero_voxel_disables_dedup(self):
        xyz = np.asarray([[3.0, 3.0, 0.2], [3.01, 3.01, 0.21],
                          [3.02, 3.02, 0.22]], dtype=np.float64)
        labels = np.asarray([1, 0, 7], dtype=np.uint8)
        out_xyz, out_labels = live.extract_ugv_band_points(
            xyz, labels, voxel_m=0.0)
        self.assertEqual(len(out_xyz), 3)
        np.testing.assert_array_equal(out_labels, labels)

    def test_empty_input_and_bad_shapes(self):
        out_xyz, out_labels = live.extract_ugv_band_points(
            np.empty((0, 3)), np.empty(0, dtype=np.uint8))
        self.assertEqual(out_xyz.shape, (0, 3))
        self.assertEqual(out_labels.shape, (0,))
        self.assertEqual(out_xyz.dtype, np.float32)
        self.assertEqual(out_labels.dtype, np.uint8)
        with self.assertRaises(ValueError):
            live.extract_ugv_band_points(np.zeros((3, 3)),
                                         np.zeros(2, dtype=np.uint8))
        with self.assertRaises(ValueError):
            live.extract_ugv_band_points(np.zeros((3, 3)),
                                         np.zeros(3, dtype=np.uint8),
                                         z_min=1.0, z_max=-1.0)

    def test_opt_in_parser_defaults_are_disabled(self):
        args = live.build_parser().parse_args([])
        self.assertEqual(args.ugv_band_topic, "")
        self.assertEqual(args.viz_topic, "")
        self.assertEqual(args.viz_max_points, 0)
        self.assertAlmostEqual(args.ugv_band_z_min, -1.2)
        self.assertAlmostEqual(args.ugv_band_z_max, 2.3)
        self.assertAlmostEqual(args.ugv_band_voxel_m, 0.10)
        args = live.build_parser().parse_args([
            "--ugv-band-topic", "/callis/live/semantic_map_ugv",
            "--viz-topic", "/callis/live/semantic_map_viz",
            "--viz-max-points", "50000",
        ])
        self.assertEqual(args.ugv_band_topic, "/callis/live/semantic_map_ugv")
        self.assertEqual(args.viz_topic, "/callis/live/semantic_map_viz")
        self.assertEqual(args.viz_max_points, 50000)
        self.assertEqual(args.viz_style, "solid")
        holo_args = live.build_parser().parse_args([
            "--viz-topic", "/callis/live/semantic_map_viz",
            "--viz-style", "holo_semantic",
            "--viz-z-min", "-1.0",
            "--viz-z-max", "15.0",
            "--viz-bead-spacing-m", "5.0",
        ])
        self.assertEqual(holo_args.viz_style, "holo_semantic")
        self.assertAlmostEqual(holo_args.viz_z_min, -1.0)
        self.assertAlmostEqual(holo_args.viz_z_max, 15.0)
        self.assertAlmostEqual(holo_args.viz_bead_spacing_m, 5.0)
        self.assertFalse(holo_args.viz_tiled)
        tiled_args = live.build_parser().parse_args([
            "--viz-topic", "/callis/live/semantic_map_viz",
            "--viz-tiled",
            "--viz-tile-rate-hz", "5.0",
            "--viz-tiles-per-tick", "20",
        ])
        self.assertTrue(tiled_args.viz_tiled)
        self.assertAlmostEqual(tiled_args.viz_tile_rate_hz, 5.0)
        self.assertEqual(tiled_args.viz_tiles_per_tick, 20)


class VizDecimationTests(unittest.TestCase):
    @staticmethod
    def _cloud(count):
        xyz = np.arange(count * 3, dtype=np.float32).reshape(count, 3)
        colors = (np.arange(count * 3) % 256).astype(np.uint8).reshape(count, 3)
        return xyz, colors

    def test_disabled_or_small_cloud_is_returned_unchanged(self):
        xyz, colors = self._cloud(10)
        for limit in (0, -7, 10, 99):
            out_xyz, out_colors = live.decimate_viz_cloud(xyz, colors, limit)
            self.assertIs(out_xyz, xyz)
            self.assertIs(out_colors, colors)

    def test_large_cloud_uses_deterministic_even_stride(self):
        xyz, colors = self._cloud(1000)
        expected = np.linspace(0, len(xyz) - 1, 137, dtype=np.int64)
        out_xyz, out_colors = live.decimate_viz_cloud(xyz, colors, 137)
        self.assertEqual(len(out_xyz), 137)
        np.testing.assert_array_equal(out_xyz, xyz[expected])
        np.testing.assert_array_equal(out_colors, colors[expected])
        again_xyz, again_colors = live.decimate_viz_cloud(xyz, colors, 137)
        np.testing.assert_array_equal(again_xyz, out_xyz)
        np.testing.assert_array_equal(again_colors, out_colors)

    def test_single_point_limit_keeps_first_row(self):
        xyz, colors = self._cloud(50)
        out_xyz, out_colors = live.decimate_viz_cloud(xyz, colors, 1)
        np.testing.assert_array_equal(out_xyz, xyz[:1])
        np.testing.assert_array_equal(out_colors, colors[:1])

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            live.decimate_viz_cloud(np.zeros((4, 3)), np.zeros((3, 3)), 2)

    def test_decimate_with_labels_preserves_alignment(self):
        xyz, colors = self._cloud(400)
        labels = (np.arange(400) % 9).astype(np.uint8)
        expected = np.linspace(0, 399, 64, dtype=np.int64)
        out_xyz, out_colors, out_labels = live.decimate_viz_cloud_with_labels(
            xyz, colors, labels, 64
        )
        np.testing.assert_array_equal(out_xyz, xyz[expected])
        np.testing.assert_array_equal(out_colors, colors[expected])
        np.testing.assert_array_equal(out_labels, labels[expected])
        with self.assertRaises(ValueError):
            live.decimate_viz_cloud_with_labels(xyz, colors, labels[:10], 64)

    def test_engine_dirty_tile_tracking_snapshot_and_generation_reset(self):
        engine = make_engine(voxel_m=0.10)
        pts = np.array([
            [1.0, 1.0, 0.5],     # tile (0, 0)
            [1.2, 1.0, 0.5],     # tile (0, 0)
            [17.0, -3.0, 2.0],   # tile (2, -1)
        ], dtype=np.float64)
        engine.add_scan(pts)
        gen1, dirty1, deleted1 = engine.pop_dirty_tile_batch(
            max_tiles=10, priority_xy=(1.0, 1.0))
        self.assertEqual(gen1, 1)
        self.assertEqual(deleted1, [])
        self.assertEqual(dirty1, [(0, 0), (2, -1)])
        txyz, tcol, tlbl = engine.snapshot_tile_arrays((0, 0))
        self.assertEqual(len(txyz), 2)
        self.assertEqual(len(tcol), 2)
        self.assertEqual(len(tlbl), 2)
        # No more dirty tiles until mutation or resync
        _, dirty_empty, _ = engine.pop_dirty_tile_batch(max_tiles=10)
        self.assertEqual(dirty_empty, [])
        # Full resync bumps generation and queues every active tile
        gen2 = engine.request_tile_resync()
        self.assertEqual(gen2, 2)
        g_pop, dirty2, _ = engine.pop_dirty_tile_batch(max_tiles=10)
        self.assertEqual(g_pop, 2)
        self.assertEqual(set(dirty2), {(0, 0), (2, -1)})


class ExportTests(unittest.TestCase):
    def test_rgb8_float32_packing_and_palette_colors(self):
        engine = make_engine()
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        engine.add_scan(np.asarray([
            [0.0, 0.0, 5.0],
            [1.0, 0.0, 5.0],
        ]))
        class_ids = np.zeros((100, 100), dtype=np.uint8)
        confidence = np.zeros((100, 100), dtype=np.uint8)
        class_ids[50, 50] = 1
        confidence[50, 50] = 255
        engine.fuse_semantic_frame(0, class_ids, confidence, K_100)

        xyz, rgb = engine.export_pointcloud_arrays()
        self.assertEqual(xyz.dtype, np.float32)
        self.assertEqual(rgb.dtype, np.float32)
        self.assertEqual(xyz.shape, (2, 3))
        self.assertEqual(rgb.shape, (2,))
        self.assertTrue(xyz.flags["C_CONTIGUOUS"])
        self.assertTrue(rgb.flags["C_CONTIGUOUS"])
        packed = rgb.view(np.uint32)
        order = np.argsort(xyz[:, 0])
        self.assertEqual(int(packed[order[0]]), 0x3B82F6)  # Road #3B82F6
        self.assertEqual(int(packed[order[1]]), 0x64748B)  # Unknown #64748B

    def test_save_npz_round_trip(self):
        engine = make_engine()
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        engine.add_scan(np.asarray([[0.0, 0.0, 5.0]]))
        engine.fuse_semantic_frame(0, *semantic_frame(1, 255), K_100)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.npz"
            engine.save_npz(path)
            loaded = np.load(path)
            self.assertEqual(loaded["xyz"].shape, (1, 3))
            self.assertEqual(loaded["rgb"].dtype, np.uint32)
            self.assertEqual(loaded["labels"].tolist(), [1])
            self.assertEqual(loaded["class_ids"].tolist(),
                             [1, 2, 3, 6, 5, 7, 8])

    def test_labeled_snapshot_matches_legacy_arrays_at_full_resolution(self):
        engine = make_engine()
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        engine.add_scan(np.asarray([
            [0.0, 0.0, 5.0],
            [1.0, 0.0, 5.0],
        ]))
        engine.fuse_semantic_frame(0, *semantic_frame(1, 255), K_100)

        xyz, colors = engine.snapshot_publish_arrays()
        labeled_xyz, labeled_colors, labels = (
            engine.snapshot_publish_arrays_with_labels())
        np.testing.assert_array_equal(labeled_xyz, xyz)
        np.testing.assert_array_equal(labeled_colors, colors)
        self.assertEqual(labels.dtype, np.uint8)
        self.assertEqual(len(labels), engine.voxel_count)
        order = np.argsort(labeled_xyz[:, 0])
        self.assertEqual(labels[order].tolist(), [1, 0])


class LatencyBenchmarkTests(unittest.TestCase):
    def test_fusion_of_30000_local_voxels_under_80_ms(self):
        engine = make_engine(min_confidence=0.35, min_views=2,
                             single_view_min_confidence=0.75)
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        i, j, k = np.meshgrid(np.arange(40), np.arange(30), np.arange(25),
                              indexing="ij")
        points = np.column_stack((
            -2.0 + 0.15 * i.ravel(),
            -1.5 + 0.15 * j.ravel(),
            8.0 + 0.12 * k.ravel(),
        ))
        self.assertEqual(len(np.unique(np.floor(points / 0.10), axis=0)), 30000)
        engine.add_scan(points)
        self.assertEqual(engine.voxel_count, 30000)
        class_ids = np.ones((480, 640), dtype=np.uint8)
        confidence = np.full((480, 640), 230, dtype=np.uint8)
        k_matrix = np.asarray([[500.0, 0.0, 320.0],
                               [0.0, 500.0, 240.0],
                               [0.0, 0.0, 1.0]], dtype=np.float64)
        timings = []
        for stamp_ns in range(3):
            started = time.perf_counter()
            result = engine.fuse_semantic_frame(
                stamp_ns, class_ids, confidence, k_matrix)
            timings.append((time.perf_counter() - started) * 1000.0)
            self.assertEqual(result["candidate_voxels"], 30000)
        print("\n30k-voxel fusion: min=%.2f ms median=%.2f ms max=%.2f ms"
              % (min(timings), float(np.median(timings)), max(timings)))
        self.assertLess(min(timings), 80.0)


class ProjectionFilterIntegrationTests(unittest.TestCase):
    def test_zbuf_dilation_and_boundary_erosion_block_bleeding(self):
        engine = make_engine(
            min_views=1,
            min_confidence=0.35,
            single_view_min_confidence=0.5,
            zbuf_dilate_px=1,
            boundary_erode_px=2,
            weight_ref_range_m=12.0,
            denoise_isolated=True,
        )
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        # Foreground at pixel (50, 50), z=5m; background 1 px right at (51, 50), z=15m;
        # interior point at (20, 50), z=5m; class-boundary point at (50, 50) vs transition at u=50.
        fg = np.array([0.0, 0.0, 5.0])       # u=50, v=50
        bg = np.array([0.15, 0.0, 15.0])     # u=51, v=50 (adjacent to fg)
        clean_fg = np.array([-1.5, 0.0, 5.0])  # u=20, v=50 (far from boundary)
        engine.add_scan(np.vstack([fg, bg, clean_fg]))

        class_ids = np.full((100, 100), 1, dtype=np.uint8)
        class_ids[:, 60:] = 2  # boundary at u=59..60
        confidence = np.full((100, 100), 255, dtype=np.uint8)
        result = engine.fuse_semantic_frame(0, class_ids, confidence, K_100)
        # bg at (51,50) is blocked by 1px z-buffer dilation around fg at (50,50)
        self.assertEqual(result["voted_voxels"], 2)

        # Boundary erosion: point at u=59 (within 2px of u=60 transition) receives no vote
        edge_pt = np.array([0.45, 0.0, 5.0])  # u=59, v=50
        engine.add_scan(np.asarray([edge_pt]))
        res2 = engine.fuse_semantic_frame(0, class_ids, confidence, K_100)
        self.assertEqual(res2["voted_voxels"], 2)

        # Parser accepts new filter flags with backward-compatible defaults
        parsed = live.build_parser().parse_args([])
        self.assertEqual(parsed.zbuf_dilate_px, 0)
        self.assertEqual(parsed.boundary_erode_px, 0)
        self.assertEqual(parsed.weight_ref_range_m, 20.0)
        self.assertFalse(parsed.denoise_isolated)


class OdomDivergenceGuardTests(unittest.TestCase):
    def test_z_out_of_bounds_freezes_map_and_fusion(self):
        engine = make_engine(min_views=1)
        self.assertTrue(engine.add_odom(0, [0.0, 0.0, 10.0], [0.0, 0.0, 0.0, 1.0]))
        added = engine.add_scan(np.asarray([[0.0, 0.0, 15.0]]))
        self.assertEqual(added, 1)
        res_ok = engine.fuse_semantic_frame(0, *semantic_frame(1, 255), K_100)
        self.assertTrue(res_ok["accepted"])
        self.assertEqual(engine.voxel_count, 1)

        # Simulated FAST-LIO divergence: z spikes to +83.7m
        self.assertFalse(engine.add_odom(100_000_000, [75.0, -21.0, 83.7], [0.0, 0.0, 0.0, 1.0]))
        self.assertTrue(engine.odom_diverged)
        self.assertIn("odom_z_out_of_bounds", engine.odom_divergence_reason)

        # Post-divergence scans and semantic frames are rejected cleanly
        self.assertEqual(engine.add_scan(np.asarray([[10.0, 10.0, 2334.0], [1.0, 1.0, 5.0]])), 0)
        self.assertEqual(engine.voxel_count, 1)
        self.assertEqual(engine.rejected_scan_count, 1)
        res_bad = engine.fuse_semantic_frame(100_000_000, *semantic_frame(2, 255), K_100)
        self.assertFalse(res_bad["accepted"])
        self.assertIn("odom diverged", res_bad["reason"])
        self.assertEqual(engine.labels.tolist(), [1])

    def test_instant_odom_jump_triggers_guard(self):
        engine = make_engine(odom_max_step_m=12.0)
        self.assertTrue(engine.add_odom(0, [10.0, 0.0, 12.0], [0.0, 0.0, 0.0, 1.0]))
        self.assertTrue(engine.add_odom(100_000_000, [10.5, 0.0, 12.0], [0.0, 0.0, 0.0, 1.0]))
        self.assertFalse(engine.add_odom(200_000_000, [45.0, 0.0, 12.0], [0.0, 0.0, 0.0, 1.0]))
        self.assertTrue(engine.odom_diverged)
        self.assertIn("odom_jump", engine.odom_divergence_reason)
        self.assertTrue(engine.stats()["odom_diverged"])

    def test_tilted_camera_init_z_descent_does_not_false_trigger(self):
        # 20-deg tilted MID-360 flying +120m along horizontal +X sees z_lio drop to -35m
        raw_lio = make_engine()
        for step in range(25):
            x = step * 5.0
            z_lio = 7.0 * math.cos(math.radians(20.0)) - x * math.sin(math.radians(20.0))
            self.assertTrue(
                raw_lio.add_odom(step * 1_000_000_000, [x, 0.0, z_lio], [0.0, 0.0, 0.0, 1.0])
            )
        self.assertFalse(raw_lio.odom_diverged)
        self.assertLess(raw_lio._odoms[-1][1][2], -30.0)


class PrecisionAndSyncTests(unittest.TestCase):
    def test_scan_range_crop_and_min_voxel_points_export_and_save(self):
        engine = make_engine(
            voxel_m=0.08,
            scan_min_range_m=0.8,
            scan_max_range_m=26.0,
            min_voxel_points=2,
        )
        engine.add_odom(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        scan = np.asarray([
            [0.0, 0.0, 0.4],     # < 0.8 m -> cropped
            [0.0, 0.0, 5.01],    # 2 hits in same 0.08m voxel -> kept on export
            [0.0, 0.0, 5.02],
            [0.0, 0.0, 10.0],    # 1 hit -> filtered out by min_voxel_points=2
            [0.0, 0.0, 32.0],    # > 26.0 m -> cropped
        ], dtype=np.float64)
        added = engine.add_scan(scan, sensor_origin_xyz=[0.0, 0.0, 0.0])
        self.assertEqual(added, 2)
        self.assertEqual(engine.voxel_count, 2)

        engine.fuse_semantic_frame(0, *semantic_frame(1, 255), K_100)
        xyz_pub, rgb_pub = engine.export_pointcloud_arrays()
        self.assertEqual(len(xyz_pub), 1)
        self.assertEqual(len(rgb_pub), 1)
        np.testing.assert_allclose(xyz_pub[0], [0.0, 0.0, 5.015], atol=1e-4)

        xyz_snap, colors_snap = engine.snapshot_publish_arrays()
        self.assertEqual(xyz_snap.shape, (1, 3))
        self.assertEqual(colors_snap.shape, (1, 3))

        with tempfile.TemporaryDirectory() as directory:
            out_path = Path(directory) / "sharp_map.npz"
            engine.save_npz(out_path, frame_id="callis_map")
            loaded = np.load(out_path)
            self.assertEqual(loaded["xyz"].shape, (1, 3))
            self.assertEqual(loaded["labels"].tolist(), [1])
            self.assertEqual(loaded["label"].tolist(), [1])
            self.assertEqual(loaded["point_counts"].tolist(), [2])

    def test_compute_t_map_cam_synced_prevents_async_ghosting(self):
        raw_lio = make_engine()
        ident_q = [0.0, 0.0, 0.0, 1.0]
        raw_lio.add_odom(0, [0.0, 0.0, 0.0], ident_q)
        raw_lio.add_odom(100_000_000, [0.3, 0.0, 0.0], ident_q)
        raw_lio.add_odom(200_000_000, [0.6, 0.0, 0.0], ident_q)

        # Fused odom at t=0.1s arrives after raw LIO already advanced to t=0.2s.
        # True T_map_cam is pure translation (0, 10, 0).
        t_map_cam = live.compute_t_map_cam_synced(
            raw_lio, 100_000_000, [0.3, 10.0, 0.0], ident_q
        )
        self.assertIsNotNone(t_map_cam)
        np.testing.assert_allclose(t_map_cam[:3, 3], [0.0, 10.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(t_map_cam[:3, :3], np.eye(3), atol=1e-9)

        # Fused odom ahead of raw LIO by 100 ms (> 50 ms tolerance) must return None.
        stale = live.compute_t_map_cam_synced(
            raw_lio, 300_000_000, [0.9, 10.0, 0.0], ident_q
        )
        self.assertIsNone(stale)

    def test_filter_dynamic_agent_points_masks_chassis_keeps_road_and_distant(self):
        agent_xyz = np.array([10.0, 20.0, 0.0], dtype=np.float64)
        pts = np.array(
            [
                [10.0, 20.0, 0.00],   # Road directly under agent -> KEEP
                [10.2, 20.1, 0.08],   # Low curb/road (<0.12m) -> KEEP
                [10.0, 20.0, 0.35],   # Husky wheel/chassis -> MASK
                [10.6, 20.4, 0.85],   # Husky top deck/radar -> MASK
                [10.0, 20.0, 2.20],   # Overhanging pole/branch (>1.60m) -> KEEP
                [12.0, 20.0, 0.50],   # Outside radius_m=1.15 -> KEEP
            ],
            dtype=np.float64,
        )
        keep = live.filter_dynamic_agent_points(
            pts, agent_xyz, radius_m=1.15, z_min_offset_m=0.12, z_max_offset_m=1.60
        )
        self.assertEqual(int((~keep).sum()), 2)
        np.testing.assert_array_equal(keep, [True, True, False, False, True, True])

    def test_ugv_camera_cannot_overwrite_low_uav_road_into_building_or_vehicle(self):
        engine = make_engine(voxel_m=0.20, min_views=1)
        # Seed 25 ground-level road voxels + 10 wall voxels at x=5 m ahead of origin.
        xs = np.linspace(4.0, 6.0, 5)
        ys = np.linspace(-1.0, 1.0, 5)
        gx, gy = np.meshgrid(xs, ys)
        road_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(25, 0.25)])
        wall_pts = np.column_stack(
            [np.full(10, 5.0), np.linspace(-1.0, 1.0, 10), np.full(10, 1.20)]
        )
        all_pts = np.vstack([road_pts, wall_pts])
        engine.add_scan(all_pts, source_bit=live.ugv_coop_layer.SOURCE_UAV)

        # Pre-label the 25 low points as UAV Road (label=1).
        low_mask = engine._xyz[: engine._n, 2] < 0.5
        engine._labels[: engine._n][low_mask] = 1
        road_col = int(engine.class_column[1])
        engine._votes[: engine._n][low_mask, road_col] = 2
        engine._scores[: engine._n][low_mask, road_col] = 2.0
        engine._observations[: engine._n][low_mask] = 2

        # Horizontal UGV camera at (0, 0, 0.45) looking along +X with optical +Z=+X, +X=-Y, +Y=-Z.
        t_map_cam = np.eye(4, dtype=np.float64)
        t_map_cam[:3, :3] = np.array(
            [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            dtype=np.float64,
        )
        t_map_cam[:3, 3] = [0.0, 0.0, 0.45]
        k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]])

        # Simulate background building bleed (class 2) over the entire frame.
        cls_hw = np.full((240, 320), 2, dtype=np.uint8)
        conf_hw = np.full((240, 320), 255, dtype=np.uint8)
        engine.fuse_camera_semantic_frame(
            1_000_000_000,
            cls_hw,
            conf_hw,
            k,
            t_map_cam,
            source_weight=5.0,
            source_bit=live.ugv_coop_layer.SOURCE_UGV,
            max_depth_m=18.0,
            height_prior=True,
        )

        # Low UAV Road voxels must stay Road (1); elevated wall voxels accept Building (2).
        self.assertTrue(np.all(engine._labels[: engine._n][low_mask] == 1))
        self.assertTrue(np.any(engine._labels[: engine._n][~low_mask] == 2))

    def test_scan_tilt_gate_in_map_frame_handles_20deg_lidar_mount(self):
        # 20-deg nose-down upright_tilted lidar mount in body frame
        r_base_lidar = live._quaternion_matrix(
            live._quaternion_from_euler(0.0, math.radians(20.0), 0.0)
        )
        t_map_cam = np.eye(4, dtype=np.float64)
        t_map_cam[:3, :3] = r_base_lidar

        # Level UAV: raw LIO pose t_lio = I in camera_init -> R_map_lidar = R_base_lidar -> 0 deg body tilt
        r_map_lidar_level = t_map_cam[:3, :3] @ np.eye(3, dtype=np.float64)
        q_level = live._quaternion_from_matrix(r_map_lidar_level)
        steady, reason = live.check_motion_write_gate(
            None, None, 1_000_000_000, q_level,
            max_angular_vel_rad_s=0.0, max_tilt_deg=16.0,
            check_tilt=True, r_base_sensor=r_base_lidar,
        )
        self.assertTrue(steady, reason)

        # 20-deg nose-down UAV pitch: raw LIO rotates by +20 deg pitch -> 20 deg body tilt > 16 deg
        r_lio_pitched = live._quaternion_matrix(
            live._quaternion_from_euler(0.0, math.radians(20.0), 0.0)
        )
        r_map_lidar_pitched = t_map_cam[:3, :3] @ r_lio_pitched
        q_pitched = live._quaternion_from_matrix(r_map_lidar_pitched)
        steady_p, reason_p = live.check_motion_write_gate(
            None, None, 1_000_000_000, q_pitched,
            max_angular_vel_rad_s=0.0, max_tilt_deg=16.0,
            check_tilt=True, r_base_sensor=r_base_lidar,
        )
        self.assertFalse(steady_p)
        self.assertIn("tilt=", reason_p)


if __name__ == "__main__":
    unittest.main()
