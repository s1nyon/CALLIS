"""Pure Python/NumPy unit tests for the split live-semantic modules.

Covers ``live_extrinsics``, ``live_map_engine`` and ``live_ros_codecs`` without
importing ``rospy`` or a real ROS installation.  ``sensor_msgs.msg`` is
injected as a lightweight stub only for the ``PointCloud2`` builder tests.

Run directly with::

    python3 scripts/test_live_semantic_modules.py -v

or through unittest discovery.  The module bootstraps the checkout's
``callis_core`` and ``callis_semantic_fusion_3d`` source directories from
``__file__`` so it also works when launched from the repository root.
"""

from __future__ import annotations

import math
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

_TEST_DIR = Path(__file__).resolve().parent
_PACKAGE_ROOT = _TEST_DIR.parent
_PACKAGE_SRC = _PACKAGE_ROOT / "src"
_CALLIS_CORE_SRC = _PACKAGE_ROOT.parent / "callis_core" / "src"
for _path in (_TEST_DIR, _PACKAGE_SRC, _CALLIS_CORE_SRC):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from callis_core import geometry as core_geometry  # noqa: E402
from callis_core.taxonomy import load_taxonomy  # noqa: E402
from callis_semantic_fusion_3d import (  # noqa: E402
    live_extrinsics,
    live_map_engine,
    live_ros_codecs,
)


# ---------------------------------------------------------------------------
# live_extrinsics: quaternion / SE(3) helpers
# ---------------------------------------------------------------------------
class QuaternionHelperTests(unittest.TestCase):
    """The extracted helpers must stay equivalent to ``callis_core.geometry``."""

    EULER_CASES = (
        (0.0, 0.0, 0.0),
        (0.3, -0.2, 0.7),
        (-1.1, 0.4, -2.5),
        (math.pi / 2.0, 0.0, 0.0),
        (0.0, math.pi / 2.0, 0.0),
        (0.0, 0.0, math.pi),
        (0.25, 0.5, -0.75),
    )

    def test_quaternion_from_euler_matches_geometry_rotation(self):
        for roll, pitch, yaw in self.EULER_CASES:
            with self.subTest(roll=roll, pitch=pitch, yaw=yaw):
                quaternion = live_extrinsics._quaternion_from_euler(
                    roll, pitch, yaw)
                self.assertEqual(quaternion.shape, (4,))
                self.assertEqual(quaternion.dtype, np.float64)
                self.assertAlmostEqual(
                    float(np.linalg.norm(quaternion)), 1.0, places=12)
                np.testing.assert_allclose(
                    live_extrinsics._quaternion_matrix(quaternion),
                    core_geometry.rpy_to_rot(roll, pitch, yaw),
                    atol=1e-12,
                    rtol=0.0,
                )

    def test_identity_euler_gives_w_one(self):
        np.testing.assert_array_equal(
            live_extrinsics._quaternion_from_euler(0.0, 0.0, 0.0),
            np.array([0.0, 0.0, 0.0, 1.0]),
        )

    def test_quaternion_matrix_matches_geometry(self):
        for quaternion in (
            (0.1, 0.2, 0.3, 0.9),
            (-0.4, 0.5, -0.6, 0.7),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ):
            with self.subTest(quaternion=quaternion):
                np.testing.assert_allclose(
                    live_extrinsics._quaternion_matrix(quaternion),
                    core_geometry.quat_to_rot(*quaternion),
                    atol=1e-12,
                    rtol=0.0,
                )

    def test_quaternion_matrix_zero_norm_falls_back_to_identity(self):
        for quaternion in (
            np.zeros(4, dtype=np.float64),
            np.full(4, 1e-9, dtype=np.float64),
            np.array([0.0, 0.0, 0.0, 1e-8]),
        ):
            with self.subTest(quaternion=quaternion):
                rotation = live_extrinsics._quaternion_matrix(quaternion)
                np.testing.assert_array_equal(rotation, np.eye(3))
                self.assertEqual(rotation.dtype, np.float64)

    def test_quaternion_matrix_rejects_invalid_quaternions(self):
        with self.assertRaises(ValueError):
            live_extrinsics._quaternion_matrix([0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            live_extrinsics._quaternion_matrix(np.zeros((4, 1)))
        with self.assertRaises(ValueError):
            live_extrinsics._quaternion_matrix([np.nan, 0.0, 0.0, 1.0])

    def test_quaternion_from_matrix_round_trips(self):
        rotations = (
            core_geometry.rpy_to_rot(0.2, -0.3, 0.4),
            core_geometry.rpy_to_rot(math.pi, 0.0, 0.0),
            core_geometry.rpy_to_rot(0.0, math.pi, 0.0),
            core_geometry.rpy_to_rot(0.0, 0.0, math.pi),
        )
        for rotation in rotations:
            with self.subTest(rotation=rotation.tolist()):
                quaternion = live_extrinsics._quaternion_from_matrix(rotation)
                self.assertEqual(quaternion.shape, (4,))
                self.assertAlmostEqual(
                    float(np.linalg.norm(quaternion)), 1.0, places=12)
                self.assertGreaterEqual(float(quaternion[3]), -1e-15)
                np.testing.assert_allclose(
                    live_extrinsics._quaternion_matrix(quaternion),
                    rotation,
                    atol=1e-12,
                    rtol=0.0,
                )

    def test_quaternion_from_matrix_accepts_4x4_transform(self):
        rotation = core_geometry.rpy_to_rot(0.4, -0.5, 0.6)
        transform = core_geometry.make_se3([1.0, 2.0, 3.0], rotation)
        np.testing.assert_allclose(
            live_extrinsics._quaternion_from_matrix(transform),
            live_extrinsics._quaternion_from_matrix(rotation),
            atol=1e-12,
            rtol=0.0,
        )

    def test_quaternion_from_matrix_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            live_extrinsics._quaternion_from_matrix(np.eye(2))
        with self.assertRaises(ValueError):
            live_extrinsics._quaternion_from_matrix(np.zeros((3, 2)))

    def test_transform_rpy_matches_geometry(self):
        xyz = np.array([1.5, -2.25, 0.75])
        rpy = (0.31, -0.22, 1.07)
        actual = live_extrinsics._transform(xyz, rpy=rpy)
        expected = core_geometry.make_se3(
            xyz, core_geometry.rpy_to_rot(*rpy))
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.0)
        self.assertEqual(actual.shape, (4, 4))
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_array_equal(actual[3], [0.0, 0.0, 0.0, 1.0])

    def test_transform_quaternion_matches_geometry(self):
        xyz = (-1.0, 0.5, 2.0)
        quaternion = (0.2, -0.1, 0.3, 0.9)
        actual = live_extrinsics._transform(
            xyz, quaternion_xyzw=quaternion)
        expected = core_geometry.make_se3(
            xyz, core_geometry.quat_to_rot(*quaternion))
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.0)

    def test_transform_rpy_takes_precedence_over_quaternion(self):
        actual = live_extrinsics._transform(
            [0.0, 0.0, 0.0],
            quaternion_xyzw=[0.0, 0.0, 1.0, 0.0],
            rpy=(0.0, 0.0, 0.0),
        )
        np.testing.assert_array_equal(actual[:3, :3], np.eye(3))

    def test_transform_rotation_and_identity_fallbacks(self):
        rotation = core_geometry.rpy_to_rot(0.1, 0.2, 0.3)
        from_rotation = live_extrinsics._transform(
            [0.0, 0.0, 0.0], rotation=rotation)
        np.testing.assert_array_equal(from_rotation[:3, :3], rotation)

        identity = live_extrinsics._transform([4.0, -5.0, 6.0])
        np.testing.assert_array_equal(identity[:3, :3], np.eye(3))
        np.testing.assert_array_equal(identity[:3, 3], [4.0, -5.0, 6.0])


# ---------------------------------------------------------------------------
# live_extrinsics: default paths and taxonomy-derived UGV priorities
# ---------------------------------------------------------------------------
class ExtrinsicsDefaultsAndPriorityTests(unittest.TestCase):
    def test_default_config_paths_exist(self):
        sensor_frames = live_extrinsics.default_sensor_frames()
        class_config = live_extrinsics.default_class_config()
        for path, expected_name in (
            (sensor_frames, "sensor_frames_low_alt.json"),
            (class_config, "semantic_classes_v1.json"),
        ):
            with self.subTest(path=str(path)):
                self.assertIsInstance(path, Path)
                self.assertEqual(path.name, expected_name)
                self.assertTrue(path.is_file(), f"missing default config: {path}")

    def test_priority_table_matches_taxonomy(self):
        taxonomy = load_taxonomy()
        table = live_extrinsics._UGV_LABEL_PRIORITY
        self.assertEqual(table.shape, (256,))
        self.assertEqual(table.dtype, np.int8)

        ignore_id = int(taxonomy.ignore_id)
        self.assertEqual(int(table[0]), 2)
        self.assertGreaterEqual(ignore_id, 0)
        self.assertLess(ignore_id, 256)
        self.assertEqual(int(table[ignore_id]), 2)
        self.assertEqual(int(table[1]), 1)  # road / ground band

        lethal_ids = []
        for semantic_class in taxonomy.classes:
            class_id = int(semantic_class.id)
            if class_id in (0, ignore_id):
                continue
            if semantic_class.traversable_prior.strip().lower() == "lethal":
                lethal_ids.append(class_id)
                self.assertEqual(
                    int(table[class_id]), 0,
                    f"lethal class {class_id} must have priority 0")
            else:
                self.assertEqual(
                    int(table[class_id]), 1,
                    f"non-lethal class {class_id} must have priority 1")
        self.assertTrue(lethal_ids, "taxonomy has no lethal class")

    def test_priority_table_is_derived_from_taxonomy_object(self):
        taxonomy = SimpleNamespace(
            ignore_id=250,
            classes=(
                SimpleNamespace(id=9, traversable_prior="LETHAL"),
                SimpleNamespace(id=10, traversable_prior="preferred"),
                SimpleNamespace(id=0, traversable_prior="lethal"),
                SimpleNamespace(id=250, traversable_prior="lethal"),
            ),
        )
        table = live_extrinsics._build_ugv_label_priority(taxonomy)
        self.assertEqual(int(table[9]), 0)
        self.assertEqual(int(table[10]), 1)
        self.assertEqual(int(table[0]), 2)
        self.assertEqual(int(table[250]), 2)
        self.assertEqual(int(table[200]), 1)


# ---------------------------------------------------------------------------
# live_extrinsics: UGV band extraction
# ---------------------------------------------------------------------------
class ExtractUgvBandPointsTests(unittest.TestCase):
    LETHAL_ID = 2    # building in the canonical taxonomy
    ROAD_ID = 1
    UNKNOWN_ID = 0

    def test_same_voxel_lethal_overrides_road_and_unknown(self):
        xyz = np.array([
            [0.01, 0.02, 0.0],
            [0.03, 0.04, 0.0],
            [0.05, 0.06, 0.0],
        ])
        labels = np.array(
            [self.ROAD_ID, self.LETHAL_ID, self.UNKNOWN_ID],
            dtype=np.uint8,
        )
        out_xyz, out_labels = live_extrinsics.extract_ugv_band_points(
            xyz, labels, voxel_m=0.10)
        self.assertEqual(out_xyz.shape, (1, 3))
        self.assertEqual(out_xyz.dtype, np.float32)
        self.assertEqual(out_labels.dtype, np.uint8)
        self.assertEqual(out_labels.tolist(), [self.LETHAL_ID])
        np.testing.assert_allclose(
            out_xyz[0], xyz[1].astype(np.float32))

    def test_same_voxel_road_overrides_unknown(self):
        xyz = np.array([
            [0.02, 0.02, 0.0],
            [0.04, 0.04, 0.0],
        ])
        labels = np.array([self.UNKNOWN_ID, self.ROAD_ID], dtype=np.uint8)
        out_xyz, out_labels = live_extrinsics.extract_ugv_band_points(
            xyz, labels, voxel_m=0.10)
        self.assertEqual(len(out_xyz), 1)
        self.assertEqual(out_labels.tolist(), [self.ROAD_ID])

    def test_band_filter_and_zero_voxel_passthrough(self):
        xyz = np.array([
            [0.0, 0.0, -2.0],
            [0.0, 0.0, -1.2],
            [0.0, 0.0, 2.3],
            [0.0, 0.0, 2.31],
            [np.nan, 0.0, 0.0],
        ])
        labels = np.arange(len(xyz), dtype=np.uint8)
        out_xyz, out_labels = live_extrinsics.extract_ugv_band_points(
            xyz, labels, z_min=-1.2, z_max=2.3, voxel_m=0.0)
        np.testing.assert_allclose(
            out_xyz, np.array([[0.0, 0.0, -1.2], [0.0, 0.0, 2.3]],
                              dtype=np.float32))
        np.testing.assert_array_equal(out_labels, np.array([1, 2],
                                                           dtype=np.uint8))

    def test_empty_input_returns_empty_arrays(self):
        out_xyz, out_labels = live_extrinsics.extract_ugv_band_points(
            np.empty((0, 3)), np.empty(0, dtype=np.uint8))
        self.assertEqual(out_xyz.shape, (0, 3))
        self.assertEqual(out_xyz.dtype, np.float32)
        self.assertEqual(out_labels.shape, (0,))
        self.assertEqual(out_labels.dtype, np.uint8)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            live_extrinsics.extract_ugv_band_points(
                np.zeros((3, 2)), np.zeros(3))
        with self.assertRaises(ValueError):
            live_extrinsics.extract_ugv_band_points(
                np.zeros((3, 3)), np.zeros(2))
        with self.assertRaises(ValueError):
            live_extrinsics.extract_ugv_band_points(
                np.zeros((1, 3)), [0], z_min=1.0, z_max=-1.0)
        with self.assertRaises(ValueError):
            live_extrinsics.extract_ugv_band_points(
                np.zeros((1, 3)), [0], voxel_m=float("inf"))
        with self.assertRaises(ValueError):
            live_extrinsics.extract_ugv_band_points(
                np.zeros((1, 3)), [0], z_min=float("nan"))


# ---------------------------------------------------------------------------
# live_extrinsics: dynamic-agent filtering / viz decimation / write gates
# ---------------------------------------------------------------------------
class FilterDynamicAgentPointsTests(unittest.TestCase):
    def test_removes_agent_body_but_keeps_ground_and_far_points(self):
        xyz = np.array([
            [5.0, 5.0, 0.0],   # ground under the agent: keep
            [5.2, 5.1, 0.8],   # body inside cylinder: remove
            [6.6, 5.0, 0.8],   # outside radius: keep
            [5.0, 5.0, 1.7],   # above the body band: keep
            [5.0, 5.0, 0.1],   # still ground, below z offset: keep
            [5.0, 5.0, 1.6],   # top of the body band: remove
        ])
        keep = live_extrinsics.filter_dynamic_agent_points(
            xyz, (5.0, 5.0, 0.0), radius_m=1.5)
        np.testing.assert_array_equal(
            keep, [True, False, True, True, True, False])

    def test_disabled_or_invalid_agent_keeps_everything(self):
        xyz = np.array([[0.0, 0.0, 0.5], [5.0, 5.0, 0.5]])
        np.testing.assert_array_equal(
            live_extrinsics.filter_dynamic_agent_points(
                xyz, None, radius_m=1.0),
            [True, True],
        )
        np.testing.assert_array_equal(
            live_extrinsics.filter_dynamic_agent_points(
                xyz, (0.0, 0.0, 0.0), radius_m=0.0),
            [True, True],
        )
        np.testing.assert_array_equal(
            live_extrinsics.filter_dynamic_agent_points(
                xyz, (np.nan, 0.0, 0.0), radius_m=1.0),
            [True, True],
        )

    def test_empty_cloud_returns_empty_mask(self):
        keep = live_extrinsics.filter_dynamic_agent_points(
            np.empty((0, 3)), (0.0, 0.0, 0.0), radius_m=1.0)
        self.assertEqual(keep.shape, (0,))
        self.assertEqual(keep.dtype, bool)


class DecimateVizCloudWithLabelsTests(unittest.TestCase):
    def _cloud(self, count=100):
        index = np.arange(count)
        xyz = np.column_stack((index, index * 2, -index)).astype(np.float64)
        colors = np.column_stack(
            (index % 256, (index * 3) % 256, (index * 7) % 256)
        ).astype(np.uint8)
        labels = (index % 256).astype(np.uint8)
        return xyz, colors, labels

    def test_labels_colors_and_points_stay_aligned(self):
        xyz, colors, labels = self._cloud(100)
        indices = np.linspace(0, len(xyz) - 1, 10, dtype=np.int64)
        out_xyz, out_colors, out_labels = (
            live_extrinsics.decimate_viz_cloud_with_labels(
                xyz, colors, labels, max_points=10))
        self.assertEqual(len(out_xyz), 10)
        np.testing.assert_array_equal(out_xyz, xyz[indices])
        np.testing.assert_array_equal(out_colors, colors[indices])
        np.testing.assert_array_equal(out_labels, labels[indices])

    def test_limit_disabled_returns_original_objects(self):
        xyz, colors, labels = self._cloud(10)
        out_xyz, out_colors, out_labels = (
            live_extrinsics.decimate_viz_cloud_with_labels(
                xyz, colors, labels, max_points=0))
        self.assertIs(out_xyz, xyz)
        self.assertIs(out_colors, colors)
        self.assertIs(out_labels, labels)

        out_xyz, out_colors, out_labels = (
            live_extrinsics.decimate_viz_cloud_with_labels(
                xyz, colors, labels, max_points=10))
        self.assertIs(out_xyz, xyz)
        self.assertIs(out_colors, colors)
        self.assertIs(out_labels, labels)

    def test_none_labels_are_preserved(self):
        xyz, colors, _ = self._cloud(100)
        out_xyz, out_colors, out_labels = (
            live_extrinsics.decimate_viz_cloud_with_labels(
                xyz, colors, None, max_points=10))
        self.assertEqual(len(out_xyz), 10)
        self.assertIsNone(out_labels)
        np.testing.assert_array_equal(out_colors, colors[np.linspace(
            0, len(colors) - 1, 10, dtype=np.int64)])

    def test_invalid_label_length_raises(self):
        xyz, colors, _ = self._cloud(10)
        with self.assertRaises(ValueError):
            live_extrinsics.decimate_viz_cloud_with_labels(
                xyz, colors, np.zeros(9, dtype=np.uint8), max_points=5)


class ScanGroundSanityTests(unittest.TestCase):
    def test_empty_and_small_scans_are_accepted(self):
        self.assertEqual(
            live_extrinsics.check_scan_ground_sanity(np.empty((0, 3))),
            (True, ""),
        )
        small = np.tile([0.0, 0.0, -2.0], (49, 1))
        self.assertEqual(
            live_extrinsics.check_scan_ground_sanity(small), (True, ""))
        bad_shape = np.zeros((100, 2))
        self.assertEqual(
            live_extrinsics.check_scan_ground_sanity(bad_shape), (True, ""))

    def test_mostly_underground_scan_is_rejected(self):
        points = np.zeros((100, 3), dtype=np.float64)
        points[:21, 2] = -2.0
        ok, reason = live_extrinsics.check_scan_ground_sanity(points)
        self.assertFalse(ok)
        self.assertIn("underground_frac", reason)

    def test_threshold_is_strictly_greater_than(self):
        points = np.zeros((100, 3), dtype=np.float64)
        points[:20, 2] = -2.0
        self.assertEqual(
            live_extrinsics.check_scan_ground_sanity(points), (True, ""))
        points[20, 2] = -2.0
        ok, _ = live_extrinsics.check_scan_ground_sanity(points)
        self.assertFalse(ok)

    def test_custom_floor_and_fraction(self):
        points = np.tile([0.0, 0.0, -2.0], (100, 1))
        self.assertEqual(
            live_extrinsics.check_scan_ground_sanity(
                points, min_z_m=-3.0, max_underground_frac=0.1),
            (True, ""),
        )
        ok, reason = live_extrinsics.check_scan_ground_sanity(
            points, min_z_m=-1.1, max_underground_frac=0.9)
        self.assertFalse(ok)
        self.assertIn("below z=", reason)


class MotionWriteGateTests(unittest.TestCase):
    IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])

    def test_steady_pose_passes(self):
        ok, reason = live_extrinsics.check_motion_write_gate(
            0, self.IDENTITY, 100_000_000, self.IDENTITY,
            max_angular_vel_rad_s=1.0, max_tilt_deg=30.0)
        self.assertTrue(ok)
        self.assertEqual(reason, "")

    def test_large_body_tilt_is_rejected(self):
        quaternion = live_extrinsics._quaternion_from_euler(1.2, 0.0, 0.0)
        ok, reason = live_extrinsics.check_motion_write_gate(
            None, None, 0, quaternion,
            max_angular_vel_rad_s=0.0, max_tilt_deg=30.0)
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("tilt="))

    def test_sensor_mount_tilt_is_compensated(self):
        angle = math.radians(20.0)
        quaternion = live_extrinsics._quaternion_from_euler(0.0, angle, 0.0)
        r_base_sensor = core_geometry.rpy_to_rot(0.0, angle, 0.0)
        ok, reason = live_extrinsics.check_motion_write_gate(
            None, None, 0, quaternion,
            max_angular_vel_rad_s=0.0, max_tilt_deg=5.0,
            check_tilt=True, r_base_sensor=r_base_sensor)
        self.assertTrue(ok, reason)

    def test_fast_rotation_is_rejected(self):
        quaternion = live_extrinsics._quaternion_from_euler(
            0.0, 0.0, math.pi / 2.0)
        ok, reason = live_extrinsics.check_motion_write_gate(
            0, self.IDENTITY, 100_000_000, quaternion,
            max_angular_vel_rad_s=1.0, max_tilt_deg=0.0)
        self.assertFalse(ok)
        self.assertIn("omega=", reason)
        self.assertIn("rad/s", reason)

    def test_out_of_window_dt_bypasses_angular_gate(self):
        quaternion = live_extrinsics._quaternion_from_euler(
            0.0, 0.0, math.pi / 2.0)
        for dt_ns in (1_000_000, 2_000_000_000):
            with self.subTest(dt_ns=dt_ns):
                ok, _ = live_extrinsics.check_motion_write_gate(
                    0, self.IDENTITY, dt_ns, quaternion,
                    max_angular_vel_rad_s=1.0, max_tilt_deg=0.0)
                self.assertTrue(ok)

    def test_missing_previous_pose_skips_angular_gate(self):
        quaternion = live_extrinsics._quaternion_from_euler(
            0.0, 0.0, math.pi / 2.0)
        ok, _ = live_extrinsics.check_motion_write_gate(
            0, None, 100_000_000, quaternion,
            max_angular_vel_rad_s=1.0, max_tilt_deg=0.0)
        self.assertTrue(ok)

    def test_zero_quaternion_is_accepted(self):
        ok, _ = live_extrinsics.check_motion_write_gate(
            0, self.IDENTITY, 100_000_000, [0.0, 0.0, 0.0, 0.0],
            max_angular_vel_rad_s=1.0, max_tilt_deg=30.0)
        self.assertTrue(ok)

    def test_tilt_gate_can_be_disabled(self):
        quaternion = live_extrinsics._quaternion_from_euler(1.4, 0.0, 0.0)
        ok, _ = live_extrinsics.check_motion_write_gate(
            None, None, 0, quaternion,
            max_angular_vel_rad_s=0.0, max_tilt_deg=30.0,
            check_tilt=False)
        self.assertTrue(ok)
        ok, _ = live_extrinsics.check_motion_write_gate(
            None, None, 0, quaternion,
            max_angular_vel_rad_s=0.0, max_tilt_deg=0.0)
        self.assertTrue(ok)


# ---------------------------------------------------------------------------
# live_map_engine: voxel-key packing and index builders
# ---------------------------------------------------------------------------
class MapEnginePackVoxelKeysTests(unittest.TestCase):
    def test_in_range_keys_match_core_geometry(self):
        keys = np.array([
            [-(1 << 20), -(1 << 20), -(1 << 20)],
            [(1 << 20) - 1, (1 << 20) - 1, (1 << 20) - 1],
            [0, 0, 0],
            [-1, 2, -3],
            [100, -200, 300],
        ], dtype=np.int64)
        expected = core_geometry.pack_voxel_keys(
            keys[:, 0], keys[:, 1], keys[:, 2]).tolist()
        actual = live_map_engine._pack_voxel_keys(keys)
        self.assertEqual(actual, expected)
        for value in actual:
            self.assertIsInstance(value, int)

    def test_out_of_range_falls_back_to_int_tuples(self):
        keys = np.array([
            [1 << 20, 0, 0],
            [0, -(1 << 20) - 1, 0],
            [-3, 4, 5],
        ], dtype=np.int64)
        actual = live_map_engine._pack_voxel_keys(keys)
        expected = [
            (1 << 20, 0, 0),
            (0, -(1 << 20) - 1, 0),
            (-3, 4, 5),
        ]
        self.assertEqual(actual, expected)
        for value in actual:
            self.assertIsInstance(value, tuple)
            self.assertEqual(len(value), 3)

    def test_empty_array_returns_empty_list(self):
        self.assertEqual(
            live_map_engine._pack_voxel_keys(
                np.empty((0, 3), dtype=np.int64)),
            [],
        )


class MapEngineSpatialIndexTests(unittest.TestCase):
    def test_build_spatial_buckets_groups_rows_by_tile(self):
        rows = np.array([
            [0.0, 0.0, 0.0],    # (0, 0)
            [1.0, 1.0, 0.0],    # (0, 0)
            [8.0, 8.0, 0.0],    # (1, 1)
            [-0.1, -0.1, 0.0],  # (-1, -1)
            [7.9, 7.9, 0.0],    # (0, 0)
        ])
        buckets = live_map_engine.build_spatial_buckets(rows, tile_m=8.0)
        self.assertEqual(set(buckets), {(0, 0), (1, 1), (-1, -1)})
        for chunks in buckets.values():
            self.assertIsInstance(chunks, list)
            self.assertTrue(chunks)
            for chunk in chunks:
                self.assertEqual(chunk.ndim, 1)
                self.assertEqual(chunk.dtype, np.int64)

        def rows_for(key):
            return sorted(
                np.concatenate(buckets[key]).astype(np.int64).tolist())

        self.assertEqual(rows_for((0, 0)), [0, 1, 4])
        self.assertEqual(rows_for((1, 1)), [2])
        self.assertEqual(rows_for((-1, -1)), [3])

    def test_build_spatial_buckets_empty_and_invalid(self):
        self.assertEqual(
            live_map_engine.build_spatial_buckets(np.empty((0, 3))), {})
        with self.assertRaises(ValueError):
            live_map_engine.build_spatial_buckets(np.zeros(3))
        with self.assertRaises(ValueError):
            live_map_engine.build_spatial_buckets(np.zeros((3, 1)))

    def test_build_voxel_index_maps_packed_keys_to_rows(self):
        keys = np.array([
            [0, 0, 0],
            [1, 2, 3],
            [-5, -5, -5],
        ], dtype=np.int64)
        index = live_map_engine.build_voxel_index(keys)
        packed = core_geometry.pack_voxel_keys(
            keys[:, 0], keys[:, 1], keys[:, 2]).tolist()
        self.assertEqual(len(index), len(keys))
        for row, key in enumerate(packed):
            self.assertEqual(index[key], row)

    def test_build_voxel_index_handles_fallback_and_empty(self):
        index = live_map_engine.build_voxel_index(
            np.array([[1 << 20, 0, 0]], dtype=np.int64))
        self.assertEqual(index, {(1 << 20, 0, 0): 0})
        self.assertEqual(
            live_map_engine.build_voxel_index(
                np.empty((0, 3), dtype=np.int64)),
            {},
        )


# ---------------------------------------------------------------------------
# live_ros_codecs: pure decoders with SimpleNamespace stubs
# ---------------------------------------------------------------------------
class RosCodecDecodeTests(unittest.TestCase):
    @staticmethod
    def _xyz_fields(offsets=(0, 4, 8)):
        return [
            SimpleNamespace(name=name, offset=offset, datatype=7)
            for name, offset in zip(("x", "y", "z"), offsets)
        ]

    def test_pointcloud2_to_xyz_reads_rows_and_columns(self):
        rows = np.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
        ], dtype="<f4")
        message = SimpleNamespace(
            width=2,
            height=2,
            is_bigendian=False,
            fields=self._xyz_fields(),
            point_step=12,
            row_step=24,
            data=rows.tobytes(),
        )
        xyz = live_ros_codecs.pointcloud2_to_xyz(message)
        self.assertEqual(xyz.shape, (4, 3))
        self.assertEqual(xyz.dtype, np.float64)
        np.testing.assert_allclose(xyz, rows.astype(np.float64))

    def test_pointcloud2_to_xyz_honours_padded_point_step(self):
        rows = np.array([
            [1.0, 2.0, 3.0, 0.0],
            [4.0, 5.0, 6.0, 0.0],
        ], dtype="<f4")
        message = SimpleNamespace(
            width=2,
            height=1,
            is_bigendian=False,
            fields=self._xyz_fields() + [
                SimpleNamespace(name="rgb", offset=12, datatype=7)],
            point_step=16,
            row_step=32,
            data=rows.tobytes(),
        )
        xyz = live_ros_codecs.pointcloud2_to_xyz(message)
        np.testing.assert_allclose(
            xyz, np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    def test_pointcloud2_to_xyz_filters_non_finite_points(self):
        rows = np.array([
            [1.0, 2.0, np.nan],
            [4.0, 5.0, 6.0],
            [np.inf, 0.0, 0.0],
        ], dtype="<f4")
        message = SimpleNamespace(
            width=3,
            height=1,
            is_bigendian=False,
            fields=self._xyz_fields(),
            point_step=12,
            row_step=36,
            data=rows.tobytes(),
        )
        xyz = live_ros_codecs.pointcloud2_to_xyz(message)
        np.testing.assert_allclose(xyz, [[4.0, 5.0, 6.0]])

    def test_pointcloud2_to_xyz_supports_big_endian(self):
        rows = np.array([[1.5, -2.5, 3.5]], dtype=">f4")
        message = SimpleNamespace(
            width=1,
            height=1,
            is_bigendian=True,
            fields=self._xyz_fields(),
            point_step=12,
            row_step=12,
            data=rows.tobytes(),
        )
        xyz = live_ros_codecs.pointcloud2_to_xyz(message)
        np.testing.assert_allclose(xyz, [[1.5, -2.5, 3.5]])

    def test_pointcloud2_to_xyz_empty_and_invalid(self):
        empty = SimpleNamespace(width=0, height=1)
        xyz = live_ros_codecs.pointcloud2_to_xyz(empty)
        self.assertEqual(xyz.shape, (0, 3))
        self.assertEqual(xyz.dtype, np.float64)

        missing_y = SimpleNamespace(
            width=1,
            height=1,
            is_bigendian=False,
            fields=[SimpleNamespace(name="x", offset=0, datatype=7),
                    SimpleNamespace(name="z", offset=8, datatype=7)],
            point_step=12,
            row_step=12,
            data=np.zeros(1, dtype="<f4").tobytes(),
        )
        with self.assertRaises(ValueError):
            live_ros_codecs.pointcloud2_to_xyz(missing_y)

        bad_datatype = SimpleNamespace(
            width=1,
            height=1,
            is_bigendian=False,
            fields=[SimpleNamespace(name="x", offset=0, datatype=99),
                    SimpleNamespace(name="y", offset=4, datatype=7),
                    SimpleNamespace(name="z", offset=8, datatype=7)],
            point_step=12,
            row_step=12,
            data=np.zeros(3, dtype="<f4").tobytes(),
        )
        with self.assertRaises(ValueError):
            live_ros_codecs.pointcloud2_to_xyz(bad_datatype)

    def test_image_to_mono8_honours_row_step(self):
        data = np.array([
            [1, 2, 3, 99],
            [4, 5, 6, 99],
        ], dtype=np.uint8)
        message = SimpleNamespace(
            encoding="mono8",
            width=3,
            height=2,
            step=4,
            data=data.tobytes(),
        )
        image = live_ros_codecs.image_to_mono8(message)
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue(image.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(
            image, np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8))

    def test_image_to_mono8_accepts_8uc1_alias(self):
        data = np.arange(6, dtype=np.uint8).reshape(2, 3)
        message = SimpleNamespace(
            encoding="8UC1",
            width=3,
            height=2,
            step=3,
            data=data.tobytes(),
        )
        np.testing.assert_array_equal(
            live_ros_codecs.image_to_mono8(message), data)

    def test_image_to_mono8_rejects_bad_encoding_and_step(self):
        data = np.zeros(6, dtype=np.uint8)
        with self.assertRaises(ValueError):
            live_ros_codecs.image_to_mono8(SimpleNamespace(
                encoding="rgb8", width=3, height=2, step=3,
                data=data.tobytes()))
        with self.assertRaises(ValueError):
            live_ros_codecs.image_to_mono8(SimpleNamespace(
                encoding="mono8", width=3, height=2, step=2,
                data=data.tobytes()))


# ---------------------------------------------------------------------------
# live_ros_codecs: fake sensor_msgs.msg for the labeled PointCloud2 builder
# ---------------------------------------------------------------------------
class _FakePointField:
    INT8 = 1
    UINT8 = 2
    INT16 = 3
    UINT16 = 4
    INT32 = 5
    UINT32 = 6
    FLOAT32 = 7
    FLOAT64 = 8

    def __init__(self, name="", offset=0, datatype=0, count=0):
        self.name = name
        self.offset = offset
        self.datatype = datatype
        self.count = count


class _FakeHeader:
    def __init__(self):
        self.stamp = None
        self.frame_id = ""


class _FakePointCloud2:
    def __init__(self):
        self.header = _FakeHeader()
        self.height = 0
        self.width = 0
        self.fields = []
        self.is_bigendian = False
        self.point_step = 0
        self.row_step = 0
        self.data = b""
        self.is_dense = False


class LabeledPointcloudBuilderTests(unittest.TestCase):
    def setUp(self):
        sensor_msgs = types.ModuleType("sensor_msgs")
        msg = types.ModuleType("sensor_msgs.msg")
        msg.PointField = _FakePointField
        msg.PointCloud2 = _FakePointCloud2
        sensor_msgs.msg = msg
        patcher = mock.patch.dict(
            sys.modules,
            {"sensor_msgs": sensor_msgs, "sensor_msgs.msg": msg},
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_default_layout_is_compact_and_zero_padded(self):
        xyz = np.array([
            [1.25, -2.5, 3.75],
            [-4.0, 5.5, -6.25],
        ], dtype=np.float32)
        labels = np.array([1, 7], dtype=np.uint8)
        stamp = SimpleNamespace(secs=10, nsecs=20)
        message = live_ros_codecs._make_labeled_pointcloud2(
            xyz, labels, stamp=stamp, frame_id="map")

        self.assertIs(message.header.stamp, stamp)
        self.assertEqual(message.header.frame_id, "map")
        self.assertEqual(message.height, 1)
        self.assertEqual(message.width, 2)
        self.assertEqual(message.point_step, 16)
        self.assertEqual(message.row_step, 32)
        self.assertFalse(message.is_bigendian)
        self.assertTrue(message.is_dense)

        self.assertEqual(
            [field.name for field in message.fields],
            ["x", "y", "z", "label"],
        )
        self.assertEqual(
            [field.offset for field in message.fields], [0, 4, 8, 12])
        self.assertEqual(
            [field.datatype for field in message.fields],
            [_FakePointField.FLOAT32, _FakePointField.FLOAT32,
             _FakePointField.FLOAT32, _FakePointField.UINT8],
        )

        raw = np.frombuffer(message.data, dtype=np.uint8).reshape(-1, 16)
        np.testing.assert_array_equal(raw.shape, (2, 16))
        np.testing.assert_array_equal(
            raw[:, 13:16], np.zeros((2, 3), dtype=np.uint8))
        np.testing.assert_array_equal(raw[:, 12], labels)
        decoded = np.ascontiguousarray(raw[:, :12]).view("<f4").reshape(-1, 3)
        np.testing.assert_array_equal(decoded, xyz)

    def test_empty_compact_cloud(self):
        message = live_ros_codecs._make_labeled_pointcloud2(
            np.empty((0, 3), dtype=np.float32),
            np.empty(0, dtype=np.uint8),
            stamp=1,
        )
        self.assertEqual(message.width, 0)
        self.assertEqual(message.row_step, 0)
        self.assertEqual(message.data, b"")
        self.assertEqual(
            [field.name for field in message.fields],
            ["x", "y", "z", "label"],
        )
        raw = np.frombuffer(message.data, dtype=np.uint8).reshape(-1, 16)
        self.assertEqual(raw.shape, (0, 16))

    def test_confidence_and_source_payload_matches_core_codec(self):
        xyz = np.array([
            [1.0, 2.0, 3.0],
            [-4.5, 5.25, -6.75],
            [7.0, -8.0, 9.0],
        ], dtype=np.float32)
        labels = np.array([1, 2, 7], dtype=np.uint8)
        confidence = np.array([0.0, 0.5, 1.0], dtype=np.float32)
        source = np.array([1, 2, 3], dtype=np.uint8)

        message = live_ros_codecs._make_labeled_pointcloud2(
            xyz, labels, stamp=123, confidence=confidence, source=source)
        expected = core_geometry.pack_semantic_points_bytes(
            xyz, labels, confidence=confidence, source=source)

        self.assertIsInstance(message.data, bytes)
        self.assertEqual(message.data, expected)
        self.assertEqual(message.point_step, 16)
        self.assertEqual(message.row_step, 48)
        self.assertEqual(
            [field.name for field in message.fields],
            ["x", "y", "z", "label", "confidence", "source"],
        )
        self.assertEqual(
            [field.offset for field in message.fields],
            [0, 4, 8, 12, 13, 14],
        )
        self.assertEqual(
            [field.datatype for field in message.fields],
            [_FakePointField.FLOAT32, _FakePointField.FLOAT32,
             _FakePointField.FLOAT32, _FakePointField.UINT8,
             _FakePointField.UINT8, _FakePointField.UINT8],
        )

        raw = np.frombuffer(message.data, dtype=np.uint8).reshape(-1, 16)
        np.testing.assert_array_equal(
            raw[:, 13], np.rint(confidence * 255.0).astype(np.uint8))
        np.testing.assert_array_equal(raw[:, 14], source)
        np.testing.assert_array_equal(
            raw[:, 15], np.zeros(3, dtype=np.uint8))
        decoded = np.ascontiguousarray(raw[:, :12]).view("<f4").reshape(-1, 3)
        np.testing.assert_array_equal(decoded, xyz)

    def test_source_alone_uses_full_confidence(self):
        xyz = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        labels = np.array([5], dtype=np.uint8)
        source = np.array([2], dtype=np.uint8)
        message = live_ros_codecs._make_labeled_pointcloud2(
            xyz, labels, stamp=0, source=source)
        expected = core_geometry.pack_semantic_points_bytes(
            xyz, labels, confidence=None, source=source)
        self.assertEqual(message.data, expected)
        self.assertEqual(len(message.fields), 6)

    def test_invalid_xyz_or_labels_raise(self):
        with self.assertRaises(ValueError):
            live_ros_codecs._make_labeled_pointcloud2(
                np.zeros((2, 2), dtype=np.float32), [1, 2], stamp=0)
        with self.assertRaises(ValueError):
            live_ros_codecs._make_labeled_pointcloud2(
                np.zeros((2, 3), dtype=np.float32), [1, 2, 3], stamp=0)


if __name__ == "__main__":
    unittest.main()