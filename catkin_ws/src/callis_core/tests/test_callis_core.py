"""Unit tests for the Layer 0 ``callis_core`` package.

The suite covers three pure-Python modules and requires only NumPy (plus
PyYAML, which ``callis_core.taxonomy`` itself requires):

* ``callis_core.taxonomy`` -- YAML loading, colour parsing, palette LUT and
  unknown-ID behaviour.
* ``callis_core.geometry`` -- angle wrapping, SO(3)/SE(3) conversions, voxel
  key packing and the canonical 16-byte semantic-point codec.
* ``callis_core.contracts`` -- schema-versioned mission/status/map contracts
  and their JSON round-trips.

Run with::

    python3 -m unittest discover -s catkin_ws/src/callis_core/tests -v
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import struct
import sys
import unittest

import numpy as np

# Only fall back to the in-tree sources when the package is not installed
# (e.g. running straight from a checkout without ``catkin build``).
try:  # pragma: no cover - depends on the environment
    import callis_core  # noqa: F401
except ImportError:  # pragma: no cover - depends on the environment
    _SRC_DIR = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
    )
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)

from callis_core import contracts, geometry, taxonomy
from callis_core.contracts import (
    FRAME_LIDAR,
    FRAME_MAP,
    FRAME_RGB_OPTICAL,
    FRAME_UAV_BASE,
    FRAME_UGV_BASE,
    SCHEMA_VERSION,
    SOURCE_BOTH,
    SOURCE_UAV,
    SOURCE_UGV,
    AgentStatus,
    KeyframePoseItem,
    MissionCmd,
    SemanticMapMeta,
    TraversabilityGridSpec,
)


def _assert_angles_close(testcase: unittest.TestCase, actual: float, expected: float) -> None:
    """Compare two angles modulo 2*pi (so -pi and +pi compare equal)."""

    delta = math.atan2(math.sin(actual - expected), math.cos(actual - expected))
    testcase.assertLess(abs(delta), 1e-9, "angles differ: {} vs {}".format(actual, expected))


class TaxonomyTest(unittest.TestCase):
    """``callis_core.taxonomy`` behaviour against the shipped YAML."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.taxonomy = taxonomy.load_taxonomy()

    def test_default_path_exists(self) -> None:
        path = taxonomy.default_taxonomy_path()
        self.assertTrue(path.is_file(), "missing default taxonomy: {}".format(path))
        self.assertEqual(path.name, "taxonomy.yaml")

    def test_load_default_yaml(self) -> None:
        loaded = self.taxonomy
        self.assertEqual(loaded.schema_version, 1)
        self.assertEqual(loaded.ignore_id, 255)
        self.assertEqual(len(loaded.classes), 9)
        self.assertEqual(
            [semantic_class.id for semantic_class in loaded.classes],
            list(range(9)),
        )
        self.assertEqual(loaded.by_id(1).key, "road")
        self.assertEqual(loaded.by_key("building").id, 2)
        self.assertEqual(loaded.by_id(1).name_en, "Road")
        self.assertEqual(loaded.by_id(4).name_zh, "草地")

    def test_default_taxonomy_is_cached(self) -> None:
        self.assertIs(taxonomy.load_taxonomy(), taxonomy.load_taxonomy())

    def test_parse_hex_color(self) -> None:
        self.assertEqual(taxonomy.parse_hex_color("#3B82F6"), (59, 130, 246))
        self.assertEqual(taxonomy.parse_hex_color("3B82F6"), (59, 130, 246))
        self.assertEqual(taxonomy.parse_hex_color("  #ffffff  "), (255, 255, 255))
        self.assertEqual(taxonomy.parse_hex_color("#000000"), (0, 0, 0))

    def test_parse_hex_color_rejects_bad_input(self) -> None:
        for bad in ("", "#", "#FFF", "#GGGGGG", "blue", "#1234567"):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    taxonomy.parse_hex_color(bad)
        with self.assertRaises(TypeError):
            taxonomy.parse_hex_color(0x3B82F6)  # type: ignore[arg-type]

    def test_palette_lut_shape_and_values(self) -> None:
        lut = self.taxonomy.palette_lut()
        self.assertIsInstance(lut, np.ndarray)
        self.assertEqual(lut.shape, (256, 3))
        self.assertEqual(lut.dtype, np.uint8)

        self.assertEqual(tuple(int(channel) for channel in lut[0]), (100, 116, 139))
        self.assertEqual(tuple(int(channel) for channel in lut[1]), (59, 130, 246))
        self.assertEqual(tuple(int(channel) for channel in lut[2]), (233, 162, 59))
        for semantic_class in self.taxonomy.classes:
            self.assertEqual(
                tuple(int(channel) for channel in lut[semantic_class.id]),
                semantic_class.color_rgb,
                "LUT colour mismatch for class {!r}".format(semantic_class.key),
            )

    def test_palette_lut_unknown_ids_are_black(self) -> None:
        lut = self.taxonomy.palette_lut()
        for unused_id in (9, 100, 254, self.taxonomy.ignore_id):
            self.assertEqual(tuple(int(channel) for channel in lut[unused_id]), (0, 0, 0))

    def test_palette_lut_custom_size(self) -> None:
        lut = self.taxonomy.palette_lut(size=4)
        self.assertEqual(lut.shape, (4, 3))
        self.assertEqual(tuple(int(channel) for channel in lut[3]), (22, 134, 93))
        with self.assertRaises(ValueError):
            self.taxonomy.palette_lut(size=0)
        with self.assertRaises(TypeError):
            self.taxonomy.palette_lut(size=256.0)  # type: ignore[arg-type]

    def test_unknown_class_id_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.taxonomy.by_id(200)
        with self.assertRaises(KeyError):
            self.taxonomy.by_id(self.taxonomy.ignore_id)
        with self.assertRaises(KeyError):
            self.taxonomy.by_key("not_a_class")

    def test_class_metadata(self) -> None:
        road = self.taxonomy.by_key("road")
        self.assertTrue(road.trainable)
        self.assertEqual(road.traversable_prior, "preferred")
        self.assertEqual(road.color_hex, "#3B82F6")
        self.assertEqual(road.color_rgb, (59, 130, 246))

        unknown = self.taxonomy.by_key("unknown")
        self.assertFalse(unknown.trainable)
        self.assertEqual(unknown.traversable_prior, "unknown")
        self.assertEqual(self.taxonomy.color_rgb(1), (59, 130, 246))
        self.assertEqual(self.taxonomy.name_en(2), "Building")


class GeometryAngleTest(unittest.TestCase):
    def test_wrap_angle_interior_values(self) -> None:
        for angle in (0.0, 0.25, -0.25, 1.0, -1.0, 3.0, -3.0):
            with self.subTest(angle=angle):
                wrapped = geometry.wrap_angle(angle)
                self.assertGreaterEqual(wrapped, -math.pi)
                self.assertLess(wrapped, math.pi)
                self.assertAlmostEqual(wrapped, angle, places=12)

    def test_wrap_angle_edges(self) -> None:
        # The implementation uses a half-open [-pi, pi) interval.
        self.assertEqual(geometry.wrap_angle(0.0), 0.0)
        self.assertEqual(geometry.wrap_angle(math.pi), -math.pi)
        self.assertEqual(geometry.wrap_angle(-math.pi), -math.pi)
        _assert_angles_close(self, geometry.wrap_angle(3.0 * math.pi), math.pi)
        _assert_angles_close(self, geometry.wrap_angle(math.pi + 0.1), -math.pi + 0.1)
        _assert_angles_close(self, geometry.wrap_angle(-3.0 * math.pi / 2.0), math.pi / 2.0)
        _assert_angles_close(self, geometry.wrap_angle(5.0 * math.pi), math.pi)

    def test_wrap_angle_is_idempotent(self) -> None:
        for angle in (-10.0, -math.pi, -1.0, 1.0, math.pi, 10.0):
            once = geometry.wrap_angle(angle)
            self.assertEqual(geometry.wrap_angle(once), once)


class GeometryRotationTest(unittest.TestCase):
    def _assert_rotation(self, rot: np.ndarray) -> None:
        self.assertEqual(rot.shape, (3, 3))
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=12)

    def test_rpy_zero_is_identity(self) -> None:
        np.testing.assert_allclose(geometry.rpy_to_rot(0.0, 0.0, 0.0), np.eye(3))

    def test_rpy_single_axis(self) -> None:
        # 90 deg yaw maps +x onto +y.
        np.testing.assert_allclose(
            geometry.rpy_to_rot(0.0, 0.0, math.pi / 2.0) @ np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            atol=1e-12,
        )
        # 90 deg roll maps +y onto +z.
        np.testing.assert_allclose(
            geometry.rpy_to_rot(math.pi / 2.0, 0.0, 0.0) @ np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            atol=1e-12,
        )
        # 90 deg pitch maps +z onto +x.
        np.testing.assert_allclose(
            geometry.rpy_to_rot(0.0, math.pi / 2.0, 0.0) @ np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
            atol=1e-12,
        )

    def test_rpy_is_orthonormal(self) -> None:
        self._assert_rotation(geometry.rpy_to_rot(0.31, -0.47, 1.23))

    def test_rpy_composition_order_is_zyx(self) -> None:
        roll, pitch, yaw = 0.2, -0.35, 0.9
        expected = (
            geometry.rpy_to_rot(0.0, 0.0, yaw)
            @ geometry.rpy_to_rot(0.0, pitch, 0.0)
            @ geometry.rpy_to_rot(roll, 0.0, 0.0)
        )
        np.testing.assert_allclose(
            geometry.rpy_to_rot(roll, pitch, yaw), expected, atol=1e-12
        )

    def test_quat_to_rot_identity_and_normalisation(self) -> None:
        np.testing.assert_allclose(
            geometry.quat_to_rot(0.0, 0.0, 0.0, 1.0), np.eye(3), atol=1e-12
        )
        # Non-unit input is normalised before conversion.
        np.testing.assert_allclose(
            geometry.quat_to_rot(0.0, 0.0, 0.0, 2.0), np.eye(3), atol=1e-12
        )

    def test_quat_to_rot_yaw(self) -> None:
        half = math.pi / 4.0
        quat = (0.0, 0.0, math.sin(half), math.cos(half))
        np.testing.assert_allclose(
            geometry.quat_to_rot(*quat),
            geometry.rpy_to_rot(0.0, 0.0, math.pi / 2.0),
            atol=1e-12,
        )

    def test_quat_to_rot_rejects_zero_quaternion(self) -> None:
        with self.assertRaises(ValueError):
            geometry.quat_to_rot(0.0, 0.0, 0.0, 0.0)

    def test_rot_to_quat_produces_unit_xyzw_with_positive_w(self) -> None:
        quat = geometry.rot_to_quat(geometry.rpy_to_rot(0.0, 0.0, math.pi / 2.0))
        self.assertEqual(len(quat), 4)
        self.assertAlmostEqual(float(np.linalg.norm(quat)), 1.0, places=12)
        self.assertGreaterEqual(quat[3], 0.0)
        np.testing.assert_allclose(
            quat, (0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)), atol=1e-12
        )

    def test_rotation_round_trips(self) -> None:
        for roll, pitch, yaw in (
            (0.0, 0.0, 0.0),
            (0.0, 0.0, math.pi / 2.0),
            (math.pi / 2.0, 0.0, 0.0),
            (0.0, -math.pi / 3.0, 0.0),
            (0.31, -0.47, 1.23),
            (-1.1, 0.85, -2.4),
        ):
            with self.subTest(rpy=(roll, pitch, yaw)):
                rot = geometry.rpy_to_rot(roll, pitch, yaw)
                quat = geometry.rot_to_quat(rot)
                np.testing.assert_allclose(
                    geometry.quat_to_rot(*quat), rot, atol=1e-12
                )

    def test_quat_round_trip_matches_source(self) -> None:
        quat = (0.121, -0.303, 0.404, 0.855)
        quat = tuple(component / np.linalg.norm(quat) for component in quat)
        recovered = geometry.rot_to_quat(geometry.quat_to_rot(*quat))
        # q and -q encode the same rotation; rot_to_quat canonicalises qw >= 0.
        if sum(a * b for a, b in zip(quat, recovered)) < 0.0:
            quat = tuple(-component for component in quat)
        np.testing.assert_allclose(recovered, quat, atol=1e-12)


class GeometrySe3Test(unittest.TestCase):
    def test_make_se3_layout(self) -> None:
        transform = geometry.make_se3(
            np.array([1.0, 2.0, 3.0]), geometry.rpy_to_rot(0.1, 0.2, 0.3)
        )
        self.assertEqual(transform.shape, (4, 4))
        self.assertEqual(transform.dtype, np.float64)
        np.testing.assert_allclose(transform[:3, :3], geometry.rpy_to_rot(0.1, 0.2, 0.3))
        np.testing.assert_allclose(transform[:3, 3], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(transform[3, :], [0.0, 0.0, 0.0, 1.0])

    def test_make_se3_accepts_tuple_translation(self) -> None:
        transform = geometry.make_se3((4.0, 5.0, 6.0), np.eye(3))
        np.testing.assert_allclose(transform[:3, 3], [4.0, 5.0, 6.0])

    def test_make_se3_rejects_bad_shapes(self) -> None:
        with self.assertRaises(ValueError):
            geometry.make_se3(np.zeros(2), np.eye(3))
        with self.assertRaises(ValueError):
            geometry.make_se3(np.zeros(3), np.eye(2))

    def test_se3_inverse_is_identity(self) -> None:
        for translation, rpy in (
            ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            ((1.0, 2.0, 3.0), (0.1, 0.2, 0.3)),
            ((-4.5, 0.25, 9.0), (1.0, -0.4, 2.2)),
        ):
            with self.subTest(xyz=translation, rpy=rpy):
                transform = geometry.make_se3(
                    np.array(translation), geometry.rpy_to_rot(*rpy)
                )
                inverse = geometry.se3_inverse(transform)
                np.testing.assert_allclose(
                    transform @ inverse, np.eye(4), atol=1e-12
                )
                np.testing.assert_allclose(
                    inverse @ transform, np.eye(4), atol=1e-12
                )
                np.testing.assert_allclose(
                    geometry.se3_inverse(inverse), transform, atol=1e-12
                )

    def test_se3_inverse_of_identity(self) -> None:
        np.testing.assert_allclose(geometry.se3_inverse(np.eye(4)), np.eye(4))

    def test_se3_inverse_rejects_bad_shape(self) -> None:
        with self.assertRaises(ValueError):
            geometry.se3_inverse(np.eye(3))


class GeometryVoxelKeyTest(unittest.TestCase):
    def test_voxel_key_round_trip(self) -> None:
        ix = np.array([0, 1, -1, 5, -7, 2**20 - 1, -(2**20)], dtype=np.int64)
        iy = np.array([0, -2, 3, -5, 7, -(2**20), 2**20 - 1], dtype=np.int64)
        iz = np.array([0, 9, -9, 1, -1, 123456, -123456], dtype=np.int64)

        keys = geometry.pack_voxel_keys(ix, iy, iz)
        self.assertEqual(keys.shape, ix.shape)
        self.assertTrue(np.issubdtype(keys.dtype, np.integer))
        self.assertTrue(np.all(keys >= 0), "voxel keys must be positive int64 values")

        unpacked = geometry.unpack_voxel_keys(keys)
        self.assertEqual(len(unpacked), 3)
        for actual, expected in zip(unpacked, (ix, iy, iz)):
            np.testing.assert_array_equal(actual, expected)

    def test_voxel_keys_are_unique(self) -> None:
        first = int(geometry.pack_voxel_keys(np.array([0]), np.array([0]), np.array([0]))[0])
        second = int(geometry.pack_voxel_keys(np.array([0]), np.array([0]), np.array([1]))[0])
        third = int(geometry.pack_voxel_keys(np.array([1]), np.array([0]), np.array([0]))[0])
        self.assertEqual(len({first, second, third}), 3)

    def test_voxel_key_broadcast(self) -> None:
        keys = geometry.pack_voxel_keys(
            np.array([1, 2]), np.array([3]), np.array([-4])
        )
        self.assertEqual(keys.shape, (2,))
        ix, iy, iz = geometry.unpack_voxel_keys(keys)
        np.testing.assert_array_equal(ix, [1, 2])
        np.testing.assert_array_equal(iy, [3, 3])
        np.testing.assert_array_equal(iz, [-4, -4])

    def test_voxel_key_out_of_range_raises(self) -> None:
        for bad in (-(2**20) - 1, 2**20, 2**30, -(2**30)):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    geometry.pack_voxel_keys(
                        np.array([bad]), np.array([0]), np.array([0])
                    )
        with self.assertRaises(ValueError):
            geometry.pack_voxel_keys(
                np.array([0]), np.array([0]), np.array([2**20])
            )

    def test_voxel_key_rejects_floats(self) -> None:
        with self.assertRaises(TypeError):
            geometry.pack_voxel_keys(
                np.array([0.5]), np.array([0]), np.array([0])
            )

    def test_unpack_rejects_floats(self) -> None:
        with self.assertRaises(TypeError):
            geometry.unpack_voxel_keys(np.array([1.5]))


class GeometrySemanticPointTest(unittest.TestCase):
    def test_dtype_is_canonical_sixteen_bytes(self) -> None:
        self.assertEqual(geometry.SEMANTIC_POINT_DTYPE.itemsize, 16)
        self.assertEqual(
            [name for name in geometry.SEMANTIC_POINT_DTYPE.names],
            ["x", "y", "z", "label", "confidence", "source", "pad"],
        )

    def test_float_confidence_round_trip(self) -> None:
        xyz = np.array(
            [[1.0, 2.0, -3.0], [-0.5, 0.25, 8.0]], dtype=np.float64
        )
        labels = np.array([0, 8], dtype=np.uint8)
        confidence = np.array([0.5, 1.0], dtype=np.float32)
        source = np.array([SOURCE_UAV, SOURCE_UGV], dtype=np.uint8)

        blob = geometry.pack_semantic_points_bytes(xyz, labels, confidence, source)
        self.assertIsInstance(blob, bytes)
        self.assertEqual(len(blob), 2 * 16)

        out_xyz, out_labels, out_confidence, out_source = (
            geometry.unpack_semantic_points_bytes(blob)
        )
        self.assertEqual(out_xyz.shape, (2, 3))
        self.assertEqual(out_xyz.dtype, np.float32)
        np.testing.assert_allclose(out_xyz, xyz.astype(np.float32), atol=1e-6)
        np.testing.assert_array_equal(out_labels, labels)
        np.testing.assert_array_equal(out_confidence, [128, 255])
        np.testing.assert_array_equal(out_source, source)

    def test_uint8_confidence_round_trip(self) -> None:
        xyz = np.zeros((3, 3), dtype=np.float32)
        labels = np.array([1, 2, 3], dtype=np.uint8)
        confidence = np.array([0, 128, 200], dtype=np.uint8)

        blob = geometry.pack_semantic_points_bytes(xyz, labels, confidence)
        _, _, out_confidence, out_source = geometry.unpack_semantic_points_bytes(blob)
        np.testing.assert_array_equal(out_confidence, confidence)
        # source defaults to UAV when omitted.
        np.testing.assert_array_equal(out_source, [SOURCE_UAV] * 3)

    def test_default_confidence_is_full(self) -> None:
        blob = geometry.pack_semantic_points_bytes(
            np.ones((1, 3), dtype=np.float32), np.array([4], dtype=np.uint8)
        )
        _, _, confidence, _ = geometry.unpack_semantic_points_bytes(blob)
        np.testing.assert_array_equal(confidence, [255])

    def test_bytes_layout_is_little_endian(self) -> None:
        blob = geometry.pack_semantic_points_bytes(
            np.array([[1.0, 2.0, -3.0]], dtype=np.float32),
            np.array([7], dtype=np.uint8),
            np.array([0.5], dtype=np.float64),
            np.array([SOURCE_BOTH], dtype=np.uint8),
        )
        x, y, z, label, confidence, source, pad = struct.unpack("<fffBBBB", blob)
        self.assertAlmostEqual(x, 1.0, places=6)
        self.assertAlmostEqual(y, 2.0, places=6)
        self.assertAlmostEqual(z, -3.0, places=6)
        self.assertEqual(label, 7)
        self.assertEqual(confidence, 128)
        self.assertEqual(source, SOURCE_BOTH)
        self.assertEqual(pad, 0)

    def test_empty_batch_round_trip(self) -> None:
        blob = geometry.pack_semantic_points_bytes(
            np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.uint8)
        )
        self.assertEqual(blob, b"")
        xyz, labels, confidence, source = geometry.unpack_semantic_points_bytes(blob)
        self.assertEqual(xyz.shape, (0, 3))
        self.assertEqual(labels.shape, (0,))
        self.assertEqual(confidence.shape, (0,))
        self.assertEqual(source.shape, (0,))

    def test_rejects_bad_inputs(self) -> None:
        xyz = np.zeros((1, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            geometry.pack_semantic_points_bytes(np.zeros(3), np.array([1]))
        with self.assertRaises(ValueError):
            geometry.pack_semantic_points_bytes(xyz, np.array([256]))
        with self.assertRaises(ValueError):
            geometry.pack_semantic_points_bytes(xyz, np.array([1]), np.array([1.5]))
        with self.assertRaises(ValueError):
            geometry.unpack_semantic_points_bytes(b"\x00" * 15)


class ContractsConstantsTest(unittest.TestCase):
    def test_schema_version(self) -> None:
        self.assertEqual(SCHEMA_VERSION, 1)
        self.assertEqual(contracts.SCHEMA_VERSION, 1)

    def test_frame_constants(self) -> None:
        self.assertEqual(FRAME_MAP, "callis_map")
        self.assertEqual(FRAME_UAV_BASE, "uav_base")
        self.assertEqual(FRAME_UGV_BASE, "ugv_base")
        self.assertEqual(FRAME_LIDAR, "lidar_link")
        self.assertEqual(FRAME_RGB_OPTICAL, "rgb_optical")
        self.assertEqual(len({FRAME_MAP, FRAME_UAV_BASE, FRAME_UGV_BASE, FRAME_LIDAR, FRAME_RGB_OPTICAL}), 5)

    def test_source_masks(self) -> None:
        self.assertEqual(SOURCE_UAV, 1)
        self.assertEqual(SOURCE_UGV, 2)
        self.assertEqual(SOURCE_BOTH, 3)
        self.assertEqual(SOURCE_UAV | SOURCE_UGV, SOURCE_BOTH)
        self.assertEqual(SOURCE_BOTH & SOURCE_UAV, SOURCE_UAV)
        self.assertEqual(SOURCE_BOTH & SOURCE_UGV, SOURCE_UGV)


class SemanticMapMetaTest(unittest.TestCase):
    def test_defaults(self) -> None:
        meta = SemanticMapMeta(voxel_m=0.08)
        self.assertEqual(meta.schema_version, 1)
        self.assertEqual(meta.voxel_m, 0.08)
        self.assertEqual(meta.frame_id, FRAME_MAP)
        self.assertEqual(meta.profile, "low_alt")
        self.assertEqual(meta.git_commit, "")

    def test_dict_round_trip(self) -> None:
        meta = SemanticMapMeta(
            voxel_m=0.05,
            frame_id=FRAME_MAP,
            profile="high_alt",
            git_commit="deadbeef",
        )
        payload = meta.to_dict()
        self.assertEqual(
            set(payload),
            {"schema_version", "voxel_m", "frame_id", "profile", "git_commit"},
        )
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(SemanticMapMeta.from_dict(payload), meta)
        # JSON-compatible (lists/strings/numbers only).
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_from_dict_defaults(self) -> None:
        meta = SemanticMapMeta.from_dict({"voxel_m": 0.1})
        self.assertEqual(meta.profile, "low_alt")
        self.assertEqual(meta.frame_id, FRAME_MAP)
        self.assertEqual(meta.git_commit, "")
        self.assertEqual(meta.schema_version, 1)

    def test_from_dict_missing_required_field(self) -> None:
        with self.assertRaises(ValueError):
            SemanticMapMeta.from_dict({"profile": "low_alt"})

    def test_frozen(self) -> None:
        meta = SemanticMapMeta(voxel_m=0.1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            meta.voxel_m = 0.2  # type: ignore[misc]

    def test_invalid_values(self) -> None:
        for bad_voxel in (0.0, -0.05, float("nan"), float("inf")):
            with self.subTest(voxel_m=bad_voxel):
                with self.assertRaises(ValueError):
                    SemanticMapMeta(voxel_m=bad_voxel)
        with self.assertRaises(ValueError):
            SemanticMapMeta(voxel_m=0.1, schema_version=2)
        with self.assertRaises(TypeError):
            SemanticMapMeta(voxel_m=0.1, frame_id=7)  # type: ignore[arg-type]


class KeyframePoseItemTest(unittest.TestCase):
    def test_construction_and_dict_round_trip(self) -> None:
        item = KeyframePoseItem(
            kf_id=3,
            stamp_s=12.5,
            xyz=(1.0, -2.0, 3.5),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
        payload = item.to_dict()
        self.assertEqual(payload["kf_id"], 3)
        self.assertEqual(payload["xyz"], [1.0, -2.0, 3.5])
        self.assertEqual(payload["quat_xyzw"], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(KeyframePoseItem.from_dict(payload), item)

    def test_from_dict_accepts_lists_and_normalises_to_tuples(self) -> None:
        item = KeyframePoseItem.from_dict(
            {
                "kf_id": 4,
                "stamp_s": 9.5,
                "xyz": [1, 2, 3],
                "quat_xyzw": [0.0, 0.0, 0.7071067811865476, 0.7071067811865476],
            }
        )
        self.assertIsInstance(item.xyz, tuple)
        self.assertIsInstance(item.quat_xyzw, tuple)
        self.assertEqual(item.kf_id, 4)
        self.assertAlmostEqual(item.stamp_s, 9.5)
        self.assertEqual(item.xyz, (1.0, 2.0, 3.0))

    def test_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            KeyframePoseItem(0, 0.0, (1.0, 2.0), (0.0, 0.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            KeyframePoseItem(0, 0.0, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            KeyframePoseItem(0, 0.0, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            KeyframePoseItem(0, float("nan"), (1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0))

    def test_frozen(self) -> None:
        item = KeyframePoseItem(0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.kf_id = 1  # type: ignore[misc]


class MissionCmdTest(unittest.TestCase):
    def test_defaults(self) -> None:
        cmd = MissionCmd(mission_id="m1", action="GOTO")
        self.assertIsNone(cmd.target_xy)
        self.assertEqual(cmd.waypoints, ())
        self.assertEqual(cmd.query_text, "")
        self.assertEqual(cmd.policy, "default")
        self.assertEqual(cmd.schema_version, 1)

    def test_all_valid_actions(self) -> None:
        for action in ("GOTO", "SCOUT", "RECON", "CANCEL"):
            with self.subTest(action=action):
                self.assertEqual(MissionCmd("m", action).action, action)

    def test_invalid_action_raises_value_error(self) -> None:
        for action in ("FLY", "goto", "", "LAND", None):
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    MissionCmd("m", action)  # type: ignore[arg-type]

    def test_dict_round_trip(self) -> None:
        cmd = MissionCmd(
            mission_id="m-42",
            action="RECON",
            target_xy=(1.5, -2.5),
            waypoints=((0.0, 0.0, 0.0), (1.0, 2.0, 3.0)),
            query_text="检查道路裂缝",
            policy="vlm",
        )
        payload = cmd.to_dict()
        self.assertEqual(payload["target_xy"], [1.5, -2.5])
        self.assertEqual(payload["waypoints"], [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        self.assertEqual(payload["schema_version"], 1)

        restored = MissionCmd.from_dict(payload)
        self.assertEqual(restored, cmd)
        self.assertIsInstance(restored.target_xy, tuple)
        self.assertIsInstance(restored.waypoints, tuple)
        self.assertIsInstance(restored.waypoints[0], tuple)

    def test_json_round_trip(self) -> None:
        cmd = MissionCmd(
            mission_id="m-7",
            action="SCOUT",
            waypoints=((1.0, 2.0, 0.5),),
            query_text="寻找蓝色屋顶",
        )
        text = cmd.to_json()
        self.assertIsInstance(text, str)
        self.assertEqual(json.loads(text), cmd.to_dict())
        self.assertEqual(MissionCmd.from_json(text), cmd)
        self.assertEqual(MissionCmd.from_json(text.encode("utf-8")), cmd)

    def test_from_dict_defaults_and_extra_keys(self) -> None:
        cmd = MissionCmd.from_dict(
            {"mission_id": "m", "action": "CANCEL", "unexpected": True}
        )
        self.assertIsNone(cmd.target_xy)
        self.assertEqual(cmd.waypoints, ())
        self.assertEqual(cmd.schema_version, 1)

    def test_invalid_payloads(self) -> None:
        with self.assertRaises(ValueError):
            MissionCmd.from_dict({"action": "GOTO"})
        with self.assertRaises(ValueError):
            MissionCmd.from_dict({"mission_id": "m", "action": "FLY"})
        with self.assertRaises(ValueError):
            MissionCmd.from_dict({"mission_id": "m", "action": "GOTO", "schema_version": 99})
        with self.assertRaises(TypeError):
            MissionCmd.from_dict([])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MissionCmd.from_json(42)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MissionCmd.from_json("{not json}")

    def test_frozen(self) -> None:
        cmd = MissionCmd("m", "GOTO")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cmd.action = "CANCEL"  # type: ignore[misc]


class AgentStatusTest(unittest.TestCase):
    def test_defaults(self) -> None:
        status = AgentStatus(mission_id="m1", agent="uav", state="IDLE")
        self.assertEqual(status.pose_xyyaw, (0.0, 0.0, 0.0))
        self.assertEqual(status.detail, "")
        self.assertEqual(status.metrics, {})
        self.assertEqual(status.schema_version, 1)

    def test_valid_agents_and_states(self) -> None:
        for agent in ("uav", "ugv"):
            for state in ("IDLE", "PLANNING", "ACTIVE", "WAITING", "DONE", "FAILED"):
                with self.subTest(agent=agent, state=state):
                    status = AgentStatus("m", agent, state)
                    self.assertEqual(status.agent, agent)
                    self.assertEqual(status.state, state)

    def test_invalid_agent_or_state_raises(self) -> None:
        with self.assertRaises(ValueError):
            AgentStatus("m", "drone", "IDLE")
        with self.assertRaises(ValueError):
            AgentStatus("m", "UAV", "IDLE")
        with self.assertRaises(ValueError):
            AgentStatus("m", "uav", "RUNNING")
        with self.assertRaises(ValueError):
            AgentStatus("m", "uav", "idle")

    def test_dict_round_trip(self) -> None:
        status = AgentStatus(
            mission_id="m-3",
            agent="ugv",
            state="ACTIVE",
            pose_xyyaw=(4.0, -5.0, 1.25),
            detail="following road",
            metrics={"battery": 0.72, "speed_mps": 1.4, "replan_count": 2},
        )
        payload = status.to_dict()
        self.assertEqual(payload["pose_xyyaw"], [4.0, -5.0, 1.25])
        self.assertEqual(payload["metrics"]["battery"], 0.72)
        self.assertEqual(AgentStatus.from_dict(payload), status)
        self.assertIsInstance(AgentStatus.from_dict(payload).pose_xyyaw, tuple)

    def test_json_round_trip_preserves_unicode(self) -> None:
        status = AgentStatus(
            mission_id="m-9",
            agent="uav",
            state="FAILED",
            detail="电池电量不足",
            metrics={"progress": 0.4, "tags": ["low_battery"]},
        )
        text = status.to_json()
        self.assertIn("电池电量不足", text)
        self.assertEqual(AgentStatus.from_json(text), status)
        self.assertEqual(AgentStatus.from_json(text.encode("utf-8")), status)

    def test_metrics_are_copied_and_required_to_be_mapping(self) -> None:
        metrics = {"battery": 0.5}
        status = AgentStatus("m", "uav", "ACTIVE", metrics=metrics)
        metrics["battery"] = 0.0
        self.assertEqual(status.metrics["battery"], 0.5)
        self.assertIsNot(status.metrics, metrics)
        with self.assertRaises(TypeError):
            AgentStatus("m", "uav", "ACTIVE", metrics=[1, 2])  # type: ignore[arg-type]

    def test_from_dict_defaults(self) -> None:
        status = AgentStatus.from_dict(
            {"mission_id": "m", "agent": "ugv", "state": "WAITING"}
        )
        self.assertEqual(status.pose_xyyaw, (0.0, 0.0, 0.0))
        self.assertEqual(status.metrics, {})

    def test_invalid_payloads(self) -> None:
        with self.assertRaises(ValueError):
            AgentStatus.from_dict({"agent": "uav", "state": "IDLE"})
        with self.assertRaises(ValueError):
            AgentStatus.from_dict(
                {"mission_id": "m", "agent": "uav", "state": "IDLE", "schema_version": 3}
            )
        with self.assertRaises(TypeError):
            AgentStatus.from_json(b"[]")

    def test_frozen(self) -> None:
        status = AgentStatus("m", "uav", "IDLE")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            status.state = "ACTIVE"  # type: ignore[misc]


class TraversabilityGridSpecTest(unittest.TestCase):
    class _DummyGrid:
        """Minimal structural implementation of the protocol."""

        def __init__(self) -> None:
            self.origin_xy = (10.0, -2.0)
            self.resolution_m = 0.05
            self.cost = np.zeros((4, 5), dtype=np.float32)
            self.semantic_id = np.zeros((4, 5), dtype=np.uint8)
            self.traversable = np.ones((4, 5), dtype=bool)
            self.unknown = np.zeros((4, 5), dtype=bool)

        def world_to_grid(self, x: float, y: float) -> tuple:
            col = int(round((x - self.origin_xy[0]) / self.resolution_m))
            row = int(round((self.origin_xy[1] - y) / self.resolution_m))
            return row, col

        def grid_to_world(self, row: int, col: int) -> tuple:
            x = self.origin_xy[0] + col * self.resolution_m
            y = self.origin_xy[1] - row * self.resolution_m
            return x, y

    def test_dummy_grid_satisfies_protocol(self) -> None:
        grid = self._DummyGrid()
        self.assertIsInstance(grid, TraversabilityGridSpec)

    def test_incomplete_object_fails_protocol_check(self) -> None:
        class _Incomplete:
            origin_xy = (0.0, 0.0)

        self.assertNotIsInstance(_Incomplete(), TraversabilityGridSpec)

    def test_protocol_documents_round_trip(self) -> None:
        grid = self._DummyGrid()
        row, col = grid.world_to_grid(10.15, -2.10)
        self.assertEqual((row, col), (2, 3))
        x, y = grid.grid_to_world(row, col)
        self.assertAlmostEqual(x, 10.15)
        self.assertAlmostEqual(y, -2.10)
        self.assertEqual(grid.cost.shape, (4, 5))


if __name__ == "__main__":
    unittest.main(verbosity=2)