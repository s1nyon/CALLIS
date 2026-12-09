#!/usr/bin/env python3
"""Unit tests for rviz_robot_markers.py (host-only, no ROS required)."""

from __future__ import annotations

import ast
import math
import pathlib
import sys
import unittest
from types import SimpleNamespace

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rviz_robot_markers as rrm  # noqa: E402

IDENTITY = (0.0, 0.0, 0.0, 1.0)
DEG = math.radians


def _assert_vec_close(testcase, actual, expected, places=6):
    testcase.assertEqual(len(actual), len(expected))
    for index, (got, want) in enumerate(zip(actual, expected)):
        testcase.assertAlmostEqual(
            got, want, places=places,
            msg="component %d: %r != %r" % (index, actual, expected),
        )


def _assert_quat_close(testcase, actual, expected, places=6):
    actual = rrm.quat_normalize(actual)
    expected = rrm.quat_normalize(expected)
    direct = sum((a - e) ** 2 for a, e in zip(actual, expected))
    negated = sum((a + e) ** 2 for a, e in zip(actual, expected))
    testcase.assertLess(min(direct, negated), 10 ** (-2 * places))


def _quat_pitch(quat):
    """Extract pitch (rotation about Y) from an xyzw quaternion in degrees."""
    x, y, z, w = rrm.quat_normalize(quat)
    sin_pitch = 2.0 * (w * y - z * x)
    sin_pitch = max(-1.0, min(1.0, sin_pitch))
    return math.degrees(math.asin(sin_pitch))


class QuaternionHelperTests(unittest.TestCase):
    def test_normalize_identity_and_general(self):
        _assert_vec_close(self, rrm.quat_normalize((0, 0, 0, 4)), IDENTITY)
        _assert_vec_close(self, rrm.quat_normalize((0, 0, 0, 0)), IDENTITY)
        q = rrm.quat_normalize((2.0, 0.0, 0.0, 2.0))
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in q)), 1.0, places=12)

    def test_multiply_identity(self):
        q = rrm.quat_from_euler_xyz(DEG(10), DEG(-20), DEG(30))
        _assert_quat_close(self, rrm.quat_multiply(q, IDENTITY), q)
        _assert_quat_close(self, rrm.quat_multiply(IDENTITY, q), q)

    def test_multiply_yaw_then_roll_composition(self):
        q_roll = rrm.quat_from_euler_xyz(DEG(90), 0.0, 0.0)
        q_yaw = rrm.quat_from_euler_xyz(0.0, 0.0, DEG(90))
        composed = rrm.quat_multiply(q_yaw, q_roll)
        expected = rrm.quat_from_euler_xyz(DEG(90), 0.0, DEG(90))
        _assert_quat_close(self, composed, expected)

    def test_from_euler_single_axis(self):
        _assert_quat_close(
            self, rrm.quat_from_euler_xyz(DEG(90), 0, 0),
            (math.sin(DEG(45)), 0, 0, math.cos(DEG(45))),
        )
        _assert_quat_close(
            self, rrm.quat_from_euler_xyz(0, DEG(90), 0),
            (0, math.sin(DEG(45)), 0, math.cos(DEG(45))),
        )
        _assert_quat_close(
            self, rrm.quat_from_euler_xyz(0, 0, DEG(90)),
            (0, 0, math.sin(DEG(45)), math.cos(DEG(45))),
        )

    def test_rot_matrix_axes(self):
        rot_yaw = rrm.quat_to_rot_matrix(
            rrm.quat_from_euler_xyz(0, 0, DEG(90))
        )
        _assert_vec_close(
            self, (rot_yaw[0][0], rot_yaw[1][0], rot_yaw[2][0]), (0, 1, 0)
        )
        rot_roll = rrm.quat_to_rot_matrix(
            rrm.quat_from_euler_xyz(DEG(90), 0, 0)
        )
        _assert_vec_close(
            self, (rot_roll[0][2], rot_roll[1][2], rot_roll[2][2]), (0, -1, 0)
        )

    def test_rot_matrix_is_orthonormal(self):
        rot = rrm.quat_to_rot_matrix(
            rrm.quat_from_euler_xyz(DEG(12), DEG(-33), DEG(78))
        )
        for row in rot:
            length = math.sqrt(sum(v * v for v in row))
            self.assertAlmostEqual(length, 1.0, places=12)
        for i in range(3):
            for j in range(i + 1, 3):
                dot = sum(rot[i][k] * rot[j][k] for k in range(3))
                self.assertAlmostEqual(dot, 0.0, places=12)

    def test_compose_pose(self):
        parent_pos = (1.0, 2.0, 3.0)
        parent_quat = rrm.quat_from_euler_xyz(0, 0, DEG(90))
        world_pos, world_quat = rrm.compose_pose(
            parent_pos, parent_quat, (1.0, 0.0, 0.0),
            rrm.quat_from_euler_xyz(0, 0, DEG(45)),
        )
        _assert_vec_close(self, world_pos, (1.0, 3.0, 3.0))
        _assert_quat_close(
            self, world_quat, rrm.quat_from_euler_xyz(0, 0, DEG(135))
        )


class ModelSpecTests(unittest.TestCase):
    def _check_specs(self, specs, expected_ns):
        seen_ids = set()
        valid_shapes = {"cube", "cylinder", "sphere", "arrow"}
        for spec in specs:
            for key in (
                "id", "ns", "shape", "local_pos", "local_quat_xyzw",
                "size", "rgba",
            ):
                self.assertIn(key, spec)
            self.assertEqual(spec["ns"], expected_ns)
            self.assertNotIn(spec["id"], seen_ids, "duplicate id: %s" % spec["id"])
            seen_ids.add(spec["id"])
            self.assertIn(spec["shape"], valid_shapes)

            self.assertEqual(len(spec["local_pos"]), 3)
            self.assertEqual(len(spec["local_quat_xyzw"]), 4)
            self.assertEqual(len(spec["size"]), 3)
            self.assertEqual(len(spec["rgba"]), 4)

            for value in spec["local_pos"]:
                self.assertTrue(math.isfinite(value))
            for value in spec["size"]:
                self.assertTrue(math.isfinite(value))
                self.assertGreater(value, 0.0)
            for value in spec["rgba"]:
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

            norm = math.sqrt(sum(v * v for v in spec["local_quat_xyzw"]))
            self.assertAlmostEqual(norm, 1.0, places=9)

            if spec["shape"] == "arrow":
                self.assertEqual(len(spec["arrow_points"]), 2)
                for point in spec["arrow_points"]:
                    self.assertEqual(len(point), 3)
            else:
                self.assertNotIn("arrow_points", spec)
        return seen_ids

    def test_uav_specs_are_well_formed(self):
        specs = rrm.build_uav_model_specs()
        ids = self._check_specs(specs, "uav_model")
        self.assertIn("fuselage", ids)
        self.assertIn("avionics_canopy", ids)
        self.assertIn("rgb_camera_gimbal", ids)
        self.assertIn("heading_arrow", ids)
        motors = [s for s in specs if s["id"].startswith("motor_")]
        rotors = [s for s in specs if s["id"].startswith("rotor_")]
        self.assertEqual(len(motors), 4)
        self.assertEqual(len(rotors), 4)

    def test_ugv_specs_are_well_formed(self):
        specs = rrm.build_ugv_model_specs()
        ids = self._check_specs(specs, "ugv_model")
        self.assertIn("chassis", ids)
        self.assertIn("yellow_top_deck", ids)
        self.assertIn("front_bumper", ids)
        self.assertIn("vlp16_lidar", ids)
        wheels = [s for s in specs if s["id"].startswith("wheel_")]
        hubs = [s for s in specs if s["id"].startswith("hubcap_")]
        self.assertEqual(len(wheels), 4)
        self.assertEqual(len(hubs), 4)

    def test_uav_specific_dimensions(self):
        specs = {s["id"]: s for s in rrm.build_uav_model_specs()}
        self.assertEqual(specs["fuselage"]["shape"], "cube")
        _assert_vec_close(self, specs["fuselage"]["size"], (0.38, 0.28, 0.12))
        _assert_vec_close(
            self, specs["avionics_canopy"]["local_pos"], (0.0, 0.0, 0.08)
        )
        _assert_vec_close(
            self, specs["rgb_camera_gimbal"]["local_pos"], (0.20, 0.0, -0.07)
        )
        self.assertAlmostEqual(
            _quat_pitch(specs["rgb_camera_gimbal"]["local_quat_xyzw"]),
            30.0, places=5,
        )
        _assert_vec_close(
            self, specs["heading_arrow"]["arrow_points"][0], (0.26, 0.0, 0.0)
        )
        _assert_vec_close(
            self, specs["heading_arrow"]["arrow_points"][1], (0.98, 0.0, 0.0)
        )
        # Front rotors cyan, rear rotors soft white.
        self.assertGreater(specs["rotor_front_left"]["rgba"][1], 0.9)
        self.assertLess(specs["rotor_rear_left"]["rgba"][1], 0.95)
        self.assertGreater(specs["rotor_rear_left"]["rgba"][3], 0.4)

    def test_ugv_specific_dimensions(self):
        specs = {s["id"]: s for s in rrm.build_ugv_model_specs()}
        _assert_vec_close(self, specs["chassis"]["size"], (0.98, 0.46, 0.20))
        _assert_vec_close(
            self, specs["yellow_top_deck"]["local_pos"], (0.0, 0.0, 0.30)
        )
        _assert_vec_close(
            self, specs["front_bumper"]["local_pos"], (0.51, 0.0, 0.20)
        )
        _assert_vec_close(
            self, specs["heading_arrow"]["arrow_points"][1], (1.25, 0.0, 0.28)
        )

    def test_ugv_wheel_axle_aligned_with_y_axis(self):
        specs = rrm.build_ugv_model_specs()
        wheel_like = [
            s for s in specs
            if s["id"].startswith("wheel_") or s["id"].startswith("hubcap_")
        ]
        self.assertEqual(len(wheel_like), 8)
        for spec in wheel_like:
            # Cylinders are modelled along local +Z; the axle must become Y.
            rot = rrm.quat_to_rot_matrix(spec["local_quat_xyzw"])
            axis = (rot[0][2], rot[1][2], rot[2][2])
            self.assertAlmostEqual(abs(axis[1]), 1.0, places=7,
                                   msg="axle not along Y for %s: %r"
                                   % (spec["id"], axis))
            self.assertAlmostEqual(axis[0], 0.0, places=7)
            self.assertAlmostEqual(axis[2], 0.0, places=7)


class TransformTests(unittest.TestCase):
    def test_identity_transform_keeps_local_pose(self):
        specs = rrm.build_uav_model_specs()
        transformed = rrm.transform_model_specs(
            specs, (0.0, 0.0, 0.0), IDENTITY
        )
        for local, world in zip(specs, transformed):
            if local["shape"] == "arrow":
                self.assertEqual(tuple(world["world_pos"]), (0.0, 0.0, 0.0))
                _assert_quat_close(self, world["world_quat_xyzw"], IDENTITY)
                for got, want in zip(
                    world["world_points"], local["arrow_points"]
                ):
                    _assert_vec_close(self, got, want)
                continue
            _assert_vec_close(self, world["world_pos"], local["local_pos"])
            _assert_quat_close(
                self, world["world_quat_xyzw"], local["local_quat_xyzw"]
            )

    def test_pitch_compensation_levels_twenty_degree_tilt(self):
        tilt = rrm.quat_from_euler_xyz(0.0, DEG(20.0), 0.0)
        specs = rrm.build_ugv_model_specs()
        transformed = rrm.transform_model_specs(
            specs, (0.0, 0.0, 0.0), tilt,
            remove_pitch_rad=DEG(20.0),
        )
        by_id = {s["id"]: s for s in transformed}
        for spec_id in ("chassis", "yellow_top_deck", "vlp16_lidar",
                        "front_bumper"):
            _assert_quat_close(
                self, by_id[spec_id]["world_quat_xyzw"], IDENTITY, places=6
            )
        # The gimbal's own 30 deg downtilt must survive body levelling.
        uav = {
            s["id"]: s for s in rrm.transform_model_specs(
                rrm.build_uav_model_specs(), (0.0, 0.0, 0.0), tilt,
                remove_pitch_rad=DEG(20.0),
            )
        }
        self.assertAlmostEqual(
            _quat_pitch(uav["rgb_camera_gimbal"]["world_quat_xyzw"]),
            30.0, places=5,
        )

    def test_pitch_compensation_preserves_yaw(self):
        yaw = DEG(30.0)
        robot_quat = rrm.quat_multiply(
            rrm.quat_from_euler_xyz(0.0, 0.0, yaw),
            rrm.quat_from_euler_xyz(0.0, DEG(20.0), 0.0),
        )
        transformed = rrm.transform_model_specs(
            [s for s in rrm.build_uav_model_specs() if s["id"] == "fuselage"],
            (0.0, 0.0, 0.0), robot_quat, remove_pitch_rad=DEG(20.0),
        )
        _assert_quat_close(
            self, transformed[0]["world_quat_xyzw"],
            rrm.quat_from_euler_xyz(0.0, 0.0, yaw),
        )

    def test_pitch_compensation_moves_gimbal_forward_down(self):
        tilt = rrm.quat_from_euler_xyz(0.0, DEG(20.0), 0.0)
        specs = rrm.transform_model_specs(
            rrm.build_uav_model_specs(), (0.0, 0.0, 1.0), tilt,
            remove_pitch_rad=DEG(20.0),
        )
        gimbal = {s["id"]: s for s in specs}["rgb_camera_gimbal"]
        _assert_vec_close(self, gimbal["world_pos"], (0.20, 0.0, 0.93))

    def test_ninety_degree_yaw_moves_front_features_to_plus_y(self):
        robot_pos = (1.0, 2.0, 0.5)
        robot_quat = rrm.quat_from_euler_xyz(0.0, 0.0, DEG(90.0))

        uav = {
            s["id"]: s for s in rrm.transform_model_specs(
                rrm.build_uav_model_specs(), robot_pos, robot_quat
            )
        }
        _assert_vec_close(
            self, uav["rgb_camera_gimbal"]["world_pos"], (1.0, 2.20, 0.43)
        )
        _assert_vec_close(
            self, uav["heading_arrow"]["world_points"][0], (1.0, 2.26, 0.5)
        )
        _assert_vec_close(
            self, uav["heading_arrow"]["world_points"][1], (1.0, 2.98, 0.5)
        )

        ugv = {
            s["id"]: s for s in rrm.transform_model_specs(
                rrm.build_ugv_model_specs(), robot_pos, robot_quat
            )
        }
        _assert_vec_close(
            self, ugv["front_bumper"]["world_pos"], (1.0, 2.51, 0.70)
        )
        _assert_vec_close(
            self, ugv["heading_arrow"]["world_points"][0], (1.0, 2.54, 0.78)
        )
        _assert_vec_close(
            self, ugv["heading_arrow"]["world_points"][1], (1.0, 3.25, 0.78)
        )

    def test_arrow_world_pose_is_zero_identity(self):
        transformed = rrm.transform_model_specs(
            [s for s in rrm.build_uav_model_specs()
             if s["shape"] == "arrow"],
            (5.0, -2.0, 1.0), rrm.quat_from_euler_xyz(0, 0, DEG(90)),
        )
        arrow = transformed[0]
        self.assertEqual(tuple(arrow["world_pos"]), (0.0, 0.0, 0.0))
        _assert_quat_close(self, arrow["world_quat_xyzw"], IDENTITY)
        self.assertEqual(len(arrow["world_points"]), 2)
        # local +X endpoints rotate to +Y around the robot position.
        _assert_vec_close(self, arrow["world_points"][0], (5.0, -1.74, 1.0))
        _assert_vec_close(self, arrow["world_points"][1], (5.0, -1.02, 1.0))

    def test_scale_multiplier_uav(self):
        base = {s["id"]: s for s in rrm.build_uav_model_specs(1.0)}
        scaled = {s["id"]: s for s in rrm.build_uav_model_specs(2.0)}
        self.assertEqual(set(base), set(scaled))
        for spec_id, base_spec in base.items():
            scaled_spec = scaled[spec_id]
            _assert_vec_close(
                self, scaled_spec["size"],
                [2.0 * v for v in base_spec["size"]],
            )
            _assert_vec_close(
                self, scaled_spec["local_pos"],
                [2.0 * v for v in base_spec["local_pos"]],
            )
            if "arrow_points" in base_spec:
                for got, want in zip(
                    scaled_spec["arrow_points"], base_spec["arrow_points"]
                ):
                    _assert_vec_close(self, got, [2.0 * v for v in want])
            # Rotation and color are scale invariant.
            _assert_quat_close(
                self, scaled_spec["local_quat_xyzw"],
                base_spec["local_quat_xyzw"],
            )
            _assert_vec_close(self, scaled_spec["rgba"], base_spec["rgba"])

    def test_scale_multiplier_ugv_and_invalid_scale(self):
        base = {s["id"]: s for s in rrm.build_ugv_model_specs(1.0)}
        scaled = {s["id"]: s for s in rrm.build_ugv_model_specs(0.5)}
        for spec_id, base_spec in base.items():
            _assert_vec_close(
                self, scaled[spec_id]["size"],
                [0.5 * v for v in base_spec["size"]],
            )
            _assert_vec_close(
                self, scaled[spec_id]["local_pos"],
                [0.5 * v for v in base_spec["local_pos"]],
            )
        for bad_scale in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                rrm.build_uav_model_specs(bad_scale)


class LazyImportAndPoseTests(unittest.TestCase):
    def test_module_has_no_top_level_rospy_import(self):
        source = (HERE / "rviz_robot_markers.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        top_level_modules = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_level_modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_modules.add(node.module)
        self.assertNotIn("rospy", top_level_modules)
        self.assertFalse(hasattr(rrm, "rospy"))

    def test_pose_message_parts_for_odometry_and_pose_stamped(self):
        odom_pose = SimpleNamespace(
            pose=SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=1.0, y=2.0, z=3.0),
                    orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=2.0),
                )
            )
        )
        position, orientation = rrm.pose_message_to_parts(odom_pose)
        _assert_vec_close(self, position, (1.0, 2.0, 3.0))
        _assert_quat_close(self, orientation, IDENTITY)

        stamped_pose = SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=-1.0, y=0.5, z=4.0),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )
        )
        position, orientation = rrm.pose_message_to_parts(stamped_pose)
        _assert_vec_close(self, position, (-1.0, 0.5, 4.0))
        _assert_quat_close(self, orientation, IDENTITY)

    def test_uav_pose_fallback_after_odom_timeout(self):
        node = object.__new__(rrm.RvizRobotMarkersNode)
        node._lock = __import__("threading").Lock()
        node._uav_odom = ((1.0, 2.0, 3.0), IDENTITY)
        node._uav_odom_wall_time = 100.0
        node._uav_live_pose = ((4.0, 5.0, 6.0), IDENTITY)
        node.uav_pose_pitch_compensation_rad = 0.34906585

        pos, quat, comp = node._select_uav_pose(100.5)
        self.assertEqual(pos, (1.0, 2.0, 3.0))
        self.assertEqual(comp, 0.0)

        pos, quat, comp = node._select_uav_pose(102.0)
        self.assertEqual(pos, (4.0, 5.0, 6.0))
        self.assertAlmostEqual(comp, 0.34906585)

    def test_uav_pose_none_without_any_source(self):
        node = object.__new__(rrm.RvizRobotMarkersNode)
        node._lock = __import__("threading").Lock()
        node._uav_odom = None
        node._uav_odom_wall_time = 0.0
        node._uav_live_pose = None
        node.uav_pose_pitch_compensation_rad = 0.34906585
        self.assertIsNone(node._select_uav_pose(10.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)