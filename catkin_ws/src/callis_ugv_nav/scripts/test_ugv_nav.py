#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline unittest suite for the low-altitude UGV navigation stack.

The suite is intentionally self-contained:

* it never imports ``rospy`` or any ROS message type;
* it only imports the sibling pure-Python modules in this directory plus
  ``callis_sim/scripts/align_ugv_odom.py``;
* it does not scan the repository for other files (the one real-map artifact
  is addressed by an explicit absolute path and skipped when absent).

Run directly::

    python3 catkin_ws/src/callis_ugv_nav/scripts/test_ugv_nav.py -v

or through unittest discovery::

    python3 -m unittest discover \
        -s catkin_ws/src/callis_ugv_nav/scripts -p 'test_ugv_nav.py' -v
"""

from __future__ import annotations

import math
import os
import sys
import time
import unittest
from unittest import mock

import numpy as np


# ---------------------------------------------------------------------------
# Local import paths (no repository-wide search)
# ---------------------------------------------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_UGV_DIR = os.path.dirname(_THIS_DIR)                     # .../callis_ugv_nav
_SRC_DIR = os.path.dirname(_UGV_DIR)                      # .../catkin_ws/src
_SIM_SCRIPTS_DIR = os.path.join(_SRC_DIR, "callis_sim", "scripts")

for _path in (_SIM_SCRIPTS_DIR, _THIS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import align_ugv_odom  # noqa: E402  (pure geometry helpers, no rospy)
import semantic_planner  # noqa: E402
from air_ground_coordinator import (  # noqa: E402
    STATE_ARRIVED,
    STATE_FAILED,
    STATE_NAVIGATING,
    STATE_PLANNING,
    STATE_STOPPED,
    STATE_WAITING_UAV_SCOUT,
    AirGroundCoordinator,
    CoordinatorConfig,
    resolve_ugv_mission_goal,
)
from semantic_planner import (  # noqa: E402
    PlannerConfig,
    is_path_valid,
    line_is_traversable,
    plan_semantic_path,
)
from traversability_grid import (  # noqa: E402
    DEFAULT_SEMANTIC_COSTS,
    TraversabilityConfig,
    TraversabilityGrid,
    build_traversability_grid,
    chamfer_distance_m,
    render_costmap_rgb,
)
from ugv_controller import (  # noqa: E402
    ControllerConfig,
    LidarScanSummary,
    UgvPathController,
    summarize_laser_scan,
)


_REAL_MAP_PATH = (
    "/home/s1nyon/code/callis/artifacts/sitl/"
    "full_city_v9_30deg_10k_23m_fullroute_10min_20261130_161622/"
    "final_semantic_map.npz"
)

# Colours from callis_road_segmentation/config/semantic_classes_v1.json.
_EXPECTED_RGB = {
    0: (100, 116, 139),
    1: (59, 130, 246),
    2: (233, 162, 59),
    3: (22, 134, 93),
    4: (139, 203, 119),
    5: (167, 139, 250),
    6: (164, 131, 101),
    7: (239, 100, 97),
    8: (203, 213, 225),
}


# ---------------------------------------------------------------------------
# Small test doubles / helpers
# ---------------------------------------------------------------------------


class _Vec3:
    """Minimal ``geometry_msgs/Vector3`` / point stand-in."""

    __slots__ = ("x", "y", "z")

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


class _Quat:
    """Minimal ``geometry_msgs/Quaternion`` stand-in."""

    __slots__ = ("x", "y", "z", "w")

    def __init__(
        self, x: float = 0.0, y: float = 0.0, z: float = 0.0, w: float = 1.0
    ) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.w = float(w)


class _Pose:
    """Minimal ROS-style pose exposing ``position`` and ``orientation``."""

    __slots__ = ("position", "orientation")

    def __init__(self, position: _Vec3, orientation: _Quat) -> None:
        self.position = position
        self.orientation = orientation


class _ArrayGrid:
    """Lightweight grid exposing the array names accepted by both modules.

    It deliberately provides both ``semantic_id`` (planner spelling) and
    ``labels`` (coordinator spelling) so each public entry point sees a
    realistic, ROS-free grid.
    """

    def __init__(
        self,
        cost: np.ndarray,
        semantic_id: np.ndarray,
        lethal_mask: np.ndarray | None = None,
        unknown_mask: np.ndarray | None = None,
        resolution_m: float = 1.0,
        origin: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.cost = np.ascontiguousarray(np.asarray(cost, dtype=np.float32))
        if self.cost.ndim != 2:
            raise ValueError("cost must be 2-D")
        self.cost_grid = self.cost
        height, width = self.cost.shape
        self.semantic_id = np.ascontiguousarray(
            np.asarray(semantic_id, dtype=np.uint8)
        )
        if self.semantic_id.shape != self.cost.shape:
            raise ValueError("semantic_id shape must match cost")
        self.labels = self.semantic_id
        if lethal_mask is None:
            self.lethal_mask = self.cost >= 100.0
        else:
            self.lethal_mask = np.ascontiguousarray(
                np.asarray(lethal_mask, dtype=bool)
            )
        if self.lethal_mask.shape != self.cost.shape:
            raise ValueError("lethal_mask shape must match cost")
        if unknown_mask is None:
            self.unknown_mask = self.semantic_id == 0
        else:
            self.unknown_mask = np.ascontiguousarray(
                np.asarray(unknown_mask, dtype=bool)
            )
        if self.unknown_mask.shape != self.cost.shape:
            raise ValueError("unknown_mask shape must match cost")
        self.resolution_m = float(resolution_m)
        self.resolution = self.resolution_m
        self.origin_x = float(origin[0])
        self.origin_y = float(origin[1])
        self.origin_xy = (self.origin_x, self.origin_y)
        self.height = int(height)
        self.width = int(width)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        gx = int(math.floor((float(x) - self.origin_x) / self.resolution_m))
        gy = int(math.floor((float(y) - self.origin_y) / self.resolution_m))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        return (
            self.origin_x + (float(gx) + 0.5) * self.resolution_m,
            self.origin_y + (float(gy) + 0.5) * self.resolution_m,
        )


def _cell_center(
    origin_x: float, origin_y: float, resolution: float, gx: int, gy: int
) -> tuple[float, float]:
    return (
        float(origin_x) + (float(gx) + 0.5) * float(resolution),
        float(origin_y) + (float(gy) + 0.5) * float(resolution),
    )


def _make_scan(
    rays: list[tuple[float, float]],
    pose_xyyaw: tuple[float, float, float] = (0.0, 0.0, 0.0),
    config: ControllerConfig | None = None,
    angle_min: float = -math.pi / 2.0,
    angle_increment: float = math.pi / 180.0,
    num_rays: int = 181,
    sensor_offset_xy: tuple[float, float] = (0.22, 0.0),
):
    """Build a synthetic LaserScan from ``(angle_rad, range_m)`` pairs."""

    ranges = np.full(int(num_rays), np.inf, dtype=np.float64)
    for angle, distance in rays:
        index = int(round((float(angle) - angle_min) / angle_increment))
        if 0 <= index < ranges.size:
            ranges[index] = float(distance)
    return summarize_laser_scan(
        ranges,
        angle_min,
        angle_increment,
        pose_xyyaw,
        config if config is not None else ControllerConfig(),
        sensor_offset_xy=sensor_offset_xy,
    )


def _simulate_unicycle(
    path_xy,
    start: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dt: float = 0.05,
    max_steps: int = 6000,
    config: ControllerConfig | None = None,
):
    """Closed-loop differential-drive simulation of ``UgvPathController``."""

    controller = UgvPathController(config)
    controller.set_path(np.asarray(path_xy, dtype=float), 0.0)
    x, y, yaw = (float(v) for v in start)
    max_cross = 0.0
    saw_stuck = False
    last_cmd = None
    for step in range(int(max_steps)):
        cmd = controller.compute_control((x, y, yaw), step * dt)
        last_cmd = cmd
        max_cross = max(max_cross, abs(float(cmd.cross_track_error_m)))
        saw_stuck = saw_stuck or bool(cmd.stuck)
        if cmd.arrived:
            return {
                "arrived": True,
                "steps": step + 1,
                "time_s": step * dt,
                "max_cross_m": max_cross,
                "saw_stuck": saw_stuck,
                "x": x,
                "y": y,
                "yaw": yaw,
                "cmd": cmd,
            }
        x += float(cmd.linear_mps) * math.cos(yaw) * dt
        y += float(cmd.linear_mps) * math.sin(yaw) * dt
        yaw = (yaw + float(cmd.angular_radps) * dt + math.pi) % (
            2.0 * math.pi
        ) - math.pi
    return {
        "arrived": False,
        "steps": int(max_steps),
        "time_s": int(max_steps) * dt,
        "max_cross_m": max_cross,
        "saw_stuck": saw_stuck,
        "x": x,
        "y": y,
        "yaw": yaw,
        "cmd": last_cmd,
    }


def _right_turn_fillet_path(
    corner: tuple[float, float] = (5.0, 5.0), radius: float = 2.0, samples: int = 25
) -> np.ndarray:
    """Straight + 90-degree fillet + straight path (tangent changes by pi/2)."""

    corner_x, corner_y = corner
    center_x = corner_x - radius
    center_y = radius
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    for t in np.linspace(0.0, math.pi / 2.0, int(samples)):
        angle = -math.pi / 2.0 + float(t)
        points.append(
            (
                center_x + radius * math.cos(angle),
                center_y + radius * math.sin(angle),
            )
        )
    points.append((corner_x, corner_y))
    return np.asarray(points, dtype=float)


# ---------------------------------------------------------------------------
# 1. align_ugv_odom.py pure math
# ---------------------------------------------------------------------------


class TestAlignUgvOdomMath(unittest.TestCase):
    """Quaternion/matrix conversions and the map->odom rigid transform."""

    def test_quaternion_matrix_roundtrip(self) -> None:
        for yaw in (0.0, 0.3, -1.1, math.pi / 2.0, 2.2, -2.9):
            quaternion = align_ugv_odom.quaternion_from_yaw(yaw)
            matrix = align_ugv_odom.quaternion_to_matrix(quaternion)
            recovered = align_ugv_odom.matrix_to_quaternion(matrix)
            np.testing.assert_allclose(
                align_ugv_odom.quaternion_to_matrix(recovered), matrix, atol=1e-12
            )
            np.testing.assert_allclose(
                align_ugv_odom.matrix_to_quaternion(matrix[:3, :3]),
                recovered,
                atol=1e-12,
            )
            self.assertAlmostEqual(
                align_ugv_odom.yaw_from_quaternion(recovered),
                align_ugv_odom.wrap_angle(yaw),
                places=10,
            )
            self.assertGreaterEqual(float(recovered[3]), 0.0)
            self.assertAlmostEqual(float(np.linalg.norm(recovered)), 1.0, places=12)

        # A full 3-D rotation (not just yaw) must also round-trip.
        quaternion = align_ugv_odom.normalize_quaternion((0.2, -0.3, 0.4, 0.8))
        matrix = align_ugv_odom.quaternion_to_matrix(quaternion)
        recovered = align_ugv_odom.matrix_to_quaternion(matrix)
        np.testing.assert_allclose(
            align_ugv_odom.quaternion_to_matrix(recovered), matrix, atol=1e-12
        )
        dot = abs(float(np.dot(quaternion, recovered)))
        self.assertAlmostEqual(dot, 1.0, places=12)

    def test_map_to_odom_spawn_offset(self) -> None:
        identity = (0.0, 0.0, 0.0, 1.0)
        transform = align_ugv_odom.compute_map_to_odom_transform(
            (6.0, 0.0, 0.0), identity, (0.0, 0.0, 0.0), identity
        )
        np.testing.assert_allclose(transform[:3, 3], (6.0, 0.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(transform[:3, :3], np.eye(3), atol=1e-12)

        # Spawn (6, 0) vs odom (0, 0) expressed as ROS-like objects.
        world_pose = _Pose(_Vec3(6.0, 0.0, 0.0), _Quat(0.0, 0.0, 0.0, 1.0))
        odom_pose = _Pose(_Vec3(0.0, 0.0, 0.0), _Quat(0.0, 0.0, 0.0, 1.0))
        object_transform = align_ugv_odom.compute_map_to_odom_transform(
            world_pose, odom_pose
        )
        np.testing.assert_allclose(
            object_transform[:3, 3], (6.0, 0.0, 0.0), atol=1e-12
        )

    def test_map_to_odom_compensates_odom_yaw(self) -> None:
        world_pose = _Pose(_Vec3(6.0, 0.0, 0.0), _Quat(0.0, 0.0, 0.0, 1.0))
        odom_quaternion = align_ugv_odom.quaternion_from_yaw(math.pi / 2.0)
        odom_pose = _Pose(
            _Vec3(0.0, 0.0, 0.0),
            _Quat(*odom_quaternion),
        )
        transform = align_ugv_odom.compute_map_to_odom_transform(
            world_pose, odom_pose
        )
        np.testing.assert_allclose(transform[:3, 3], (6.0, 0.0, 0.0), atol=1e-12)

        mapped = align_ugv_odom.transform_pose(transform, odom_pose)
        self.assertIsInstance(mapped, _Pose)
        np.testing.assert_allclose(
            (mapped.position.x, mapped.position.y, mapped.position.z),
            (6.0, 0.0, 0.0),
            atol=1e-10,
        )
        self.assertAlmostEqual(
            align_ugv_odom.yaw_from_quaternion(
                (mapped.orientation.x, mapped.orientation.y,
                 mapped.orientation.z, mapped.orientation.w)
            ),
            0.0,
            places=9,
        )

    def test_transform_ros_like_pose_object(self) -> None:
        transform = align_ugv_odom.quaternion_to_matrix(
            align_ugv_odom.quaternion_from_yaw(math.pi / 2.0)
        )
        transform[:3, 3] = (6.0, 3.0, 0.0)
        pose = _Pose(_Vec3(0.0, 0.0, 0.0), _Quat(0.0, 0.0, 0.0, 1.0))

        mapped = align_ugv_odom.transform_pose(transform, pose)
        self.assertIsInstance(mapped, _Pose)
        np.testing.assert_allclose(
            (mapped.position.x, mapped.position.y, mapped.position.z),
            (6.0, 3.0, 0.0),
            atol=1e-10,
        )
        self.assertAlmostEqual(
            align_ugv_odom.yaw_from_quaternion(
                (mapped.orientation.x, mapped.orientation.y,
                 mapped.orientation.z, mapped.orientation.w)
            ),
            math.pi / 2.0,
            places=9,
        )
        # Input object must not be mutated.
        np.testing.assert_allclose(
            (pose.position.x, pose.position.y, pose.position.z),
            (0.0, 0.0, 0.0),
            atol=1e-12,
        )
        self.assertAlmostEqual(pose.orientation.w, 1.0)

        # Position/quaternion form and flat 7-vector form.
        position, quaternion = align_ugv_odom.transform_pose(
            transform, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)
        )
        np.testing.assert_allclose(position, (4.0, 4.0, 3.0), atol=1e-10)
        flat = align_ugv_odom.transform_pose(transform, np.array([1.0, 2.0, 3.0, 0, 0, 0, 1]))
        np.testing.assert_allclose(flat[:3], (4.0, 4.0, 3.0), atol=1e-10)

    def test_pose_representation_and_validation(self) -> None:
        matrix = align_ugv_odom.pose_to_matrix(
            ((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0))
        )
        np.testing.assert_allclose(matrix[:3, 3], (1.0, 2.0, 3.0), atol=1e-12)
        np.testing.assert_allclose(matrix[:3, :3], np.eye(3), atol=1e-12)

        np.testing.assert_allclose(
            align_ugv_odom.pose_to_matrix([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]),
            matrix,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            align_ugv_odom.pose_to_matrix(np.eye(3)),
            np.eye(4),
            atol=1e-12,
        )
        rotation_only = align_ugv_odom.matrix_to_pose(np.eye(4))
        np.testing.assert_allclose(rotation_only[0], (0.0, 0.0, 0.0))
        np.testing.assert_allclose(rotation_only[1], (0.0, 0.0, 0.0, 1.0))

        with self.assertRaises(ValueError):
            align_ugv_odom.normalize_quaternion((0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            align_ugv_odom.matrix_to_quaternion(np.eye(2))
        with self.assertRaises((ValueError, TypeError)):
            align_ugv_odom.compute_map_to_odom_transform(
                (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
            )


# ---------------------------------------------------------------------------
# 2. traversability_grid.py
# ---------------------------------------------------------------------------


class TestTraversabilityGrid(unittest.TestCase):
    """Chamfer distances, semantic/geometric classification, RGB rendering."""

    RESOLUTION = 0.5
    ORIGIN_X = -1.0
    ORIGIN_Y = -1.0
    BOUNDS = (-1.0, -1.0, 9.0, 5.0)

    # Cell coordinates used by the synthetic city fixture.
    ROAD = (2, 2)
    BUILDING = (5, 2)
    VEGETATION = (8, 2)
    GRASS = (11, 2)
    VEHICLE = (14, 2)
    INFLATION = (6, 2)
    CLEARANCE = (2, 8)
    STEEP = (4, 5)
    DYNAMIC = (9, 8)
    UNKNOWN = (18, 10)

    @classmethod
    def setUpClass(cls) -> None:
        cls.points, cls.labels = cls._build_point_cloud()
        cls.config = TraversabilityConfig(
            resolution_m=cls.RESOLUTION,
            padding_m=0.0,
            ground_min_z_m=-1.0,
            ground_max_z_m=0.65,
            clearance_min_z_m=0.25,
            clearance_max_z_m=1.80,
            obstacle_min_voxels=2,
            max_slope_deg=10.0,
            max_step_m=1.0,
            robot_radius_m=0.25,
            inflation_radius_m=0.90,
            unknown_cost=55,
        )
        dynamic = np.asarray([cls._center(*cls.DYNAMIC)])
        cls.grid = build_traversability_grid(
            cls.points,
            cls.labels,
            cls.config,
            bounds=cls.BOUNDS,
            dynamic_obstacles_xy=dynamic,
        )
        cls.wide_config = TraversabilityConfig(
            resolution_m=cls.RESOLUTION,
            padding_m=0.0,
            ground_min_z_m=-1.0,
            ground_max_z_m=0.65,
            clearance_min_z_m=0.25,
            clearance_max_z_m=1.80,
            obstacle_min_voxels=2,
            max_slope_deg=10.0,
            max_step_m=1.0,
            robot_radius_m=0.60,
            inflation_radius_m=1.20,
            unknown_cost=55,
        )
        cls.wide_grid = build_traversability_grid(
            cls.points, cls.labels, cls.wide_config, bounds=cls.BOUNDS
        )

    @classmethod
    def _center(cls, gx: int, gy: int) -> tuple[float, float]:
        return _cell_center(cls.ORIGIN_X, cls.ORIGIN_Y, cls.RESOLUTION, gx, gy)

    @classmethod
    def _build_point_cloud(cls):
        points: list[tuple[float, float, float]] = []
        labels: list[int] = []

        def add(gx: int, gy: int, z: float, label: int) -> None:
            x, y = cls._center(gx, gy)
            points.append((x, y, z))
            labels.append(int(label))

        # Flat semantic classes on one row.
        for gx, label in (
            (cls.ROAD[0], 1),
            (cls.BUILDING[0], 2),
            (cls.VEGETATION[0], 3),
            (cls.GRASS[0], 4),
            (cls.VEHICLE[0], 7),
            (cls.INFLATION[0], 1),
        ):
            add(gx, 2, 0.0, label)

        # Unknown-labelled geometry inside the robot clearance band.
        add(cls.CLEARANCE[0], cls.CLEARANCE[1], 1.20, 0)
        add(cls.CLEARANCE[0], cls.CLEARANCE[1], 1.30, 0)

        # A linear ground ramp: the 3x3 NaN-aware smoother preserves the
        # 0.3 m gradient, which is ~31 degrees over 0.5 m cells.
        for index, z in enumerate((0.0, 0.15, 0.30, 0.45, 0.60)):
            add(2 + index, 5, z, 1)

        return np.asarray(points, dtype=float), np.asarray(labels, dtype=np.int32)

    def test_chamfer_distance_accuracy(self) -> None:
        mask = np.zeros((7, 7), dtype=bool)
        mask[3, 3] = True
        distance = chamfer_distance_m(mask, 0.5)
        self.assertEqual(distance.shape, (7, 7))
        self.assertEqual(distance.dtype, np.float32)
        self.assertAlmostEqual(float(distance[3, 3]), 0.0, places=6)
        # Orthogonal, diagonal and multi-cell distances.
        self.assertAlmostEqual(float(distance[3, 4]), 0.5, places=5)
        self.assertAlmostEqual(float(distance[0, 3]), 1.5, places=5)
        self.assertAlmostEqual(
            float(distance[2, 2]), 0.5 * math.sqrt(2.0), places=5
        )
        self.assertAlmostEqual(
            float(distance[5, 5]), 2.0 * 0.5 * math.sqrt(2.0), places=5
        )

        empty = chamfer_distance_m(np.zeros((4, 5), dtype=bool), 0.25)
        self.assertTrue(np.isinf(empty).all())

        with self.assertRaises(ValueError):
            chamfer_distance_m(np.zeros((3,), dtype=bool), 0.5)
        with self.assertRaises(ValueError):
            chamfer_distance_m(mask, 0.0)

    def test_semantic_and_geometric_classification(self) -> None:
        grid = self.grid

        def at(cell):
            return int(grid.semantic_id[cell[1], cell[0]]), int(
                grid.cost[cell[1], cell[0]]
            )

        road_semantic, road_cost = at(self.ROAD)
        self.assertEqual(road_semantic, 1)
        self.assertEqual(road_cost, 1)
        self.assertFalse(bool(grid.raw_obstacle_mask[self.ROAD[1], self.ROAD[0]]))
        self.assertFalse(bool(grid.lethal_mask[self.ROAD[1], self.ROAD[0]]))
        self.assertFalse(bool(grid.unknown_mask[self.ROAD[1], self.ROAD[0]]))

        for cell, semantic in (
            (self.BUILDING, 2),
            (self.VEGETATION, 3),
            (self.VEHICLE, 7),
        ):
            self.assertEqual(at(cell)[0], semantic)
            self.assertEqual(at(cell)[1], 100)
            self.assertTrue(bool(grid.raw_obstacle_mask[cell[1], cell[0]]))
            self.assertTrue(bool(grid.lethal_mask[cell[1], cell[0]]))

        grass_semantic, grass_cost = at(self.GRASS)
        self.assertEqual(grass_semantic, 4)
        self.assertEqual(grass_cost, DEFAULT_SEMANTIC_COSTS[4])
        self.assertFalse(bool(grid.raw_obstacle_mask[self.GRASS[1], self.GRASS[0]]))

        # Unknown-labelled geometry in the clearance band is a hard obstacle.
        clearance_x, clearance_y = self.CLEARANCE
        self.assertTrue(bool(grid.raw_obstacle_mask[clearance_y, clearance_x]))
        self.assertTrue(bool(grid.lethal_mask[clearance_y, clearance_x]))
        self.assertTrue(bool(grid.unknown_mask[clearance_y, clearance_x]))
        self.assertEqual(int(grid.cost[clearance_y, clearance_x]), 100)

        # A >10 degree ramp is a steep-slope obstacle.
        steep_x, steep_y = self.STEEP
        self.assertGreater(float(grid.slope_deg[steep_y, steep_x]), 10.0)
        self.assertTrue(bool(grid.raw_obstacle_mask[steep_y, steep_x]))
        self.assertTrue(bool(grid.lethal_mask[steep_y, steep_x]))

        # A local LiDAR point becomes an Other(8) hard obstacle.
        dynamic_x, dynamic_y = self.DYNAMIC
        self.assertEqual(int(grid.semantic_id[dynamic_y, dynamic_x]), 8)
        self.assertTrue(bool(grid.raw_obstacle_mask[dynamic_y, dynamic_x]))
        self.assertTrue(bool(grid.lethal_mask[dynamic_y, dynamic_x]))
        self.assertFalse(bool(grid.unknown_mask[dynamic_y, dynamic_x]))

        # Unobserved space keeps the configured unknown cost and is not lethal.
        unknown_x, unknown_y = self.UNKNOWN
        self.assertTrue(bool(grid.unknown_mask[unknown_y, unknown_x]))
        self.assertFalse(bool(grid.lethal_mask[unknown_y, unknown_x]))
        self.assertEqual(
            int(grid.cost[unknown_y, unknown_x]), self.config.unknown_cost
        )

        # Inflation: a Road cell adjacent to a Building is not lethal but is
        # progressively penalised inside the inflation radius.
        inflation_x, inflation_y = self.INFLATION
        self.assertFalse(bool(grid.raw_obstacle_mask[inflation_y, inflation_x]))
        self.assertFalse(bool(grid.lethal_mask[inflation_y, inflation_x]))
        inflated_cost = int(grid.cost[inflation_y, inflation_x])
        self.assertGreater(inflated_cost, 1)
        self.assertLess(inflated_cost, 100)
        self.assertAlmostEqual(
            float(grid.dist_to_obstacle_m[inflation_y, inflation_x]), 0.5, places=5
        )

        # With a 0.6 m robot radius the same Road cell falls in the lethal band.
        self.assertFalse(
            bool(self.wide_grid.raw_obstacle_mask[inflation_y, inflation_x])
        )
        self.assertTrue(bool(self.wide_grid.lethal_mask[inflation_y, inflation_x]))
        self.assertEqual(int(self.wide_grid.cost[inflation_y, inflation_x]), 100)

    def test_build_validation(self) -> None:
        with self.assertRaises(TypeError):
            build_traversability_grid(
                self.points, self.labels, {"resolution_m": 0.5}
            )
        with self.assertRaises(ValueError):
            build_traversability_grid(
                self.points, self.labels[:-1], self.config, bounds=self.BOUNDS
            )
        with self.assertRaises(ValueError):
            build_traversability_grid(
                np.zeros((0, 3)), np.zeros(0, dtype=int), self.config
            )

    def test_render_costmap_size_and_north_up(self) -> None:
        semantic = np.asarray(
            (
                (1, 4),  # south row
                (4, 4),
                (2, 1),  # north row
            ),
            dtype=np.uint8,
        )
        height, width = semantic.shape
        cost = np.full((height, width), 50, dtype=np.int16)
        grid = TraversabilityGrid(
            origin_x=0.0,
            origin_y=0.0,
            resolution_m=1.0,
            width=width,
            height=height,
            cost=cost,
            semantic_id=semantic,
            ground_z=np.zeros((height, width), dtype=np.float32),
            slope_deg=np.zeros((height, width), dtype=np.float32),
            lethal_mask=np.zeros((height, width), dtype=bool),
            raw_obstacle_mask=np.zeros((height, width), dtype=bool),
            unknown_mask=np.zeros((height, width), dtype=bool),
            dist_to_obstacle_m=np.full(
                (height, width), np.inf, dtype=np.float32
            ),
        )

        image = render_costmap_rgb(grid, scale=1)
        self.assertEqual(image.shape, (height, width, 3))
        self.assertEqual(image.dtype, np.uint8)
        # Image row 0 is north (+Y), i.e. grid row height - 1.
        np.testing.assert_array_equal(image[0, 0], _EXPECTED_RGB[2])
        np.testing.assert_array_equal(image[0, 1], _EXPECTED_RGB[1])
        np.testing.assert_array_equal(image[2, 0], _EXPECTED_RGB[1])
        np.testing.assert_array_equal(image[2, 1], _EXPECTED_RGB[4])
        np.testing.assert_array_equal(image[1, 0], _EXPECTED_RGB[4])

        scaled = render_costmap_rgb(grid, scale=3)
        self.assertEqual(scaled.shape, (height * 3, width * 3, 3))
        np.testing.assert_array_equal(
            scaled[0:3, 0:3], np.broadcast_to(_EXPECTED_RGB[2], (3, 3, 3))
        )
        np.testing.assert_array_equal(
            scaled[6:9, 3:6], np.broadcast_to(_EXPECTED_RGB[4], (3, 3, 3))
        )

        decorated = render_costmap_rgb(
            grid,
            path_xy=np.asarray([(0.5, 0.5), (1.5, 2.5)]),
            ugv_pose=(0.5, 0.5, 0.0),
            goal_xy=(1.5, 2.5),
            uav_pose=(1.0, 1.0, 12.0),
            scale=2,
        )
        self.assertEqual(decorated.shape, (height * 2, width * 2, 3))
        self.assertEqual(decorated.dtype, np.uint8)

        with self.assertRaises(ValueError):
            render_costmap_rgb(grid, scale=0)
        with self.assertRaises(TypeError):
            render_costmap_rgb(object(), scale=1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. semantic_planner.py
# ---------------------------------------------------------------------------


class TestSemanticPlanner(unittest.TestCase):
    """Semantic-weighted A*, corner cutting, validation and unknown metrics."""

    @staticmethod
    def _grid(
        cost: np.ndarray,
        semantic: np.ndarray,
        lethal: np.ndarray | None = None,
        unknown: np.ndarray | None = None,
    ) -> _ArrayGrid:
        return _ArrayGrid(cost, semantic, lethal, unknown, resolution_m=1.0)

    def test_prefers_road_over_grass_shortcut(self) -> None:
        size = 40
        cost = np.full((size, size), float(DEFAULT_SEMANTIC_COSTS[4]))
        semantic = np.full((size, size), 4, dtype=np.uint8)
        road = np.zeros((size, size), dtype=bool)
        road[10, 2:38] = True          # horizontal main road
        road[10:21, 2] = True          # west connector
        road[10:21, 37] = True         # east connector
        cost[road] = float(DEFAULT_SEMANTIC_COSTS[1])
        semantic[road] = 1
        grid = self._grid(cost, semantic)

        result = plan_semantic_path(
            grid, (2.5, 20.5), (37.5, 20.5), PlannerConfig()
        )
        self.assertTrue(result.success, result.reason)
        self.assertGreater(result.road_ratio, 0.75)
        # The direct 35 m grass shortcut must be rejected in favour of the
        # road detour (up 10 m, across 35 m, down 10 m).
        self.assertGreater(result.length_m, 45.0)
        path = result.smooth_path_xy
        self.assertGreater(path.shape[0], 2)
        self.assertTrue(np.any(np.abs(path[:, 1] - 10.5) < 0.75))
        self.assertGreater(float(np.mean(path[:, 1])), 9.0)

    def test_avoids_building_wall(self) -> None:
        size = 30
        cost = np.ones((size, size), dtype=float)
        semantic = np.ones((size, size), dtype=np.uint8)
        lethal = np.zeros((size, size), dtype=bool)
        # A wall at x=15 blocks the direct path; a gap below y=11 forces a
        # detour around the building.
        lethal[11:30, 15] = True
        cost[lethal] = 100.0
        semantic[lethal] = 2
        grid = self._grid(cost, semantic, lethal)

        result = plan_semantic_path(
            grid, (2.5, 20.5), (27.5, 20.5), PlannerConfig()
        )
        self.assertTrue(result.success, result.reason)
        self.assertGreater(result.length_m, 27.0)
        path = result.smooth_path_xy
        gx = np.floor(path[:, 0]).astype(int)
        gy = np.floor(path[:, 1]).astype(int)
        self.assertFalse(np.any(semantic[gy, gx] == 2))
        self.assertFalse(np.any(lethal[gy, gx]))

    def test_diagonal_corner_cutting_and_smoothing_clearance(self) -> None:
        # A diagonal move between two lethal corners is rejected.
        size = 5
        cost = np.ones((size, size), dtype=float)
        semantic = np.ones((size, size), dtype=np.uint8)
        lethal = np.zeros((size, size), dtype=bool)
        lethal[1, 2] = True
        lethal[2, 1] = True
        cost[lethal] = 100.0
        corner_grid = self._grid(cost, semantic, lethal)
        self.assertFalse(
            line_is_traversable(corner_grid, (0.5, 0.5), (2.5, 2.5))
        )
        self.assertTrue(
            line_is_traversable(corner_grid, (0.5, 0.5), (0.5, 2.5))
        )

        # A corridor with a wall forces a turn; LOS pruning + two Chaikin
        # iterations must not cut through the lethal column.
        size = 30
        cost = np.ones((size, size), dtype=float)
        semantic = np.ones((size, size), dtype=np.uint8)
        lethal = np.zeros((size, size), dtype=bool)
        lethal[0:25, 15] = True
        cost[lethal] = 100.0
        grid = self._grid(cost, semantic, lethal)

        result = plan_semantic_path(
            grid,
            (2.5, 2.5),
            (27.5, 27.5),
            PlannerConfig(line_of_sight_prune=True, smooth_iterations=2),
        )
        self.assertTrue(result.success, result.reason)
        smooth = result.smooth_path_xy
        self.assertGreaterEqual(smooth.shape[0], 2)
        for index in range(smooth.shape[0] - 1):
            self.assertTrue(
                line_is_traversable(
                    grid, smooth[index], smooth[index + 1]
                ),
                msg=f"smooth segment {index} collides with lethal_mask",
            )
        for point in smooth:
            gx, gy = grid.world_to_grid(float(point[0]), float(point[1]))
            self.assertFalse(
                bool(grid.lethal_mask[gy, gx]),
                msg=f"smooth point {point} lies in a lethal cell",
            )

    def test_is_path_valid_detects_new_hard_obstacle(self) -> None:
        size = 20
        cost = np.ones((size, size), dtype=float)
        semantic = np.ones((size, size), dtype=np.uint8)
        lethal = np.zeros((size, size), dtype=bool)
        grid = self._grid(cost, semantic, lethal)

        result = plan_semantic_path(
            grid,
            (2.5, 10.5),
            (17.5, 10.5),
            PlannerConfig(line_of_sight_prune=True),
        )
        self.assertTrue(result.success, result.reason)
        path = result.smooth_path_xy
        valid, reason = is_path_valid(grid, path)
        self.assertTrue(valid, reason)

        # Off-path obstacle: still valid.
        grid.lethal_mask[5, 10] = True
        grid.cost[5, 10] = 100.0
        grid.semantic_id[5, 10] = 2
        valid, _ = is_path_valid(grid, path)
        self.assertTrue(valid)

        # New hard obstacle directly on the path: invalid.
        grid.lethal_mask[10, 10] = True
        grid.cost[10, 10] = 100.0
        grid.semantic_id[10, 10] = 2
        valid, reason = is_path_valid(grid, path)
        self.assertFalse(valid)
        self.assertIn("blocked", reason.lower())

    def test_unknown_ratio_and_centroids(self) -> None:
        height, width = 10, 30
        cost = np.ones((height, width), dtype=float)
        semantic = np.ones((height, width), dtype=np.uint8)
        unknown = np.zeros((height, width), dtype=bool)
        # Unknown band spanning the full height: there is no known detour.
        unknown[:, 10:20] = True
        cost[unknown] = 55.0
        semantic[unknown] = 0
        grid = self._grid(cost, semantic, unknown=unknown)

        result = plan_semantic_path(
            grid, (2.5, 5.5), (27.5, 5.5), PlannerConfig()
        )
        self.assertTrue(result.success, result.reason)
        # 10 unknown metres sampled every 0.5 m over a 25 m path -> 20 / 51.
        self.assertAlmostEqual(result.unknown_ratio, 20.0 / 51.0, delta=0.02)
        self.assertEqual(len(result.unknown_centroids_xy), 1)
        centroid_x, centroid_y = result.unknown_centroids_xy[0]
        self.assertAlmostEqual(centroid_x, 14.75, delta=0.75)
        self.assertAlmostEqual(centroid_y, 5.5, delta=0.25)
        self.assertIsInstance(result.unknown_centroids_xy[0], tuple)

        # A fully known path reports zero unknown fraction and no clusters.
        known_cost = np.ones((height, width), dtype=float)
        known_semantic = np.ones((height, width), dtype=np.uint8)
        known_grid = self._grid(known_cost, known_semantic)
        known_result = plan_semantic_path(
            known_grid, (2.5, 5.5), (27.5, 5.5), PlannerConfig()
        )
        self.assertTrue(known_result.success, known_result.reason)
        self.assertEqual(known_result.unknown_ratio, 0.0)
        self.assertEqual(known_result.unknown_centroids_xy, [])


# ---------------------------------------------------------------------------
# 4. ugv_controller.py
# ---------------------------------------------------------------------------


class TestUgvController(unittest.TestCase):
    """Laser sectors, closed-loop tracking, heading turns and the LiDAR shield."""

    def test_laser_sector_partition(self) -> None:
        config = ControllerConfig()

        # Front +/-22 degrees.
        summary = _make_scan([(0.0, 0.5)], config=config)
        self.assertAlmostEqual(summary.min_front_m, 0.5)
        self.assertTrue(math.isinf(summary.min_left_m))
        self.assertTrue(math.isinf(summary.min_right_m))
        self.assertTrue(summary.blocked)

        # A 55-degree roadside obstacle must not trigger the front stop.
        summary = _make_scan([(math.radians(55.0), 0.7)], config=config)
        self.assertTrue(math.isinf(summary.min_front_m))
        self.assertAlmostEqual(summary.min_left_m, 0.7)
        self.assertFalse(summary.blocked)

        # +18..+65 left-front and -65..-18 right-front sectors.
        summary = _make_scan(
            [(math.radians(30.0), 1.2), (math.radians(-30.0), 0.9)],
            config=config,
        )
        self.assertTrue(math.isinf(summary.min_front_m))
        self.assertAlmostEqual(summary.min_left_m, 1.2)
        self.assertAlmostEqual(summary.min_right_m, 0.9)
        self.assertFalse(summary.blocked)

        # Sector boundary membership.
        left_edge = _make_scan([(math.radians(18.0), 1.0)], config=config)
        self.assertAlmostEqual(left_edge.min_left_m, 1.0)
        self.assertAlmostEqual(left_edge.min_front_m, 1.0)
        outside_left = _make_scan([(math.radians(66.0), 0.8)], config=config)
        self.assertTrue(math.isinf(outside_left.min_left_m))
        self.assertTrue(math.isinf(outside_left.min_front_m))
        right_edge = _make_scan([(math.radians(-65.0), 0.9)], config=config)
        self.assertAlmostEqual(right_edge.min_right_m, 0.9)
        outside_right = _make_scan([(math.radians(-66.0), 0.9)], config=config)
        self.assertTrue(math.isinf(outside_right.min_right_m))

        # Invalid / out-of-range / self-occluded returns are filtered.
        ranges = np.full(181, np.inf, dtype=float)
        ranges[80] = 0.10    # below lidar_min_valid_m
        ranges[81] = 20.0    # above lidar_max_valid_m
        ranges[82] = np.inf
        ranges[83] = np.nan
        ranges[84] = 0.40    # exactly the configured minimum
        filtered = summarize_laser_scan(
            ranges, -math.pi / 2.0, math.pi / 180.0, (0.0, 0.0, 0.0), config
        )
        self.assertAlmostEqual(filtered.min_front_m, 0.40)
        self.assertTrue(filtered.blocked)
        self.assertEqual(filtered.obstacle_points_world.shape, (1, 2))

        empty = summarize_laser_scan(
            np.empty(0), 0.0, 0.1, (0.0, 0.0, 0.0), config
        )
        self.assertTrue(math.isinf(empty.min_front_m))
        self.assertEqual(empty.obstacle_points_world.shape, (0, 2))

    def test_laser_world_projection(self) -> None:
        summary = _make_scan(
            [(0.0, 1.0), (math.pi / 2.0, 2.0)],
            pose_xyyaw=(10.0, 5.0, math.pi / 2.0),
            sensor_offset_xy=(0.22, 0.0),
        )
        points = summary.obstacle_points_world
        self.assertEqual(points.shape, (2, 2))
        self.assertEqual(points.dtype, np.float32)
        # Sorted by range: 1.0 m straight ahead, then 2.0 m to the left.
        np.testing.assert_allclose(points[0], (10.0, 6.22), atol=1e-4)
        np.testing.assert_allclose(points[1], (8.0, 5.22), atol=1e-4)

    def test_closed_loop_straight_line(self) -> None:
        result = _simulate_unicycle([(0.0, 0.0), (10.0, 0.0)])
        self.assertTrue(result["arrived"], "straight path did not converge")
        self.assertLess(result["max_cross_m"], 0.05)
        self.assertLess(result["steps"], 1000)
        self.assertFalse(result["saw_stuck"])
        self.assertLess(math.hypot(result["x"] - 10.0, result["y"]), 0.65)
        self.assertEqual(result["cmd"].mode, "ARRIVED")

    def test_closed_loop_ninety_degree_fillet(self) -> None:
        path = _right_turn_fillet_path(corner=(5.0, 5.0), radius=2.0)
        # Confirm the geometric tangent really changes by 90 degrees.
        initial = math.atan2(path[1, 1] - path[0, 1], path[1, 0] - path[0, 0])
        final = math.atan2(path[-1, 1] - path[-2, 1], path[-1, 0] - path[-2, 0])
        self.assertAlmostEqual(final - initial, math.pi / 2.0, places=9)

        result = _simulate_unicycle(path)
        self.assertTrue(result["arrived"], "90-degree fillet did not converge")
        self.assertLess(result["max_cross_m"], 0.35)
        self.assertLess(math.hypot(result["x"] - 5.0, result["y"] - 5.0), 0.65)

    def test_large_heading_error_rotates_towards_tangent(self) -> None:
        controller = UgvPathController(ControllerConfig())
        controller.set_path(np.asarray([(0.0, 0.0), (0.0, 10.0)]), 0.0)
        x, y, yaw = 0.0, 0.0, math.pi
        errors = []
        dt = 0.05
        first_cmd = None
        for step in range(25):
            cmd = controller.compute_control((x, y, yaw), step * dt)
            if first_cmd is None:
                first_cmd = cmd
            errors.append(
                abs(
                    math.atan2(
                        math.sin(math.pi / 2.0 - yaw),
                        math.cos(math.pi / 2.0 - yaw),
                    )
                )
            )
            x += float(cmd.linear_mps) * math.cos(yaw) * dt
            y += float(cmd.linear_mps) * math.sin(yaw) * dt
            yaw = (yaw + float(cmd.angular_radps) * dt + math.pi) % (
                2.0 * math.pi
            ) - math.pi

        self.assertIsNotNone(first_cmd)
        self.assertEqual(first_cmd.mode, "ROTATE_IN_PLACE")
        self.assertEqual(first_cmd.linear_mps, 0.0)
        # Path tangent is +pi/2; from yaw=pi the shortest rotation is negative.
        self.assertLess(first_cmd.angular_radps, 0.0)
        self.assertLess(yaw, math.pi)
        for previous, current in zip(errors, errors[1:]):
            self.assertLessEqual(current, previous + 1e-9)
        self.assertLess(errors[-1], errors[0])
        self.assertGreater(y, 0.0)

    def test_emergency_avoiding_and_stuck(self) -> None:
        config = ControllerConfig()
        controller = UgvPathController(config)
        controller.set_path(np.asarray([(0.0, 0.0), (10.0, 0.0)]), 0.0)
        pose = (2.0, 0.0, 0.0)

        emergency = controller.compute_control(
            pose, 0.0,
            LidarScanSummary(min_front_m=0.50, min_left_m=math.inf,
                             min_right_m=math.inf),
        )
        self.assertEqual(emergency.mode, "EMERGENCY_STOP")
        self.assertEqual(emergency.linear_mps, 0.0)
        self.assertTrue(emergency.blocked)

        avoiding = controller.compute_control(
            pose, 0.0,
            LidarScanSummary(min_front_m=1.50, min_left_m=math.inf,
                             min_right_m=math.inf),
        )
        self.assertEqual(avoiding.mode, "AVOIDING")
        self.assertFalse(avoiding.blocked)
        self.assertGreater(avoiding.linear_mps, 0.0)
        self.assertLess(avoiding.linear_mps, config.max_linear_mps)

        # A 55-degree roadside obstacle is outside the front stop sector.
        roadside = controller.compute_control(
            pose, 0.0,
            LidarScanSummary(min_front_m=math.inf, min_left_m=0.70,
                             min_right_m=math.inf),
        )
        self.assertNotEqual(roadside.mode, "EMERGENCY_STOP")
        self.assertFalse(roadside.blocked)
        self.assertGreater(roadside.linear_mps, 0.0)
        # Repulsion from the left obstacle pushes the heading to the right.
        self.assertLess(roadside.angular_radps, 0.0)

        # Stuck detection: no displacement over the 8 s sliding window.
        stuck_controller = UgvPathController(config)
        stuck_controller.set_path(
            np.asarray([(0.0, 0.0), (10.0, 0.0)]), 0.0
        )
        stuck_cmd = None
        for step in range(120):
            stuck_cmd = stuck_controller.compute_control(
                (0.0, 0.0, 0.0), step * 0.1
            )
            if stuck_cmd.stuck:
                break
        self.assertIsNotNone(stuck_cmd)
        self.assertTrue(stuck_cmd.stuck)
        self.assertEqual(stuck_cmd.mode, "ROTATE_IN_PLACE")
        self.assertEqual(stuck_cmd.linear_mps, 0.0)


# ---------------------------------------------------------------------------
# 5. air_ground_coordinator.py
# ---------------------------------------------------------------------------


def _make_resolver_grid() -> _ArrayGrid:
    """100 x 100 city with 5-cell-wide orthogonal main roads."""

    size = 100
    semantic = np.full((size, size), 4, dtype=np.uint8)  # Grass background
    semantic[48:53, :] = 1                              # east-west road
    semantic[:, 48:53] = 1                              # north-south road
    cost = np.where(semantic == 1, 1.0, 38.0).astype(float)
    return _ArrayGrid(cost, semantic, resolution_m=1.0, origin=(0.0, 0.0))


def _road_cloud(x_values: np.ndarray):
    x = np.asarray(x_values, dtype=float)
    points = np.column_stack(
        (x, np.zeros_like(x), np.zeros_like(x))
    )
    labels = np.ones(x.shape[0], dtype=np.int32)
    return points, labels


def _plan_result_as_mapping(result) -> dict:
    """Adapt ``PlanResult`` to the mapping form accepted by the coordinator.

    ``AirGroundCoordinator`` normalises ``path``/``unknown_ratio`` mappings and
    raw arrays; it does not know the planner-specific ``smooth_path_xy`` field.
    The adapter keeps the real planner in the loop while exercising the
    coordinator state machine exactly as the ROS node does with a dict result.
    """

    return {
        "path": result.smooth_path_xy,
        "success": result.success,
        "unknown_ratio": result.unknown_ratio,
        "road_ratio": result.road_ratio,
        "reason": result.reason,
        "scout_target_xy": (
            result.unknown_centroids_xy[0]
            if result.unknown_centroids_xy
            else None
        ),
    }


class TestAirGroundCoordinator(unittest.TestCase):
    """Goal parsing, blind-spot scout state machine and high-level commands."""

    def test_resolve_mission_goal(self) -> None:
        grid = _make_resolver_grid()
        for text in ("42,44", "前往 x=42 y=44", "(42, 44)", "go to 42 44"):
            goal, reason = resolve_ugv_mission_goal(text, grid, (10.5, 50.5))
            self.assertIsNotNone(goal, text)
            np.testing.assert_allclose(goal, (42.0, 44.0), atol=1e-9)
            self.assertIn("坐标", reason)

        # Explicit coordinates do not need a map.
        goal, reason = resolve_ugv_mission_goal("42,44", None, (0.0, 0.0))
        np.testing.assert_allclose(goal, (42.0, 44.0), atol=1e-9)
        self.assertIn("直接坐标", reason)

        # Directional semantics: east-side main road.
        goal, reason = resolve_ugv_mission_goal(
            "东侧主路", grid, (10.5, 50.5)
        )
        self.assertIsNotNone(goal, reason)
        self.assertIn("东侧主路", reason)
        self.assertGreater(goal[0], 80.0)
        self.assertAlmostEqual(goal[1], 50.5, delta=1.0)

        # North-side variant confirms the axis convention (x east, y north).
        goal, reason = resolve_ugv_mission_goal(
            "北侧主路", grid, (50.5, 10.5)
        )
        self.assertIsNotNone(goal, reason)
        self.assertIn("北侧主路", reason)
        self.assertGreater(goal[1], 80.0)
        self.assertAlmostEqual(goal[0], 50.5, delta=1.0)

        # Out-of-bounds explicit coordinates are rejected (no far snap).
        goal, reason = resolve_ugv_mission_goal("999,999", grid, (10.5, 50.5))
        self.assertIsNone(goal)
        self.assertIn("范围", reason)

        goal, reason = resolve_ugv_mission_goal("hello", grid, (10.5, 50.5))
        self.assertIsNone(goal)
        self.assertIn("未识别", reason)

    def test_blind_spot_scout_cycle(self) -> None:
        # Two known Road patches separated by a 12 m unobserved gap.
        patch_a, labels_a = _road_cloud(np.arange(0.0, 4.01, 0.1))
        patch_b, labels_b = _road_cloud(np.arange(16.0, 20.01, 0.1))
        sparse_xyz = np.vstack((patch_a, patch_b))
        sparse_labels = np.concatenate((labels_a, labels_b))

        trav_cfg = TraversabilityConfig(
            resolution_m=0.4,
            padding_m=4.0,
            robot_radius_m=0.55,
            inflation_radius_m=1.10,
        )
        coordinator = AirGroundCoordinator(
            trav_cfg,
            PlannerConfig(),
            ControllerConfig(),
            CoordinatorConfig(
                enable_uav_scout=True,
                scout_unknown_ratio_threshold=0.25,
                replan_min_interval_s=0.0,
            ),
        )

        real_plan = semantic_planner.plan_semantic_path

        def plan_adapter(grid, start_xy, goal_xy, config=None):
            return _plan_result_as_mapping(
                real_plan(grid, start_xy, goal_xy, config)
            )

        with mock.patch.object(
            semantic_planner, "plan_semantic_path", plan_adapter
        ):
            coordinator.update_map(sparse_xyz, sparse_labels, 0.0)
            coordinator.set_goal((18.0, 0.0), "盲区侦察测试", 0.0)
            first = coordinator.step((2.0, 0.0, 0.0), 0.1)

            self.assertEqual(coordinator.state, STATE_WAITING_UAV_SCOUT)
            self.assertIsNotNone(first.scout_mission_request)
            request = first.scout_mission_request
            self.assertIn("mission", request)
            self.assertIn("主动补扫", request["mission"])
            self.assertGreater(float(request["budget_s"]), 0.0)
            self.assertEqual(len(request["target_xy"]), 2)
            self.assertGreater(first.status["unknown_ratio"], 0.25)
            self.assertEqual(first.cmd.linear_mps, 0.0)
            self.assertEqual(first.cmd.mode, STATE_WAITING_UAV_SCOUT)
            self.assertEqual(first.status["scout_requests"], 1)

            # UAV scouts the gap and the map comes back fully labelled Road.
            filled_xyz, filled_labels = _road_cloud(np.arange(0.0, 20.01, 0.1))
            coordinator.update_map(filled_xyz, filled_labels, 0.2)
            second = coordinator.step((2.0, 0.0, 0.0), 0.3)

            self.assertEqual(coordinator.state, STATE_NAVIGATING)
            self.assertLessEqual(second.status["unknown_ratio"], 0.25)
            self.assertIsNone(second.scout_mission_request)
            self.assertNotEqual(second.cmd.mode, STATE_WAITING_UAV_SCOUT)
            self.assertGreater(second.cmd.linear_mps, 0.0)
            self.assertTrue(second.replanned)

    def test_stop_resume_return_start_commands(self) -> None:
        xyz, labels = _road_cloud(np.arange(0.0, 20.01, 0.1))
        trav_cfg = TraversabilityConfig(
            resolution_m=0.4,
            padding_m=4.0,
            robot_radius_m=0.55,
            inflation_radius_m=1.10,
        )
        coordinator = AirGroundCoordinator(
            trav_cfg,
            PlannerConfig(),
            ControllerConfig(),
            CoordinatorConfig(enable_uav_scout=False, replan_min_interval_s=0.0),
        )
        coordinator.update_map(xyz, labels, 0.0)
        coordinator.set_goal((18.0, 0.0), "命令测试", 0.0)
        navigating = coordinator.step((2.0, 0.0, 0.0), 0.1)
        self.assertEqual(coordinator.state, STATE_NAVIGATING, navigating.status)

        stopped = coordinator.handle_command("stop")
        self.assertTrue(stopped["ok"])
        self.assertEqual(stopped["state"], STATE_STOPPED)
        stopped_frame = coordinator.step((2.0, 0.0, 0.0), 0.2)
        self.assertEqual(coordinator.state, STATE_STOPPED)
        self.assertEqual(stopped_frame.cmd.mode, STATE_STOPPED)
        self.assertEqual(stopped_frame.cmd.linear_mps, 0.0)

        resumed = coordinator.handle_command("resume")
        self.assertTrue(resumed["ok"])
        self.assertEqual(resumed["state"], STATE_NAVIGATING)
        self.assertIn("恢复", resumed["reason"])

        returned = coordinator.handle_command("return_start")
        self.assertTrue(returned["ok"])
        self.assertEqual(returned["state"], STATE_PLANNING)
        self.assertIsNotNone(returned["goal_xy"])
        np.testing.assert_allclose(returned["goal_xy"], (2.0, 0.0), atol=1e-9)
        self.assertIn("返回起点", returned["reason"])
        self.assertEqual(coordinator.get_status()["mission_text"], "return_start")

        unsupported = coordinator.handle_command("fly")
        self.assertFalse(unsupported["ok"])
        self.assertIn("不支持", unsupported["reason"])


# ---------------------------------------------------------------------------
# 6. Real 4.34M-voxel small-city map (skipped when the artifact is absent)
# ---------------------------------------------------------------------------


class TestRealSmallCityMapPlanning(unittest.TestCase):
    """Integration test on the captured low-altitude small-city semantic map."""

    def test_plan_from_spawn_to_far_corner(self) -> None:
        if not os.path.isfile(_REAL_MAP_PATH):
            self.skipTest(f"real map artifact not found: {_REAL_MAP_PATH}")

        with np.load(_REAL_MAP_PATH, allow_pickle=False) as data:
            if "xyz" not in data.files or "labels" not in data.files:
                self.skipTest("real map artifact lacks xyz/labels arrays")
            xyz = np.asarray(data["xyz"])
            labels = np.asarray(data["labels"])
            voxel_m = float(data["voxel_m"]) if "voxel_m" in data.files else 0.0

        self.assertGreater(xyz.shape[0], 1_000_000)
        self.assertEqual(xyz.shape[0], labels.shape[0])
        self.assertLess(abs(voxel_m - 0.08), 1e-6)

        trav_cfg = TraversabilityConfig(
            resolution_m=0.20,
            padding_m=4.0,
            robot_radius_m=0.55,
            inflation_radius_m=1.10,
        )
        grid = build_traversability_grid(xyz, labels, trav_cfg)
        del xyz, labels

        self.assertGreater(grid.width, 100)
        self.assertGreater(grid.height, 100)
        self.assertTrue(np.any(grid.semantic_id == 1))

        started = time.perf_counter()
        result = plan_semantic_path(
            grid,
            (6.0, 0.0),
            (42.0, 44.0),
            PlannerConfig(snap_radius_m=6.0),
        )
        wall_ms = (time.perf_counter() - started) * 1000.0

        self.assertTrue(result.success, result.reason)
        self.assertGreater(result.road_ratio, 0.60)
        self.assertLess(wall_ms, 1000.0)
        self.assertLess(result.elapsed_ms, 1000.0)
        self.assertGreater(result.smooth_path_xy.shape[0], 2)
        self.assertGreater(result.length_m, 50.0)
        np.testing.assert_allclose(
            result.raw_path_xy[0], (6.0, 0.0), atol=1.5
        )


class TestLocalizationStatsSummary(unittest.TestCase):
    def test_summarize_localization_stats_handles_missing_and_reg(self) -> None:
        import ugv_nav_node  # noqa: PLC0415

        empty = ugv_nav_node._summarize_localization_stats(None)
        self.assertEqual(empty["localization_mode"], "unknown")

        stats = ugv_nav_node._summarize_localization_stats(
            {
                "localization_mode": "reg",
                "locked": True,
                "xy_rmse_m": 0.31,
                "locked_xy_rmse_m": 0.28,
                "max_err_xy_m": 0.81,
                "locked_max_err_xy_m": 0.72,
                "reg_attempts": 100,
                "reg_accepted": 75,
                "reg_rejected": 25,
                "consecutive_rejects": 0,
                "relock_count": 1,
            }
        )
        self.assertEqual(stats["localization_mode"], "reg")
        self.assertTrue(stats["locked"])
        self.assertAlmostEqual(stats["reg_reject_ratio"], 0.25, places=6)
        self.assertEqual(stats["relock_count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
