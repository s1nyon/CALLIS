#!/usr/bin/env python3
"""Unit tests for :mod:`callis_satellite_roads.route_planner`.

The route planner is a pure-Python ``[shared]`` module.  The test deliberately
loads it by file path so the test itself does not require ROS, NumPy, or a
catkin workspace overlay.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
PACKAGE_DIR = HERE.parents[1]
PLANNER_PATH = PACKAGE_DIR / "src" / "callis_satellite_roads" / "route_planner.py"
REPO_ROOT = HERE.parents[4]
SMALL_CITY_GRAPH = (
    REPO_ROOT
    / "artifacts"
    / "sitl"
    / "small_city_sam_road_20261129"
    / "sam_road_gsd0p5"
    / "road_graph.json"
)


def _load_route_planner():
    module_name = "_callis_route_planner_under_test"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, str(PLANNER_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load route_planner.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


route_planner = _load_route_planner()
SamRoadRoutePlanner = route_planner.SamRoadRoutePlanner
SamRoadRouteResult = route_planner.SamRoadRouteResult


def _graph(nodes, edges, frame_id="callis_map"):
    return {"frame_id": frame_id, "nodes": nodes, "edges": edges}


def _node(node_id, x, y):
    return {"node_id": node_id, "x_m": float(x), "y_m": float(y)}


def _edge(edge_id, u, v, points):
    return {
        "edge_id": edge_id,
        "start_node": u,
        "end_node": v,
        "polyline_xy_m": [[float(x), float(y)] for x, y in points],
    }


def _t_junction_graph():
    """A T junction: west--centre--east, with a north branch."""
    return _graph(
        [
            _node(1, -20, 0),
            _node(2, 0, 0),
            _node(3, 20, 0),
            _node(4, 0, 20),
        ],
        [
            _edge(0, 1, 2, [(-20, 0), (0, 0)]),
            _edge(1, 2, 3, [(0, 0), (20, 0)]),
            _edge(2, 2, 4, [(0, 0), (0, 20)]),
        ],
    )


def _grid_with_long_detour_graph():
    """A rectangular grid whose top/left route is twice the bottom route."""
    return _graph(
        [
            _node(0, 0, 0),
            _node(1, 20, 0),
            _node(2, 20, 10),
            _node(3, 0, 10),
        ],
        [
            _edge(0, 0, 1, [(0, 0), (20, 0)]),
            _edge(1, 1, 2, [(20, 0), (20, 10)]),
            _edge(2, 2, 3, [(20, 10), (0, 10)]),
            _edge(3, 3, 0, [(0, 10), (0, 0)]),
        ],
    )


def _straight_graph(length=100.0):
    return _graph(
        [_node(0, 0, 0), _node(1, length, 0)],
        [_edge(0, 0, 1, [(0, 0), (length, 0)])],
    )


class RoutePlannerGeometryTests(unittest.TestCase):
    def test_t_junction_shortest_path(self):
        planner = SamRoadRoutePlanner(_t_junction_graph())
        result = planner.plan_world((-19.0, 0.0), (19.0, 0.0), direct_fallback_dist_m=0.0)

        self.assertTrue(result.ok)
        self.assertTrue(result.used_graph)
        self.assertAlmostEqual(result.road_length_m, 38.0, places=6)
        self.assertAlmostEqual(result.total_length_m, 38.0, places=6)
        self.assertEqual(len(result.polyline_world), 3)
        self.assertAlmostEqual(result.polyline_world[1][0], 0.0, places=6)
        self.assertAlmostEqual(result.polyline_world[1][1], 0.0, places=6)
        self.assertAlmostEqual(result.polyline_map[1][0], -3.0, places=6)

    def test_grid_shortest_path_chooses_bottom_route(self):
        planner = SamRoadRoutePlanner(_grid_with_long_detour_graph())
        result = planner.plan_world((-1.0, 0.0), (21.0, 0.0), direct_fallback_dist_m=0.0)

        self.assertTrue(result.ok)
        self.assertTrue(result.used_graph)
        # Bottom edge is 20 m; the other three sides total 40 m.
        self.assertAlmostEqual(result.road_length_m, 20.0, places=6)
        self.assertAlmostEqual(result.total_length_m, 20.0, places=6)
        self.assertAlmostEqual(max(p[1] for p in result.polyline_world), 0.0, places=6)

    def test_same_edge_projection_uses_exact_sub_polyline(self):
        planner = SamRoadRoutePlanner(_straight_graph())
        result = planner.plan_map((20.0, 0.0), (80.0, 0.0), direct_fallback_dist_m=0.0)

        self.assertTrue(result.ok)
        self.assertTrue(result.used_graph)
        self.assertAlmostEqual(result.road_length_m, 60.0, places=6)
        self.assertAlmostEqual(result.total_length_m, 60.0, places=6)
        self.assertAlmostEqual(result.polyline_map[0][0], 20.0, places=6)
        self.assertAlmostEqual(result.polyline_map[-1][0], 80.0, places=6)

    def test_same_edge_reverse_direction(self):
        planner = SamRoadRoutePlanner(_straight_graph())
        result = planner.plan_map((80.0, 0.0), (20.0, 0.0), direct_fallback_dist_m=0.0)

        self.assertTrue(result.ok)
        self.assertTrue(result.used_graph)
        self.assertAlmostEqual(result.road_length_m, 60.0, places=6)
        self.assertGreater(result.polyline_map[0][0], result.polyline_map[-1][0])

    def test_snap_connectors_are_prepended_and_appended(self):
        planner = SamRoadRoutePlanner(_straight_graph())
        result = planner.plan_map((5.0, 5.0), (95.0, 5.0), direct_fallback_dist_m=12.0)

        self.assertTrue(result.ok)
        self.assertTrue(result.used_graph)
        self.assertAlmostEqual(result.road_length_m, 90.0, places=6)
        self.assertAlmostEqual(result.total_length_m, 100.0, places=6)
        self.assertAlmostEqual(result.polyline_map[0][0], 5.0, places=6)
        self.assertAlmostEqual(result.polyline_map[0][1], 5.0, places=6)
        self.assertAlmostEqual(result.polyline_map[-1][0], 95.0, places=6)
        self.assertAlmostEqual(result.polyline_map[-1][1], 5.0, places=6)
        self.assertAlmostEqual(result.snapped_start_world[0], 8.0, places=6)
        self.assertAlmostEqual(result.snapped_start_world[1], 0.0, places=6)

    def test_missing_polyline_falls_back_to_endpoint_nodes(self):
        graph = _graph(
            [_node(0, 0, 0), _node(1, 10, 0)],
            [{"edge_id": 0, "start_node": 0, "end_node": 1}],
        )
        planner = SamRoadRoutePlanner(graph)
        result = planner.plan_world((1.0, 0.0), (9.0, 0.0), direct_fallback_dist_m=0.0)
        self.assertTrue(result.ok)
        self.assertTrue(result.used_graph)
        self.assertAlmostEqual(result.road_length_m, 8.0, places=6)


class RoutePlannerFallbackTests(unittest.TestCase):
    def test_short_distance_uses_direct_fallback(self):
        planner = SamRoadRoutePlanner(_straight_graph())
        result = planner.plan_map((20.0, 0.0), (25.0, 0.0))

        self.assertTrue(result.ok)
        self.assertFalse(result.used_graph)
        self.assertIn("direct_fallback", result.reason)
        self.assertAlmostEqual(result.total_length_m, 5.0, places=6)
        self.assertAlmostEqual(result.road_length_m, 0.0, places=6)
        self.assertEqual(result.polyline_map[0], (20.0, 0.0))
        self.assertEqual(result.polyline_map[-1], (25.0, 0.0))

    def test_empty_graph_uses_direct_fallback(self):
        planner = SamRoadRoutePlanner(_graph([], []))
        result = planner.plan_map((1.0, 2.0), (40.0, 50.0))

        self.assertTrue(result.ok)
        self.assertFalse(result.used_graph)
        self.assertEqual(result.reason, "direct_fallback_no_edges")
        self.assertAlmostEqual(result.total_length_m, math.hypot(39.0, 48.0), places=6)
        self.assertEqual(result.waypoints_map[-1][:2], (40.0, 50.0))

    def test_excessive_snap_distance_uses_direct_fallback(self):
        planner = SamRoadRoutePlanner(_straight_graph())
        start = (500.0, 500.0)
        goal = (600.0, 500.0)
        result = planner.plan_map(start, goal)

        self.assertTrue(result.ok)
        self.assertFalse(result.used_graph)
        self.assertEqual(result.reason, "direct_fallback_snap_distance_too_large")
        self.assertAlmostEqual(result.total_length_m, 100.0, places=6)
        self.assertEqual(result.polyline_map[0], start)
        self.assertEqual(result.polyline_map[-1], goal)

    def test_invalid_coordinates_return_failed_result(self):
        planner = SamRoadRoutePlanner(_straight_graph())
        for bad in [(float("nan"), 0.0), (float("inf"), 1.0), (1.0,), None]:
            with self.subTest(bad=bad):
                result = planner.plan_map(bad, (2.0, 2.0))
                self.assertFalse(result.ok)
                self.assertIn("invalid", result.reason.lower())
                self.assertEqual(result.waypoints_map, [])
                self.assertFalse(result.used_graph)

    def test_degenerate_start_equals_goal(self):
        planner = SamRoadRoutePlanner(_straight_graph())
        result = planner.plan_map((25.0, 4.0), (25.0, 4.0))

        self.assertTrue(result.ok)
        self.assertFalse(result.used_graph)
        self.assertEqual(result.reason, "degenerate_start_equals_goal")
        self.assertAlmostEqual(result.total_length_m, 0.0, places=9)
        self.assertAlmostEqual(result.road_length_m, 0.0, places=9)
        self.assertGreaterEqual(len(result.waypoints_map), 1)
        self.assertAlmostEqual(result.snapped_start_world[0], 28.0, places=6)
        self.assertAlmostEqual(result.snapped_start_world[1], 0.0, places=6)


class RoutePlannerFrameAndSamplingTests(unittest.TestCase):
    def test_world_map_conversion_with_default_origin(self):
        planner = SamRoadRoutePlanner(_graph([], []), map_origin_xy=(3.0, 0.0))
        self.assertEqual(planner.map_origin_xy, (3.0, 0.0))
        self.assertEqual(planner.world_to_map(5.0, 2.0), (2.0, 2.0))
        self.assertEqual(planner.map_to_world(2.0, 2.0), (5.0, 2.0))
        self.assertEqual(planner.world_to_map(3.0, 0.0), (0.0, 0.0))

    def test_plan_world_and_plan_map_are_consistent(self):
        planner = SamRoadRoutePlanner(_straight_graph(), map_origin_xy=(3.0, 0.0))
        world_result = planner.plan_world((23.0, 0.0), (83.0, 0.0), direct_fallback_dist_m=0.0)
        map_result = planner.plan_map((20.0, 0.0), (80.0, 0.0), direct_fallback_dist_m=0.0)

        self.assertTrue(world_result.ok)
        self.assertTrue(map_result.ok)
        self.assertAlmostEqual(world_result.total_length_m, map_result.total_length_m, places=6)
        for world_point, map_point in zip(world_result.waypoints_world, map_result.waypoints_map):
            self.assertAlmostEqual(world_point[0], map_point[0] + 3.0, places=6)
            self.assertAlmostEqual(world_point[1], map_point[1], places=6)
            self.assertAlmostEqual(world_point[2], map_point[2], places=6)
            self.assertAlmostEqual(world_point[3], map_point[3], places=6)
        self.assertEqual(
            tuple(world_result.polyline_world[-1]),
            (map_result.polyline_map[-1][0] + 3.0, map_result.polyline_map[-1][1]),
        )

    def test_waypoint_spacing_subdivision_and_forward_yaw(self):
        planner = SamRoadRoutePlanner(_straight_graph())
        result = planner.plan_map(
            (0.0, 0.0),
            (100.0, 0.0),
            altitude_m=9.5,
            max_segment_m=16.0,
            min_waypoint_spacing_m=4.0,
            direct_fallback_dist_m=0.0,
        )

        self.assertTrue(result.ok)
        self.assertGreater(len(result.waypoints_map), 2)
        points = result.waypoints_map
        self.assertTrue(all(wp[2] == 9.5 for wp in points))
        for index in range(len(points) - 1):
            self.assertLessEqual(
                math.hypot(points[index + 1][0] - points[index][0],
                           points[index + 1][1] - points[index][1]),
                16.0 + 1e-6,
            )
            self.assertGreaterEqual(
                math.hypot(points[index + 1][0] - points[index][0],
                           points[index + 1][1] - points[index][1]),
                4.0 - 1e-6,
            )
        for wp in points:
            self.assertAlmostEqual(wp[3], 0.0, places=6)
        self.assertAlmostEqual(points[-1][0], 100.0, places=6)

    def test_first_waypoint_is_dropped_when_inside_two_metres(self):
        planner = SamRoadRoutePlanner(_straight_graph())
        result = planner.plan_map((0.0, 0.0), (50.0, 0.0), direct_fallback_dist_m=0.0)

        self.assertTrue(result.ok)
        self.assertGreaterEqual(len(result.waypoints_map), 2)
        self.assertGreater(result.waypoints_map[0][0], 2.0)

    def test_result_to_dict_contains_all_fields(self):
        planner = SamRoadRoutePlanner(_straight_graph())
        result = planner.plan_map((10.0, 0.0), (90.0, 0.0), direct_fallback_dist_m=0.0)
        payload = result.to_dict()

        self.assertIsInstance(result, SamRoadRouteResult)
        self.assertEqual(
            set(payload),
            {
                "ok",
                "reason",
                "waypoints_map",
                "waypoints_world",
                "polyline_world",
                "polyline_map",
                "snapped_start_world",
                "snapped_goal_world",
                "total_length_m",
                "road_length_m",
                "used_graph",
            },
        )
        self.assertEqual(len(payload["waypoints_map"][0]), 4)
        json.dumps(payload)  # must be JSON-serialisable

    def test_from_json_round_trip(self):
        graph = _straight_graph()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "road_graph.json"
            path.write_text(json.dumps(graph), encoding="utf-8")
            planner = SamRoadRoutePlanner.from_json(path, map_origin_xy=(3.0, 0.0))
            self.assertEqual(planner.num_nodes, 2)
            self.assertEqual(planner.num_edges, 1)
            result = planner.plan_map((10.0, 0.0), (90.0, 0.0), direct_fallback_dist_m=0.0)
            self.assertTrue(result.ok)
            self.assertAlmostEqual(result.road_length_m, 80.0, places=6)


class RoutePlannerSmallCityTests(unittest.TestCase):
    def test_real_small_city_graph_0_0_to_42_44(self):
        if not SMALL_CITY_GRAPH.is_file():
            self.skipTest("small-city SAM-Road graph is not available")
        planner = SamRoadRoutePlanner.from_json(SMALL_CITY_GRAPH)
        result = planner.plan_map((0.0, 0.0), (42.0, 44.0), altitude_m=7.0)

        self.assertTrue(result.ok, result.reason)
        self.assertTrue(result.used_graph, result.reason)
        self.assertGreater(result.road_length_m, 80.0)
        self.assertGreater(result.total_length_m, result.road_length_m)
        self.assertAlmostEqual(result.polyline_map[-1][0], 42.0, places=6)
        self.assertAlmostEqual(result.polyline_map[-1][1], 44.0, places=6)
        self.assertAlmostEqual(result.waypoints_world[-1][0], 45.0, places=6)
        self.assertAlmostEqual(result.waypoints_world[-1][1], 44.0, places=6)
        self.assertAlmostEqual(result.snapped_start_world[0], 3.0, places=4)
        self.assertTrue(all(math.isfinite(value) for wp in result.waypoints_world for value in wp))
        self.assertTrue(all(len(wp) == 4 for wp in result.waypoints_map))


if __name__ == "__main__":
    unittest.main(verbosity=2)