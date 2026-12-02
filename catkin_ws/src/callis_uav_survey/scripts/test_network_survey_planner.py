#!/usr/bin/env python3
"""Unit tests for V1-02 multi-intersection network_planner modules."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from callis_uav_survey.network_planner.exporter import export_survey_route_json
from callis_uav_survey.network_planner.graph_loader import load_road_graph
from callis_uav_survey.network_planner.route_order import plan_eulerian_coverage
from callis_uav_survey.network_planner.waypoint_sampler import (
    sample_network_waypoints,
    unwrap_yaw_deg,
)


def _sample_grid_graph_dict() -> dict:
    # 2x2 grid with 4 nodes and 5 edges (including a diagonal / cross) + 1 dead-end spur
    return {
        "schema_version": 1,
        "frame_id": "callis_map",
        "extractor": "sam_road",
        "nodes": [
            {"node_id": 0, "x_m": 0.0, "y_m": 0.0, "kind": "junction", "confidence": 0.9},
            {"node_id": 1, "x_m": 40.0, "y_m": 0.0, "kind": "junction", "confidence": 0.9},
            {"node_id": 2, "x_m": 40.0, "y_m": 40.0, "kind": "junction", "confidence": 0.9},
            {"node_id": 3, "x_m": 0.0, "y_m": 40.0, "kind": "junction", "confidence": 0.9},
            {"node_id": 4, "x_m": 70.0, "y_m": 0.0, "kind": "endpoint", "confidence": 0.8},
        ],
        "edges": [
            {"edge_id": 0, "start_node": 0, "end_node": 1, "polyline_xy_m": [[0, 0], [20, 0.5], [40, 0]], "width_m": 8.0, "confidence": 0.9},
            {"edge_id": 1, "start_node": 1, "end_node": 2, "polyline_xy_m": [[40, 0], [40, 40]], "width_m": 8.0, "confidence": 0.9},
            {"edge_id": 2, "start_node": 2, "end_node": 3, "polyline_xy_m": [[40, 40], [0, 40]], "width_m": 8.0, "confidence": 0.9},
            {"edge_id": 3, "start_node": 3, "end_node": 0, "polyline_xy_m": [[0, 40], [0, 0]], "width_m": 8.0, "confidence": 0.9},
            {"edge_id": 4, "start_node": 1, "end_node": 4, "polyline_xy_m": [[40, 0], [70, 0]], "width_m": 8.0, "confidence": 0.8},
        ],
    }


class TestNetworkSurveyPlanner(unittest.TestCase):
    def test_unwrap_yaw_shortest_arc(self) -> None:
        self.assertAlmostEqual(unwrap_yaw_deg(175.0, -175.0), 185.0)
        self.assertAlmostEqual(unwrap_yaw_deg(-175.0, 175.0), -185.0)
        self.assertAlmostEqual(unwrap_yaw_deg(0.0, 90.0), 90.0)

    def test_cpp_coverage_and_route_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "road_graph.json"
            gp.write_text(json.dumps(_sample_grid_graph_dict()), encoding="utf-8")
            graph = load_road_graph(gp, simplify_tolerance_m=2.0, takeoff_xy_m=(3.0, 0.0))
            self.assertEqual(len(graph.edges), 5)

            start_id, segments, stats = plan_eulerian_coverage(graph, takeoff_xy_m=(3.0, 0.0))
            self.assertEqual(stats["num_unique_edges_covered"], 5)
            # Closed tour starts and ends at start_id
            self.assertEqual(segments[0].start_node, start_id)
            self.assertEqual(segments[-1].end_node, start_id)

            wps, settles, metrics = sample_network_waypoints(segments, takeoff_xy_m=(3.0, 0.0), speed_mps=1.5)
            out_path = Path(td) / "route.json"
            payload = export_survey_route_json(out_path, "test_city", wps, settles, metrics, (3.0, 0.0), speed_mps=1.5)
            reloaded = json.loads(out_path.read_text(encoding="utf-8"))

            # Exact collect_mapping_run.py invariants
            pts = reloaded["waypoints"]
            self.assertGreaterEqual(len(pts), 4)
            self.assertAlmostEqual(pts[0]["x_m"], 0.0, places=6)
            self.assertAlmostEqual(pts[0]["y_m"], 0.0, places=6)
            self.assertAlmostEqual(pts[-1]["x_m"], 0.0, places=6)
            self.assertAlmostEqual(pts[-1]["y_m"], 0.0, places=6)
            for a, b in zip(pts, pts[1:]):
                self.assertGreater(math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"]), 1e-3)
                self.assertLessEqual(abs(b["yaw_deg"] - a["yaw_deg"]), 180.001)
            route_len = sum(math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"]) for a, b in zip(pts, pts[1:]))
            self.assertAlmostEqual(route_len, reloaded["expected_length_m"], places=6)
            self.assertEqual(len(reloaded["waypoint_settle_seconds"]), len(pts) - 1)


if __name__ == "__main__":
    unittest.main()
