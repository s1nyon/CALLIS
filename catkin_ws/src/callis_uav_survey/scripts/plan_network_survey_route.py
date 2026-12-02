#!/usr/bin/env python3
"""CLI: Plan a multi-intersection UAV survey route from a V1-01 RoadGraph JSON (V1-02)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from callis_uav_survey.network_planner.exporter import (  # noqa: E402
    export_survey_route_json,
    inspect_world_clearance,
)
from callis_uav_survey.network_planner.graph_loader import load_road_graph  # noqa: E402
from callis_uav_survey.network_planner.route_order import plan_eulerian_coverage  # noqa: E402
from callis_uav_survey.network_planner.waypoint_sampler import sample_network_waypoints  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--road-graph", type=Path, required=True, help="Input V1-01 road_graph.json")
    p.add_argument("--output", type=Path, required=True, help="Output survey route JSON")
    p.add_argument("--route-name", type=str, default="callis_7m_small_city_sam_road")
    p.add_argument("--takeoff-x", type=float, default=3.0)
    p.add_argument("--takeoff-y", type=float, default=0.0)
    p.add_argument("--altitude", type=float, default=7.0)
    p.add_argument("--speed", type=float, default=1.5)
    p.add_argument("--hover-seconds", type=float, default=8.0)
    p.add_argument("--min-edge-confidence", type=float, default=0.0)
    p.add_argument("--simplify-tolerance", type=float, default=2.5)
    p.add_argument("--corner-settle", type=float, default=1.5)
    p.add_argument("--check-world", type=Path, default=None, help="Optional Gazebo .world for preflight clearance check")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    takeoff = (args.takeoff_x, args.takeoff_y)
    graph = load_road_graph(
        args.road_graph,
        min_edge_confidence=args.min_edge_confidence,
        simplify_tolerance_m=args.simplify_tolerance,
        takeoff_xy_m=takeoff,
        keep_connected_component=True,
    )
    start_node_id, segments, tour_stats = plan_eulerian_coverage(graph, takeoff_xy_m=takeoff)
    waypoints, settles, metrics = sample_network_waypoints(
        segments=segments,
        takeoff_xy_m=takeoff,
        corner_settle_s=args.corner_settle,
        speed_mps=args.speed,
    )
    clearance = inspect_world_clearance(waypoints, takeoff, args.altitude, args.check_world)
    metrics["tour_stats"] = tour_stats
    metrics["start_node_id"] = int(start_node_id)

    payload = export_survey_route_json(
        output_path=args.output,
        route_name=args.route_name,
        waypoints=waypoints,
        settles=settles,
        metrics=metrics,
        takeoff_xy_m=takeoff,
        altitude_m=args.altitude,
        speed_mps=args.speed,
        hover_seconds=args.hover_seconds,
        source_graph_meta={
            "road_graph_path": str(args.road_graph),
            "extractor": graph.extractor,
            "num_nodes": len(graph.nodes),
            "num_edges": len(graph.edges),
        },
        clearance_report=clearance,
    )
    summary = {
        "output": str(args.output),
        "route_name": payload["route_name"],
        "num_waypoints": len(payload["waypoints"]),
        "expected_length_m": payload["expected_length_m"],
        "estimated_mission_s": payload.get("estimated_flight", {}).get("mission_s"),
        "tour_stats": tour_stats,
        "clearance_warnings": len(clearance.get("warnings", [])) if isinstance(clearance, dict) else 0,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
