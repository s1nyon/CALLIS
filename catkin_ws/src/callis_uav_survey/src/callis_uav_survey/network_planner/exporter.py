"""Export sampled survey routes to the collect_mapping_run.py JSON contract.

Only the standard library is used; world inspection reads Gazebo/SDF XML with
``xml.etree.ElementTree`` so the exporter can run outside a ROS environment.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]

_SCHEMA_VERSION = 1
_CLEARANCE_LIMIT_M = 1.2
_IGNORED_MODEL_TOKENS = ("terrain", "ocean", "road", "ground_plane", "sun")
_OBSTACLE_TYPES = (
    "lamp_post",
    "telephone_pole",
    "stop_light_post",
    "oak_tree",
    "pine_tree",
)
_COORDINATES_NOTE = (
    "x/y offsets in metres from the takeoff position; "
    "yaw_deg is relative to the takeoff heading."
)
_RESERVED_KEYS = {
    "schema_version",
    "route_name",
    "description",
    "coordinates",
    "waypoints",
    "waypoint_settle_seconds",
    "expected_length_m",
    "allowed_length_m",
    "preferred_altitude_m",
    "preferred_speed_mps",
    "hover_seconds",
    "takeoff_xy_m",
    "estimated_flight",
}


def _local_name(tag: str) -> str:
    """Strip an XML namespace from a tag name."""
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element, name: str) -> str:
    for child in element:
        if _local_name(child.tag) == name:
            return (child.text or "").strip()
    return ""


def _parse_pose(text: str) -> Point:
    """Read the x/y components of an SDF pose (defaults to the origin)."""
    values: List[float] = []
    for token in text.replace(",", " ").split():
        try:
            values.append(float(token))
        except ValueError:
            continue
    x_m = values[0] if len(values) > 0 else 0.0
    y_m = values[1] if len(values) > 1 else 0.0
    return x_m, y_m


def _obstacle_type(name: str) -> Optional[str]:
    lowered = name.lower()
    for obstacle in _OBSTACLE_TYPES:
        if obstacle in lowered:
            return obstacle
    return None


def _parse_world_models(world_path: Path) -> List[Dict[str, Any]]:
    """Collect static ``<include>``/``<model>`` poses, excluding terrain/roads."""
    root = ET.parse(str(world_path)).getroot()
    world: Optional[ET.Element] = None
    if _local_name(root.tag) == "world":
        world = root
    else:
        for element in root.iter():
            if _local_name(element.tag) == "world":
                world = element
                break
    if world is None:
        world = root

    models: List[Dict[str, Any]] = []
    for element in list(world):
        if _local_name(element.tag) not in ("include", "model"):
            continue

        uri = _child_text(element, "uri")
        name = _child_text(element, "name") or element.get("name", "")
        if not name and uri:
            name = uri.rstrip("/").rsplit("/", 1)[-1]
        identifier = "{} {}".format(name, uri).lower()
        if any(token in identifier for token in _IGNORED_MODEL_TOKENS):
            continue

        x_m, y_m = _parse_pose(_child_text(element, "pose"))
        models.append({"name": name or "unnamed", "uri": uri, "x_m": x_m, "y_m": y_m})
    return models


def _point_segment_distance(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx = bx - ax
    dy = by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-18:
        return math.hypot(px - ax, py - ay)
    ratio = ((px - ax) * dx + (py - ay) * dy) / length_sq
    ratio = min(1.0, max(0.0, ratio))
    return math.hypot(px - (ax + ratio * dx), py - (ay + ratio * dy))


def inspect_world_clearance(
    waypoints_rel: Sequence[Dict[str, float]],
    takeoff_xy_m: Tuple[float, float],
    altitude_m: float,
    world_path: Optional[Path],
) -> Dict[str, Any]:
    """Report the nearest static models and low-clearance tall obstacles.

    Route waypoints are takeoff-relative, so they are shifted into world metres
    before measuring point-to-polyline horizontal distances.  Terrain, ocean,
    road and ground-plane models are ignored because they are surfaces rather
    than obstacles.
    """
    if world_path is None:
        return {"checked": False}

    resolved_path = Path(world_path)
    try:
        models = _parse_world_models(resolved_path)
    except (OSError, ET.ParseError) as exc:
        return {
            "checked": False,
            "world_path": str(resolved_path),
            "error": str(exc),
        }

    takeoff_x = float(takeoff_xy_m[0])
    takeoff_y = float(takeoff_xy_m[1])
    route: List[Point] = [
        (takeoff_x + float(waypoint["x_m"]), takeoff_y + float(waypoint["y_m"]))
        for waypoint in waypoints_rel
    ]
    segments = list(zip(route, route[1:]))

    measured: List[Dict[str, Any]] = []
    for model in models:
        x_m = float(model["x_m"])
        y_m = float(model["y_m"])
        if segments:
            distance_m = min(
                _point_segment_distance(x_m, y_m, a[0], a[1], b[0], b[1])
                for a, b in segments
            )
        elif route:
            distance_m = math.hypot(x_m - route[0][0], y_m - route[0][1])
        else:
            distance_m = float("inf")

        obstacle = _obstacle_type(str(model["name"]))
        measured.append(
            {
                "name": str(model["name"]),
                "obstacle_type": obstacle,
                "x_m": round(x_m, 3),
                "y_m": round(y_m, 3),
                "distance_m": round(distance_m, 4),
            }
        )

    measured.sort(key=lambda item: (item["distance_m"], item["name"]))
    warnings = [
        item
        for item in measured
        if item["obstacle_type"] is not None
        and item["distance_m"] <= _CLEARANCE_LIMIT_M
    ]

    report: Dict[str, Any] = {
        "checked": True,
        "world_path": str(resolved_path),
        "altitude_m": round(float(altitude_m), 3),
        "model_count": len(measured),
        "route_segment_count": len(segments),
        "clearance_limit_m": _CLEARANCE_LIMIT_M,
        "nearest_models": measured[:10],
        "potential_warning_count": len(warnings),
        "potential_warnings": warnings,
    }
    if measured:
        report["min_horizontal_clearance_m"] = measured[0]["distance_m"]
    return report


def _route_length(waypoints: Sequence[Dict[str, float]]) -> float:
    return sum(
        math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"])
        for a, b in zip(waypoints, waypoints[1:])
    )


def export_survey_route_json(
    output_path: Path,
    route_name: str,
    waypoints: List[Dict[str, float]],
    settles: List[float],
    metrics: Dict[str, Any],
    takeoff_xy_m: Tuple[float, float],
    altitude_m: float = 7.0,
    speed_mps: float = 1.5,
    hover_seconds: float = 8.0,
    source_graph_meta: Optional[Dict[str, Any]] = None,
    clearance_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write a route JSON whose length fields match its waypoints exactly."""
    clean_waypoints = [
        {
            "x_m": float(waypoint["x_m"]),
            "y_m": float(waypoint["y_m"]),
            "yaw_deg": float(waypoint["yaw_deg"]),
        }
        for waypoint in waypoints
    ]
    clean_settles = [float(settle) for settle in settles]
    expected_length_m = _route_length(clean_waypoints)

    allowed_lower_m = max(1.0, round(expected_length_m - 10.0, 3))
    allowed_upper_m = max(1.0, round(expected_length_m + 10.0, 3))
    if allowed_upper_m < allowed_lower_m:
        allowed_upper_m = allowed_lower_m

    metrics = metrics or {}
    flight_metrics = dict(metrics.get("estimated_flight") or {})
    leg_durations = flight_metrics.get("leg_durations_s")
    if leg_durations is None:
        speed = max(float(speed_mps), 1e-6)
        leg_durations = [
            max(
                6,
                int(
                    math.ceil(
                        1.5
                        * math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"])
                        / speed
                    )
                ),
            )
            for a, b in zip(clean_waypoints, clean_waypoints[1:])
        ]
    leg_durations = [int(round(float(value))) for value in leg_durations]

    route_execution_s = flight_metrics.get("route_execution_s")
    if route_execution_s is None:
        route_execution_s = metrics.get("route_execution_s")
    if route_execution_s is None:
        route_execution_s = sum(leg_durations) + sum(clean_settles)
    route_execution_s = float(route_execution_s)

    estimated_flight = {
        "route_execution_s": round(route_execution_s, 3),
        "mission_s": round(route_execution_s + float(hover_seconds), 3),
        "leg_durations_s": leg_durations,
    }

    meta = dict(source_graph_meta or {})
    payload: Dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "route_name": str(route_name),
        "description": meta.get("description")
        or "Generated survey route {}.".format(route_name),
        "coordinates": _COORDINATES_NOTE,
    }
    for key, value in meta.items():
        if key not in _RESERVED_KEYS and key not in payload:
            payload[key] = value

    payload.update(
        {
            "waypoints": clean_waypoints,
            "waypoint_settle_seconds": clean_settles,
            "expected_length_m": expected_length_m,
            "allowed_length_m": [allowed_lower_m, allowed_upper_m],
            "preferred_altitude_m": float(altitude_m),
            "preferred_speed_mps": float(speed_mps),
            "hover_seconds": float(hover_seconds),
            "takeoff_xy_m": [float(takeoff_xy_m[0]), float(takeoff_xy_m[1])],
            "estimated_flight": estimated_flight,
        }
    )
    if clearance_report is not None:
        payload["world_clearance"] = clearance_report

    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = resolved_path.with_suffix(resolved_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary_path.replace(resolved_path)
    return payload