#!/usr/bin/env python3
"""Generate the Callis M400 100 m-AGL high-altitude corridor Gazebo world.

The generator is intentionally self-contained (Python standard library plus
NumPy only).  It writes four related artefacts:

* a Gazebo Classic 9 / SDF 1.6 world with analytic road-box geometry;
* a ground-truth JSON file with road polylines, checkpoints and scale refs;
* the default 4.2 km survey route JSON;
* a short 1.2 km regression route JSON.

All coordinates are Gazebo world ENU metres: +X east, +Y north, +Z up.  The
take-off origin used by the route files is the south-west loop corner (0, 0).

Example
-------
python3 generate_high_alt_corridor_world.py
python3 generate_high_alt_corridor_world.py --seed 7 \
    --world /tmp/corridor.world --gt /tmp/gt.json \
    --route /tmp/route.json --quick-route /tmp/quick.json
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Defaults and core dimensions
# ---------------------------------------------------------------------------

DEFAULT_WORLD = Path(
    "/home/s1nyon/code/callis/catkin_ws/src/callis_sim/worlds/"
    "callis_high_alt_corridor.world"
)
DEFAULT_GT = Path(
    "/home/s1nyon/code/callis/catkin_ws/src/callis_sim/config/"
    "high_alt_corridor_gt.json"
)
DEFAULT_ROUTE = Path(
    "/home/s1nyon/code/callis/catkin_ws/src/callis_uav_survey/config/"
    "callis_m400_100m_corridor_route.json"
)
DEFAULT_QUICK_ROUTE = Path(
    "/home/s1nyon/code/callis/catkin_ws/src/callis_uav_survey/config/"
    "callis_m400_100m_quick_route.json"
)

DEFAULT_SEED = 20261130
WORLD_NAME = "callis_high_alt_corridor"
SDF_VERSION = "1.6"

ROAD_WIDTH_M = 10.0
ROAD_THICKNESS_M = 0.22
ROAD_SURFACE_Z_M = 0.02
CENTERLINE_WIDTH_M = 0.18
CENTERLINE_THICKNESS_M = 0.012
CENTERLINE_LIFT_M = 0.006

GROUND_SIZE_M = 4000.0
WORLD_BOUNDS_M = (-100.0, 1300.0, -100.0, 700.0)

SLOPE_X_START_M = 200.0
SLOPE_X_END_M = 500.0
SLOPE_HEIGHT_M = 6.0
SLOPE_SEGMENTS = 12

FULL_ALTITUDE_AGL_M = 105.0
FULL_SPEED_MPS = 12.0
QUICK_ALTITUDE_AGL_M = 105.0
QUICK_SPEED_MPS = 12.0
QUICK_QUAD_SPEED_MPS = 18.0

ALLOWED_MODEL_URIS = (
    "model://oak_tree",
    "model://pine_tree",
    "model://house_1",
    "model://house_2",
    "model://house_3",
    "model://apartment",
    "model://gas_station",
    "model://pickup",
    "model://suv",
)

# Nominal OSRF model envelopes.  They are used for deterministic non-overlap
# placement and are recorded as "nominal" dimensions in the scale references;
# the spacing between object origins is the exact calibration quantity.
MODEL_INFO: Dict[str, Dict[str, Any]] = {
    "oak_tree": {"radius": 3.2, "bbox": [6.0, 6.0, 7.0], "kind": "tree"},
    "pine_tree": {"radius": 2.8, "bbox": [5.0, 5.0, 9.0], "kind": "tree"},
    "house_1": {"radius": 5.0, "bbox": [8.0, 6.0, 5.0], "kind": "building"},
    "house_2": {"radius": 5.5, "bbox": [10.0, 7.0, 6.0], "kind": "building"},
    "house_3": {"radius": 5.0, "bbox": [9.0, 7.0, 5.0], "kind": "building"},
    "apartment": {"radius": 7.5, "bbox": [14.0, 10.0, 18.0], "kind": "building"},
    "gas_station": {"radius": 10.0, "bbox": [20.0, 14.0, 6.5], "kind": "building"},
    "pickup": {"radius": 2.8, "bbox": [5.2, 2.0, 1.9], "kind": "vehicle"},
    "suv": {"radius": 2.6, "bbox": [4.8, 1.9, 1.8], "kind": "vehicle"},
}

ZONE_DEFS: List[Dict[str, Any]] = [
    {
        "id": "rural_residential",
        "name_zh": "乡村民居区",
        "name_en": "rural residential",
        "description": "Low-density farm houses, a few parked pickups and scattered oaks.",
        "polygons": [
            [(-80.0, -80.0), (470.0, -80.0), (470.0, 300.0), (-80.0, 300.0)]
        ],
        "dominant_models": ["house_1", "house_2", "house_3", "pickup", "oak_tree"],
        "target_count": 18,
    },
    {
        "id": "forest",
        "name_zh": "丛林树林区",
        "name_en": "forest / tree belt",
        "description": "Dense oak and pine belt along the north and east road shoulders.",
        "polygons": [
            [(640.0, 300.0), (1290.0, 300.0), (1290.0, 690.0), (640.0, 690.0)]
        ],
        "dominant_models": ["oak_tree", "pine_tree"],
        "target_count": 26,
    },
    {
        "id": "open_gobi",
        "name_zh": "开阔戈壁区",
        "name_en": "open Gobi",
        "description": "Sparse desert vegetation and a couple of survey vehicles.",
        "polygons": [
            [(720.0, -80.0), (1290.0, -80.0), (1290.0, 300.0), (720.0, 300.0)]
        ],
        "dominant_models": ["oak_tree", "pine_tree", "pickup", "suv"],
        "target_count": 12,
    },
    {
        "id": "town_intersection",
        "name_zh": "城镇路口区",
        "name_en": "town / T-junction",
        "description": "Two compact T-junction blocks with apartments, shops, houses and cars.",
        "polygons": [
            [(470.0, -80.0), (720.0, -80.0), (720.0, 180.0), (470.0, 180.0)],
            [(470.0, 480.0), (720.0, 480.0), (720.0, 680.0), (470.0, 680.0)],
        ],
        "dominant_models": [
            "apartment",
            "gas_station",
            "house_1",
            "house_2",
            "house_3",
            "pickup",
            "suv",
        ],
        "target_count": 18,
    },
]

ZONE_SPAWNS: Dict[str, List[Dict[str, Any]]] = {
    "rural_residential": [
        {"road": "south", "coord": "x", "range": (70.0, 450.0), "sides": (-1, 1)},
        {"road": "west", "coord": "y", "range": (70.0, 280.0), "sides": (-1, 1)},
    ],
    "forest": [
        {"road": "east", "coord": "y", "range": (320.0, 560.0), "sides": (-1, 1)},
        {"road": "north", "coord": "x", "range": (700.0, 1160.0), "sides": (-1, 1)},
    ],
    "open_gobi": [
        {"road": "south", "coord": "x", "range": (740.0, 1160.0), "sides": (-1, 1)},
        {"road": "east", "coord": "y", "range": (30.0, 280.0), "sides": (-1, 1)},
    ],
    "town_intersection": [
        {"road": "south", "coord": "x", "range": (520.0, 680.0), "sides": (-1, 1)},
        {"road": "connector", "coord": "y", "range": (20.0, 160.0), "sides": (-1, 1)},
        {"road": "north", "coord": "x", "range": (520.0, 680.0), "sides": (-1, 1)},
        {"road": "connector", "coord": "y", "range": (500.0, 580.0), "sides": (-1, 1)},
    ],
}

FILL_PLANS: Dict[str, List[str]] = {
    "rural_residential": (
        ["house_1", "house_2", "house_3", "house_1", "house_2", "house_3", "house_1", "house_3"]
        + ["pickup", "pickup"]
        + ["oak_tree"] * 6
    ),
    "forest": ["oak_tree"] * 11 + ["pine_tree"] * 10,
    "open_gobi": (
        ["oak_tree"] * 5
        + ["pine_tree"] * 2
        + ["pickup"] * 2
        + ["suv"] * 3
    ),
    "town_intersection": (
        ["apartment", "gas_station"]
        + ["house_2"] * 2
        + ["house_3"] * 2
        + ["pickup"] * 2
        + ["suv"] * 3
    ),
}

FIXED_REFERENCE_OBJECTS: List[Dict[str, Any]] = [
    # group 1: rural house pair, 24 m centre spacing along +X
    {"name": "scale_rural_house_1", "model": "house_1", "x": 240.0, "y": -30.0,
     "yaw": 0.0, "zone": "rural_residential", "group": "rural_house_pair_24m"},
    {"name": "scale_rural_house_2", "model": "house_2", "x": 264.0, "y": -30.0,
     "yaw": 0.0, "zone": "rural_residential", "group": "rural_house_pair_24m"},
    # group 2: oak row, 12 m centre spacing along +X
    {"name": "scale_forest_oak_1", "model": "oak_tree", "x": 950.0, "y": 630.0,
     "yaw": 0.0, "zone": "forest", "group": "forest_oak_row_12m"},
    {"name": "scale_forest_oak_2", "model": "oak_tree", "x": 962.0, "y": 630.0,
     "yaw": 0.0, "zone": "forest", "group": "forest_oak_row_12m"},
    {"name": "scale_forest_oak_3", "model": "oak_tree", "x": 974.0, "y": 630.0,
     "yaw": 0.0, "zone": "forest", "group": "forest_oak_row_12m"},
    # group 3: town vehicle pair, 8 m centre spacing along +Y
    {"name": "scale_town_pickup", "model": "pickup", "x": 628.0, "y": -28.0,
     "yaw": 90.0, "zone": "town_intersection", "group": "town_vehicle_pair_8m"},
    {"name": "scale_town_suv", "model": "suv", "x": 628.0, "y": -36.0,
     "yaw": 90.0, "zone": "town_intersection", "group": "town_vehicle_pair_8m"},
    # group 4: gas station / apartment pair, 30 m centre spacing along +X
    {"name": "scale_town_gas_station", "model": "gas_station", "x": 545.0, "y": 45.0,
     "yaw": 0.0, "zone": "town_intersection", "group": "gas_station_apartment_30m"},
    {"name": "scale_town_apartment", "model": "apartment", "x": 575.0, "y": 45.0,
     "yaw": 0.0, "zone": "town_intersection", "group": "gas_station_apartment_30m"},
    # group 5: north T-junction house triad, 15 m centre spacing along +X
    {"name": "scale_north_house_3", "model": "house_3", "x": 540.0, "y": 560.0,
     "yaw": 180.0, "zone": "town_intersection", "group": "junction_house_triad_15m"},
    {"name": "scale_north_house_1", "model": "house_1", "x": 555.0, "y": 560.0,
     "yaw": 180.0, "zone": "town_intersection", "group": "junction_house_triad_15m"},
    {"name": "scale_north_house_2", "model": "house_2", "x": 570.0, "y": 560.0,
     "yaw": 180.0, "zone": "town_intersection", "group": "junction_house_triad_15m"},
    # group 6: east pine pair, 20 m centre spacing along +Y
    {"name": "scale_east_pine_1", "model": "pine_tree", "x": 1235.0, "y": 470.0,
     "yaw": 0.0, "zone": "forest", "group": "east_pine_pair_20m"},
    {"name": "scale_east_pine_2", "model": "pine_tree", "x": 1235.0, "y": 490.0,
     "yaw": 0.0, "zone": "forest", "group": "east_pine_pair_20m"},
]

SCALE_GROUP_DEFS: List[Dict[str, Any]] = [
    {
        "id": "rural_house_pair_24m",
        "zone": "rural_residential",
        "members": ["scale_rural_house_1", "scale_rural_house_2"],
        "axis": "x",
        "reference_spacing_m": 24.0,
        "description": "Two rural houses with exact 24 m origin spacing along +X.",
    },
    {
        "id": "forest_oak_row_12m",
        "zone": "forest",
        "members": ["scale_forest_oak_1", "scale_forest_oak_2", "scale_forest_oak_3"],
        "axis": "x",
        "reference_spacing_m": 12.0,
        "description": "Three oaks with exact 12 m adjacent origin spacing along +X.",
    },
    {
        "id": "town_vehicle_pair_8m",
        "zone": "town_intersection",
        "members": ["scale_town_pickup", "scale_town_suv"],
        "axis": "y",
        "reference_spacing_m": 8.0,
        "description": "Pickup and SUV with exact 8 m origin spacing along +Y.",
    },
    {
        "id": "gas_station_apartment_30m",
        "zone": "town_intersection",
        "members": ["scale_town_gas_station", "scale_town_apartment"],
        "axis": "x",
        "reference_spacing_m": 30.0,
        "description": "Gas station and apartment with exact 30 m origin spacing along +X.",
    },
    {
        "id": "junction_house_triad_15m",
        "zone": "town_intersection",
        "members": ["scale_north_house_3", "scale_north_house_1", "scale_north_house_2"],
        "axis": "x",
        "reference_spacing_m": 15.0,
        "description": "Three T-junction buildings with exact 15 m adjacent origin spacing.",
    },
    {
        "id": "east_pine_pair_20m",
        "zone": "forest",
        "members": ["scale_east_pine_1", "scale_east_pine_2"],
        "axis": "y",
        "reference_spacing_m": 20.0,
        "description": "Two pines with exact 20 m origin spacing along +Y.",
    },
]


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _round(value: float, ndigits: int = 6) -> float:
    out = round(float(value), ndigits)
    return 0.0 if abs(out) < 10.0 ** (-ndigits) else out


def _vec(values: Sequence[float]) -> List[float]:
    return [_round(value, 9) for value in values]


def _unit(values: Sequence[float]) -> List[float]:
    arr = np.asarray(list(values), dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise ValueError("cannot normalize a zero vector")
    return [float(value) for value in arr / norm]


def _angle_wrap_deg(angle: float) -> float:
    """Wrap an angle to (-180, 180]."""
    wrapped = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if abs(wrapped + 180.0) < 1e-9 else wrapped


def _angle_diff_deg(target: float, source: float) -> float:
    return _angle_wrap_deg(target - source)


def _heading_deg(dx: float, dy: float) -> float:
    return _round(math.degrees(math.atan2(dy, dx)), 6)


def _pose_text(pose: Sequence[float]) -> str:
    return " ".join(f"{float(value):.9f}" for value in pose)


def _distance_point_segment_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    dx = bx - ax
    dy = by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / length_sq
    t = min(1.0, max(0.0, t))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _distance_to_polyline_2d(
    px: float,
    py: float,
    points: Sequence[Sequence[float]],
) -> float:
    return min(
        _distance_point_segment_2d(px, py, a[0], a[1], b[0], b[1])
        for a, b in zip(points, points[1:])
    )


def _point_in_polygon(px: float, py: float, polygon: Sequence[Sequence[float]]) -> bool:
    inside = False
    count = len(polygon)
    j = count - 1
    for i in range(count):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = (yi > py) != (yj > py)
        if intersects:
            x_cross = (xj - xi) * (py - yi) / (yj - yi) + xi
            if px < x_cross:
                inside = not inside
        j = i
    return inside


def _point_in_any_polygon(px: float, py: float, polygons: Sequence[Sequence[Sequence[float]]]) -> bool:
    return any(_point_in_polygon(px, py, polygon) for polygon in polygons)


def _slope_relative_height(x: float) -> float:
    """Smooth 0 -> +6 -> 0 raised road profile on the north-west edge.

    z(x) = 3 * (1 - cos(2*pi*(x-200)/300)),  x in [200, 500].

    The road boxes are a piecewise-linear sampling of this curve.  Ground-truth
    checkpoints are evaluated on exactly the same sampled tilt planes, therefore
    they remain analytically exact with respect to the Gazebo collisions.
    """
    if x <= SLOPE_X_START_M or x >= SLOPE_X_END_M:
        return 0.0
    t = (x - SLOPE_X_START_M) / (SLOPE_X_END_M - SLOPE_X_START_M)
    return SLOPE_HEIGHT_M * 0.5 * (1.0 - math.cos(2.0 * math.pi * t))


def _surface_z_xy(x: float, y: float) -> float:
    """Road-top height for a point on the corridor centreline."""
    if abs(y - 600.0) <= 1e-6 and SLOPE_X_START_M <= x <= SLOPE_X_END_M:
        return ROAD_SURFACE_Z_M + _slope_relative_height(x)
    return ROAD_SURFACE_Z_M


# ---------------------------------------------------------------------------
# Analytic road network
# ---------------------------------------------------------------------------


def build_road_network() -> Dict[str, Any]:
    """Build logical roads and their exact static road-box primitives."""
    north_west_points: List[Tuple[float, float, float]] = []
    for x in (600.0, 500.0):
        north_west_points.append((x, 600.0, _surface_z_xy(x, 600.0)))
    for index in range(1, SLOPE_SEGMENTS + 1):
        x = SLOPE_X_END_M - index * (
            (SLOPE_X_END_M - SLOPE_X_START_M) / SLOPE_SEGMENTS
        )
        north_west_points.append((x, 600.0, _surface_z_xy(x, 600.0)))
    north_west_points.append((0.0, 600.0, _surface_z_xy(0.0, 600.0)))

    logical_defs: List[Dict[str, Any]] = [
        {
            "id": "south_west",
            "name": "South edge, west half",
            "role": "main_loop",
            "points": [(0.0, 0.0), (600.0, 0.0)],
        },
        {
            "id": "south_east",
            "name": "South edge, east half",
            "role": "main_loop",
            "points": [(600.0, 0.0), (1200.0, 0.0)],
        },
        {
            "id": "east",
            "name": "East edge",
            "role": "main_loop",
            "points": [(1200.0, 0.0), (1200.0, 600.0)],
        },
        {
            "id": "north_east",
            "name": "North edge, east half",
            "role": "main_loop",
            "points": [(1200.0, 600.0), (600.0, 600.0)],
        },
        {
            "id": "north_west",
            "name": "North edge, west half with raised profile",
            "role": "main_loop",
            "points": north_west_points,
        },
        {
            "id": "west",
            "name": "West edge",
            "role": "main_loop",
            "points": [(0.0, 600.0), (0.0, 0.0)],
        },
        {
            "id": "connector",
            "name": "Central north-south connector",
            "role": "connector",
            "points": [(600.0, 0.0), (600.0, 600.0)],
        },
    ]

    boxes: List[Dict[str, Any]] = []
    logical_roads: List[Dict[str, Any]] = []
    box_index = 0

    for spec in logical_defs:
        xyz_points = [
            (
                float(point[0]),
                float(point[1]),
                float(point[2]) if len(point) >= 3 else _surface_z_xy(point[0], point[1]),
            )
            for point in spec["points"]
        ]
        box_ids: List[str] = []
        road_boxes: List[Dict[str, Any]] = []
        for (x0, y0, z0), (x1, y1, z1) in zip(xyz_points, xyz_points[1:]):
            dx = x1 - x0
            dy = y1 - y0
            dz = z1 - z0
            horizontal = math.hypot(dx, dy)
            if horizontal <= 1e-9:
                raise RuntimeError(f"zero-length road segment in {spec['id']}")
            length_3d = math.hypot(horizontal, dz)
            yaw = math.atan2(dy, dx)
            pitch = -math.atan2(dz, horizontal)
            slope_ratio = dz / horizontal
            normal = _unit(
                (
                    -slope_ratio * dx / horizontal,
                    -slope_ratio * dy / horizontal,
                    1.0,
                )
            )
            surface_mid = (
                (x0 + x1) / 2.0,
                (y0 + y1) / 2.0,
                (z0 + z1) / 2.0,
            )
            center = (
                surface_mid[0] - 0.5 * ROAD_THICKNESS_M * normal[0],
                surface_mid[1] - 0.5 * ROAD_THICKNESS_M * normal[1],
                surface_mid[2] - 0.5 * ROAD_THICKNESS_M * normal[2],
            )
            box_index += 1
            box_id = f"road_box_{box_index:02d}_{spec['id']}"
            box = {
                "id": box_id,
                "road_id": spec["id"],
                "link_name": box_id,
                "start_xyz_m": _vec((x0, y0, z0)),
                "end_xyz_m": _vec((x1, y1, z1)),
                "top_center_xyz_m": _vec(surface_mid),
                "center_xyz_m": _vec(center),
                "size_xyz_m": _vec((length_3d, ROAD_WIDTH_M, ROAD_THICKNESS_M)),
                "pose_xyz_rpy": _vec((center[0], center[1], center[2], 0.0, pitch, yaw)),
                "yaw_deg": _round(math.degrees(yaw), 6),
                "pitch_deg": _round(math.degrees(pitch), 6),
                "grade_deg": _round(math.degrees(math.atan2(dz, horizontal)), 6),
                "normal_xyz": _vec(normal),
                "length_planar_m": _round(horizontal, 9),
                "length_3d_m": _round(length_3d, 9),
                "width_m": ROAD_WIDTH_M,
                "thickness_m": ROAD_THICKNESS_M,
                "top_surface_z_range_m": _vec((min(z0, z1), max(z0, z1))),
                "surface_plane": {
                    "point_xyz_m": _vec((x0, y0, z0)),
                    "normal_xyz": _vec(normal),
                },
            }
            boxes.append(box)
            road_boxes.append(box)
            box_ids.append(box_id)

        planar_length = sum(
            math.hypot(x1 - x0, y1 - y0)
            for (x0, y0, _), (x1, y1, _) in zip(xyz_points, xyz_points[1:])
        )
        length_3d = sum(box["length_3d_m"] for box in road_boxes)
        grades = [box["grade_deg"] for box in road_boxes]
        logical_roads.append(
            {
                "id": spec["id"],
                "name": spec["name"],
                "role": spec["role"],
                "width_m": ROAD_WIDTH_M,
                "surface_material": "dark_grey_asphalt",
                "polyline_xy_m": [[_round(x, 6), _round(y, 6)] for x, y, _ in xyz_points],
                "polyline_xyz_m": [_vec(point) for point in xyz_points],
                "length_m": _round(planar_length, 9),
                "length_3d_m": _round(length_3d, 9),
                "grade_min_deg": _round(min(grades), 6),
                "grade_max_deg": _round(max(grades), 6),
                "road_box_ids": box_ids,
                "road_boxes": road_boxes,
            }
        )

    junction_specs = [
        ("junction_sw", 0.0, 0.0, ["south_west", "west"]),
        ("junction_south_t", 600.0, 0.0, ["south_west", "south_east", "connector"]),
        ("junction_se", 1200.0, 0.0, ["south_east", "east"]),
        ("junction_ne", 1200.0, 600.0, ["east", "north_east"]),
        ("junction_north_t", 600.0, 600.0, ["north_east", "north_west", "connector"]),
        ("junction_nw", 0.0, 600.0, ["north_west", "west"]),
    ]
    junction_pads: List[Dict[str, Any]] = []
    for index, (name, x, y, roads) in enumerate(junction_specs, start=1):
        pad_id = f"road_junction_{index:02d}_{name}"
        pad = {
            "id": pad_id,
            "road_id": "junction",
            "link_name": pad_id,
            "junction_name": name,
            "center_xyz_m": _vec((x, y, ROAD_SURFACE_Z_M - 0.5 * ROAD_THICKNESS_M)),
            "size_xyz_m": _vec((ROAD_WIDTH_M, ROAD_WIDTH_M, ROAD_THICKNESS_M)),
            "pose_xyz_rpy": _vec(
                (x, y, ROAD_SURFACE_Z_M - 0.5 * ROAD_THICKNESS_M, 0.0, 0.0, 0.0)
            ),
            "normal_xyz": [0.0, 0.0, 1.0],
            "connected_roads": roads,
        }
        junction_pads.append(pad)
        boxes.append(pad)

    total_length = sum(road["length_m"] for road in logical_roads)
    total_length_3d = sum(road["length_3d_m"] for road in logical_roads)
    if abs(total_length - 4200.0) > 1e-6:
        raise RuntimeError(f"unexpected road length: {total_length}")

    return {
        "logical_roads": logical_roads,
        "roads_by_id": {road["id"]: road for road in logical_roads},
        "road_boxes": [box for box in boxes if box["road_id"] != "junction"],
        "junction_pads": junction_pads,
        "all_primitives": boxes,
        "total_length_m": _round(total_length, 9),
        "total_length_3d_m": _round(total_length_3d, 9),
        "main_loop_perimeter_m": 3600.0,
        "connector_length_m": 600.0,
    }


def _road_distance(px: float, py: float, network: Dict[str, Any]) -> float:
    return min(
        _distance_to_polyline_2d(px, py, road["polyline_xy_m"])
        for road in network["logical_roads"]
    )


# ---------------------------------------------------------------------------
# Deterministic roadside environment
# ---------------------------------------------------------------------------


def _anchor_xy(
    road: str,
    coord: str,
    value: float,
    lateral: float,
    side: int,
) -> Tuple[float, float]:
    if road == "south":
        return value, side * lateral
    if road == "east":
        return 1200.0 + side * lateral, value
    if road == "north":
        return value, 600.0 + side * lateral
    if road == "west":
        return side * lateral, value
    if road == "connector":
        return 600.0 + side * lateral, value
    raise ValueError(f"unknown anchor road {road}")


def _anchor_heading(road: str) -> float:
    return {
        "south": 0.0,
        "east": 90.0,
        "north": 180.0,
        "west": -90.0,
        "connector": 90.0,
    }[road]


def _zone_by_id(zone_id: str) -> Dict[str, Any]:
    for zone in ZONE_DEFS:
        if zone["id"] == zone_id:
            return zone
    raise KeyError(zone_id)


def build_environment(seed: int, network: Dict[str, Any]) -> Dict[str, Any]:
    """Place 74 static OSRF models with deterministic rejection sampling."""
    rng = random.Random(seed)
    zone_counts = {zone["id"]: 0 for zone in ZONE_DEFS}
    objects: List[Dict[str, Any]] = []
    occupancy: List[Tuple[float, float, float, str]] = []
    per_model_count: Dict[str, int] = {model: 0 for model in MODEL_INFO}

    def add_object(
        name: str,
        model: str,
        x: float,
        y: float,
        yaw_deg: float,
        zone_id: str,
        group: Optional[str] = None,
    ) -> Dict[str, Any]:
        if model not in MODEL_INFO:
            raise ValueError(f"unsupported model {model}")
        info = MODEL_INFO[model]
        object_record = {
            "name": name,
            "model_uri": f"model://{model}",
            "model": model,
            "x_m": _round(x, 6),
            "y_m": _round(y, 6),
            "z_m": 0.0,
            "yaw_deg": _round(yaw_deg, 6),
            "zone": zone_id,
            "footprint_radius_m": info["radius"],
            "nominal_bbox_xyz_m": list(info["bbox"]),
            "is_scale_ref": group is not None,
            "scale_group": group,
        }
        objects.append(object_record)
        occupancy.append((x, y, float(info["radius"]), name))
        zone_counts[zone_id] += 1
        per_model_count[model] = per_model_count.get(model, 0) + 1
        return object_record

    for fixed in FIXED_REFERENCE_OBJECTS:
        add_object(
            fixed["name"],
            fixed["model"],
            float(fixed["x"]),
            float(fixed["y"]),
            float(fixed["yaw"]),
            str(fixed["zone"]),
            str(fixed["group"]),
        )

    def can_place(x: float, y: float, radius: float) -> bool:
        if not (-85.0 <= x <= 1285.0 and -85.0 <= y <= 685.0):
            return False
        if not (
            WORLD_BOUNDS_M[0] <= x <= WORLD_BOUNDS_M[1]
            and WORLD_BOUNDS_M[2] <= y <= WORLD_BOUNDS_M[3]
        ):
            return False
        min_road_distance = _road_distance(x, y, network)
        required_clearance = max(
            15.0, ROAD_WIDTH_M / 2.0 + radius + 1.0
        )
        if min_road_distance < required_clearance:
            return False
        for ox, oy, other_radius, _ in occupancy:
            if math.hypot(x - ox, y - oy) < radius + other_radius + 2.5:
                return False
        return True

    for zone in ZONE_DEFS:
        zone_id = str(zone["id"])
        target = int(zone["target_count"])
        spawns = ZONE_SPAWNS[zone_id]
        for model in FILL_PLANS[zone_id]:
            radius = float(MODEL_INFO[model]["radius"])
            placed = False
            if zone_counts[zone_id] >= target:
                break
            for _ in range(12000):
                spec = rng.choice(spawns)
                value = rng.uniform(*spec["range"])
                lateral = rng.uniform(15.0, 55.0)
                side = rng.choice(spec["sides"])
                x, y = _anchor_xy(str(spec["road"]), str(spec["coord"]), value, lateral, side)
                if not _point_in_any_polygon(x, y, zone["polygons"]):
                    continue
                if not can_place(x, y, radius):
                    continue

                kind = str(MODEL_INFO[model]["kind"])
                if kind == "tree":
                    yaw = rng.uniform(0.0, 360.0)
                elif kind == "vehicle":
                    yaw = float(rng.choice([_anchor_heading(str(spec["road"])),
                                            _anchor_heading(str(spec["road"])) + 180.0]))
                    yaw += rng.uniform(-4.0, 4.0)
                else:
                    yaw = float(rng.choice([0.0, 90.0, 180.0, 270.0]))
                    yaw += rng.uniform(-2.5, 2.5)
                per_model_count[model] += 0
                name = f"env_{zone_id}_{model}_{per_model_count[model] + 1:03d}"
                # Ensure a name is unique even when a fixed reference exists.
                existing_names = {item["name"] for item in objects}
                suffix = 1
                base_name = name
                while name in existing_names:
                    suffix += 1
                    name = f"{base_name}_{suffix}"
                add_object(name, model, x, y, yaw, zone_id)
                placed = True
                break
            if not placed:
                raise RuntimeError(
                    f"could not place {model} in {zone_id}; "
                    f"counts={zone_counts[zone_id]}/{target}"
                )

    if len(objects) != 74:
        raise RuntimeError(f"expected 74 roadside objects, got {len(objects)}")
    for zone in ZONE_DEFS:
        if zone_counts[str(zone["id"])] != int(zone["target_count"]):
            raise RuntimeError(f"zone count mismatch: {zone_counts}")

    return {
        "objects": objects,
        "zone_counts": zone_counts,
        "per_model_count": per_model_count,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Checkpoints, routes and scale references
# ---------------------------------------------------------------------------


def _segment_record(
    road_id: str,
    box_id: str,
    p0: Sequence[float],
    p1: Sequence[float],
) -> Dict[str, Any]:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dz = p1[2] - p0[2]
    horizontal = math.hypot(dx, dy)
    normal = _unit((-dz * dx / (horizontal * horizontal),
                    -dz * dy / (horizontal * horizontal), 1.0))
    return {
        "road_id": road_id,
        "road_box_id": box_id,
        "p0": tuple(float(v) for v in p0),
        "p1": tuple(float(v) for v in p1),
        "length_m": horizontal,
        "normal_xyz": _vec(normal),
        "grade_deg": _round(math.degrees(math.atan2(dz, horizontal)), 6),
        "heading_deg": _heading_deg(dx, dy),
        "dz_m": dz,
    }


def build_truth_trail(network: Dict[str, Any]) -> Dict[str, Any]:
    """Continuous 4.2 km Euler trail covering every road box exactly once.

    Start: south T-junction (600, 0).  Finish: north T-junction (600, 600).
    The route visits every unique road segment once; it is not closed, so the
    vehicle lands/RTLs at the northern T-junction after the survey.
    """
    order = ["south_east", "east", "north_east", "north_west", "west", "south_west", "connector"]
    roads = network["roads_by_id"]
    segments: List[Dict[str, Any]] = []
    vertices: List[Dict[str, Any]] = []
    chainage = 0.0

    first_road = roads[order[0]]
    first_point = first_road["polyline_xyz_m"][0]
    vertices.append(
        {
            "chainage_m": 0.0,
            "position_xyz_m": first_point,
            "road_id": first_road["id"],
            "normal_xyz": [0.0, 0.0, 1.0],
        }
    )

    for road_id in order:
        road = roads[road_id]
        box_ids = road["road_box_ids"]
        for index, (p0, p1) in enumerate(zip(road["polyline_xyz_m"], road["polyline_xyz_m"][1:])):
            segment = _segment_record(road_id, box_ids[index], p0, p1)
            segment["chainage_start_m"] = _round(chainage, 9)
            chainage += segment["length_m"]
            segment["chainage_end_m"] = _round(chainage, 9)
            segments.append(segment)
            vertices.append(
                {
                    "chainage_m": _round(chainage, 9),
                    "position_xyz_m": list(p1),
                    "road_id": road_id,
                    "normal_xyz": segment["normal_xyz"],
                }
            )

    if abs(chainage - 4200.0) > 1e-6:
        raise RuntimeError(f"truth trail is {chainage:.6f} m, expected 4200 m")
    return {
        "order": order,
        "segments": segments,
        "vertices": vertices,
        "total_length_m": _round(chainage, 9),
        "start_xyz_m": list(segments[0]["p0"]),
        "end_xyz_m": list(segments[-1]["p1"]),
    }


def _sample_trail(trail: Dict[str, Any], distance_m: float) -> Dict[str, Any]:
    """Sample a planar chainage on the trail, exact on the box top planes."""
    segments = trail["segments"]
    ends = [float(segment["chainage_end_m"]) for segment in segments]
    idx = bisect.bisect_left(ends, float(distance_m) - 1e-9)
    if idx >= len(segments):
        idx = len(segments) - 1
    segment = segments[idx]
    length = max(float(segment["length_m"]), 1e-12)
    t = min(1.0, max(0.0, (float(distance_m) - float(segment["chainage_start_m"])) / length))
    p0 = segment["p0"]
    p1 = segment["p1"]
    position = [
        float(p0[0] + t * (p1[0] - p0[0])),
        float(p0[1] + t * (p1[1] - p0[1])),
        float(p0[2] + t * (p1[2] - p0[2])),
    ]
    return {
        "road_id": segment["road_id"],
        "road_box_id": segment["road_box_id"],
        "position_xyz_m": position,
        "normal_xyz": list(segment["normal_xyz"]),
        "grade_deg": float(segment["grade_deg"]),
        "heading_deg": float(segment["heading_deg"]),
    }


def build_checkpoints(trail: Dict[str, Any]) -> List[Dict[str, Any]]:
    checkpoints: List[Dict[str, Any]] = []
    total = float(trail["total_length_m"])
    # A 50 m phase places one checkpoint directly on the 350 m crest of the
    # raised profile while keeping exactly ten samples per full kilometre.
    distance = 50.0
    number = 1
    while distance <= total + 1e-9:
        sample = _sample_trail(trail, distance)
        segment_index = int(max(0.0, (distance - 1e-9)) // 1000.0)
        segment_start = segment_index * 1000.0
        segment_end = min(total, segment_start + 1000.0)
        sample_index = int(round((distance - segment_start - 50.0) / 100.0))
        checkpoints.append(
            {
                "id": f"cp_{number:03d}",
                "chainage_m": _round(distance, 6),
                "segment_index": segment_index,
                "segment_id": f"{int(segment_start):04d}-{int(segment_end):04d}",
                "segment_sample_index": max(0, min(9, sample_index)),
                "road_id": sample["road_id"],
                "road_box_id": sample["road_box_id"],
                "position_xyz_m": _vec(sample["position_xyz_m"]),
                "normal_xyz": _vec(sample["normal_xyz"]),
                "surface_z_m": _round(sample["position_xyz_m"][2], 6),
                "grade_deg": _round(sample["grade_deg"], 6),
                "heading_deg": _round(sample["heading_deg"], 6),
                "lateral_offset_m": 0.0,
                "surface_type": "asphalt_top_face",
            }
        )
        number += 1
        distance += 100.0
    if len(checkpoints) != 42:
        raise RuntimeError(f"expected 42 checkpoints, got {len(checkpoints)}")
    return checkpoints


def build_scale_refs(environment: Dict[str, Any]) -> List[Dict[str, Any]]:
    by_name = {obj["name"]: obj for obj in environment["objects"]}
    refs: List[Dict[str, Any]] = []
    for group in SCALE_GROUP_DEFS:
        members = [by_name[name] for name in group["members"]]
        spacings: List[float] = []
        for first, second in zip(members, members[1:]):
            spacings.append(
                math.hypot(
                    float(second["x_m"]) - float(first["x_m"]),
                    float(second["y_m"]) - float(first["y_m"]),
                )
            )
        expected = float(group["reference_spacing_m"])
        max_error = max(abs(value - expected) for value in spacings) if spacings else 0.0
        refs.append(
            {
                "id": group["id"],
                "zone": group["zone"],
                "measurement": "origin-to-origin centre distance",
                "axis": group["axis"],
                "reference_spacing_m": expected,
                "spacing_values_m": [_round(value, 6) for value in spacings],
                "max_abs_error_m": _round(max_error, 9),
                "tolerance_m": 0.001,
                "description": group["description"],
                "members": [
                    {
                        "name": member["name"],
                        "model_uri": member["model_uri"],
                        "position_xyz_m": [member["x_m"], member["y_m"], member["z_m"]],
                        "yaw_deg": member["yaw_deg"],
                        "nominal_bbox_xyz_m": member["nominal_bbox_xyz_m"],
                    }
                    for member in members
                ],
            }
        )
    if len(refs) != 6:
        raise RuntimeError(f"expected 6 scale reference groups, got {len(refs)}")
    for ref in refs:
        if float(ref["max_abs_error_m"]) > 1e-6:
            raise RuntimeError(f"scale reference spacing error in {ref['id']}")
    return refs


def _route_length_2d(waypoints: Sequence[Dict[str, Any]]) -> float:
    return sum(
        math.hypot(
            float(second["x_m"]) - float(first["x_m"]),
            float(second["y_m"]) - float(first["y_m"]),
        )
        for first, second in zip(waypoints, waypoints[1:])
    )


def _route_length_3d(waypoints: Sequence[Dict[str, Any]]) -> float:
    return sum(
        math.dist(
            (float(first["x_m"]), float(first["y_m"]), float(first["z_m"])),
            (float(second["x_m"]), float(second["y_m"]), float(second["z_m"])),
        )
        for first, second in zip(waypoints, waypoints[1:])
    )


def _build_waypoints_from_trail(
    trail: Dict[str, Any],
    altitude_agl_m: float,
) -> Tuple[List[Dict[str, Any]], List[float]]:
    vertices = trail["vertices"]
    segments = trail["segments"]
    waypoints: List[Dict[str, Any]] = []
    for index, vertex in enumerate(vertices):
        x, y, road_top_z = [float(value) for value in vertex["position_xyz_m"]]
        if index < len(segments):
            heading = float(segments[index]["heading_deg"])
            road_id = str(segments[index]["road_id"])
        else:
            heading = float(segments[-1]["heading_deg"])
            road_id = str(segments[-1]["road_id"])
        waypoints.append(
            {
                "x_m": _round(x, 6),
                "y_m": _round(y, 6),
                "z_m": _round(altitude_agl_m + (road_top_z - ROAD_SURFACE_Z_M), 6),
                "yaw_deg": _round(heading, 6),
                "altitude_agl_m": _round(altitude_agl_m, 6),
                "surface_z_m": _round(road_top_z, 6),
                "chainage_m": _round(float(vertex["chainage_m"]), 6),
                "road_id": road_id,
                "terrain_zone": _zone_at_xy(x, y),
            }
        )

    settles: List[float] = []
    for index in range(1, len(waypoints)):
        if index >= len(waypoints) - 1:
            settles.append(0.0)
            continue
        # waypoints[i-1].yaw is the heading of the leg entering vertex i;
        # waypoints[i].yaw is the heading of the leg leaving it.
        turn = abs(
            _angle_diff_deg(
                float(waypoints[index]["yaw_deg"]),
                float(waypoints[index - 1]["yaw_deg"]),
            )
        )
        settles.append(1.5 if turn > 30.0 else 0.0)
    return waypoints, settles


def _zone_at_xy(x: float, y: float) -> Optional[str]:
    for zone in ZONE_DEFS:
        if _point_in_any_polygon(x, y, zone["polygons"]):
            return str(zone["id"])
    return None


def _flight_estimate(
    waypoints: Sequence[Dict[str, Any]],
    settles: Sequence[float],
    speed_mps: float,
    hover_seconds: float,
    transit_s: float = 0.0,
) -> Dict[str, Any]:
    leg_durations: List[float] = []
    for first, second in zip(waypoints, waypoints[1:]):
        distance = math.hypot(
            float(second["x_m"]) - float(first["x_m"]),
            float(second["y_m"]) - float(first["y_m"]),
        )
        leg_durations.append(_round(distance / max(float(speed_mps), 1e-9), 6))
    route_execution = sum(leg_durations) + sum(float(value) for value in settles)
    mission = route_execution + float(hover_seconds) + float(transit_s)
    return {
        "route_execution_s": _round(route_execution, 6),
        "mission_s": _round(mission, 6),
        "leg_durations_s": leg_durations,
        "takeoff_hover_s": _round(float(hover_seconds), 6),
        "launch_transit_s": _round(float(transit_s), 6),
    }


def _route_header(
    route_name: str,
    description: str,
    world_path: Path,
    gt_path: Path,
) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "route_name": route_name,
        "description": description,
        "coordinates": (
            "x/y metres in the Gazebo world ENU frame; the take-off origin is "
            "[0, 0]. z_m is terrain-following absolute altitude above the world "
            "datum. yaw_deg is the desired ground-track heading."
        ),
        "world": str(world_path),
        "ground_truth": str(gt_path),
        "coordinate_frame": "ENU",
        "altitude_reference": "nominal AGL above the local road/ground surface",
        "preferred_altitude_m": FULL_ALTITUDE_AGL_M,
        "takeoff_xy_m": [0.0, 0.0],
    }


def build_full_route(
    world_path: Path,
    gt_path: Path,
    quick_route_path: Path,
    trail: Dict[str, Any],
) -> Dict[str, Any]:
    waypoints, settles = _build_waypoints_from_trail(trail, FULL_ALTITUDE_AGL_M)
    length = _route_length_2d(waypoints)
    transit_s = 600.0 / FULL_SPEED_MPS
    estimate = _flight_estimate(waypoints, settles, FULL_SPEED_MPS, 8.0, transit_s)
    estimate["rtl_from_finish_s"] = _round(
        math.hypot(600.0, 600.0) / FULL_SPEED_MPS, 6
    )

    payload = _route_header(
        "callis_m400_100m_corridor_route",
        (
            "Full 4.2 km network survey at 105 m AGL and 12 m/s.  The route is an "
            "Euler trail over every analytic road box: start at the south "
            "T-junction (600, 0), finish at the north T-junction (600, 600), then "
            "land or RTL.  A 600 m launch transit from (0, 0) is reported "
            "separately."
        ),
        world_path,
        gt_path,
    )
    payload.update(
        {
            "waypoints": waypoints,
            "waypoint_settle_seconds": [_round(value, 3) for value in settles],
            "expected_length_m": _round(length, 6),
            "expected_length_3d_m": _round(_route_length_3d(waypoints), 6),
            "allowed_length_m": [_round(length - 10.0, 6), _round(length + 10.0, 6)],
            "preferred_speed_mps": FULL_SPEED_MPS,
            "hover_seconds": 8.0,
            "profile": "terrain_following",
            "min_agl_m": 105.0,
            "max_surface_z_m": _round(ROAD_SURFACE_Z_M + SLOPE_HEIGHT_M, 6),
            "max_absolute_z_m": _round(105.0 + SLOPE_HEIGHT_M, 6),
            "start_xyz_m": [
                waypoints[0]["x_m"],
                waypoints[0]["y_m"],
                waypoints[0]["z_m"],
            ],
            "finish_xyz_m": [
                waypoints[-1]["x_m"],
                waypoints[-1]["y_m"],
                waypoints[-1]["z_m"],
            ],
            "post_route_action": "LAND_OR_RTL_AT_FINISH",
            "launch_transit": {
                "from_xy_m": [0.0, 0.0],
                "to_xy_m": [600.0, 0.0],
                "distance_m": 600.0,
                "speed_mps": FULL_SPEED_MPS,
                "duration_s": _round(transit_s, 6),
            },
            "network_coverage": [
                road_id for road_id in trail["order"]
            ],
            "estimated_flight": estimate,
            "mission_under_2min": False,
            "route_variants": [
                {
                    "id": "full_network_4200m_105agl_12ms",
                    "role": "default_survey",
                    "waypoint_count": len(waypoints),
                    "expected_length_m": _round(length, 6),
                    "preferred_altitude_m": 105.0,
                    "preferred_speed_mps": FULL_SPEED_MPS,
                    "estimated_mission_s": estimate["mission_s"],
                },
                {
                    "id": "quick_1p2km_105agl_12ms",
                    "role": "regression",
                    "config_path": str(quick_route_path),
                    "waypoint_count": 3,
                    "expected_length_m": 1200.0,
                    "preferred_altitude_m": 105.0,
                    "preferred_speed_mps": QUICK_SPEED_MPS,
                    "estimated_mission_s": 110.0,
                },
            ],
        }
    )
    if abs(length - 4200.0) > 1e-6:
        raise RuntimeError(f"full route length {length} != 4200")
    return payload


def build_quick_route(world_path: Path, gt_path: Path) -> Dict[str, Any]:
    core_raw = [
        (0.0, 0.0, 105.0, 0.0),
        (600.0, 0.0, 105.0, 90.0),
        (600.0, 600.0, 105.0, 90.0),
    ]
    core_waypoints = [
        {
            "x_m": x,
            "y_m": y,
            "z_m": z,
            "yaw_deg": yaw,
            "altitude_agl_m": 105.0,
            "surface_z_m": ROAD_SURFACE_Z_M,
        }
        for x, y, z, yaw in core_raw
    ]
    core_settles = [1.0, 1.0]
    core_length = _route_length_2d(core_waypoints)
    core_estimate = _flight_estimate(core_waypoints, core_settles, QUICK_SPEED_MPS, 8.0)

    quad_raw = [
        (0.0, 0.0, 105.0, 0.0),
        (600.0, 0.0, 105.0, 90.0),
        (600.0, 600.0, 105.0, 180.0),
        (0.0, 600.0, 105.0, 180.0),
    ]
    quad_waypoints = [
        {
            "x_m": x,
            "y_m": y,
            "z_m": z,
            "yaw_deg": yaw,
            "altitude_agl_m": 105.0,
            "surface_z_m": ROAD_SURFACE_Z_M,
        }
        for x, y, z, yaw in quad_raw
    ]
    quad_settles = [1.0, 1.0, 1.0]
    quad_length = _route_length_2d(quad_waypoints)
    quad_estimate = _flight_estimate(
        quad_waypoints, quad_settles, QUICK_QUAD_SPEED_MPS, 5.0
    )

    payload = _route_header(
        "callis_m400_100m_quick_route",
        (
            "1.2 km, two-minute regression: (0,0,105) -> (600,0,105) -> "
            "(600,600,105), then land or RTL.  A full 1.8 km quad variant that "
            "includes (0,600,105) is provided for the literal four-corner check; "
            "the four-corner sequence is 1.8 km, not 1.2 km."
        ),
        world_path,
        gt_path,
    )
    payload.update(
        {
            "waypoints": core_waypoints,
            "waypoint_settle_seconds": core_settles,
            "expected_length_m": _round(core_length, 6),
            "expected_length_3d_m": _round(_route_length_3d(core_waypoints), 6),
            "allowed_length_m": [_round(core_length - 5.0, 6), _round(core_length + 5.0, 6)],
            "preferred_altitude_m": 105.0,
            "preferred_speed_mps": QUICK_SPEED_MPS,
            "hover_seconds": 8.0,
            "profile": "constant_height_over_flat_roads",
            "post_route_action": "LAND_OR_RTL_AT_FINISH",
            "estimated_flight": core_estimate,
            "mission_under_2min": bool(core_estimate["mission_s"] <= 120.0),
            "default_variant_id": "quick_1p2km_core",
            "route_variants": [
                {
                    "id": "quick_1p2km_core",
                    "role": "default_regression",
                    "description": "1.2 km core, land at (600, 600, 105).",
                    "waypoints": core_waypoints,
                    "waypoint_settle_seconds": core_settles,
                    "expected_length_m": _round(core_length, 6),
                    "preferred_altitude_m": 105.0,
                    "preferred_speed_mps": QUICK_SPEED_MPS,
                    "hover_seconds": 8.0,
                    "post_route_action": "LAND_OR_RTL_AT_FINISH",
                    "estimated_flight": core_estimate,
                    "mission_under_2min": bool(core_estimate["mission_s"] <= 120.0),
                },
                {
                    "id": "quick_1p8km_literal_quad",
                    "role": "literal_four_corner_regression",
                    "description": (
                        "Literal four-corner sequence at 18 m/s; 1.8 km and under "
                        "two minutes if landing at (0, 600, 105)."
                    ),
                    "waypoints": quad_waypoints,
                    "waypoint_settle_seconds": quad_settles,
                    "expected_length_m": _round(quad_length, 6),
                    "preferred_altitude_m": 105.0,
                    "preferred_speed_mps": QUICK_QUAD_SPEED_MPS,
                    "hover_seconds": 5.0,
                    "post_route_action": "LAND_AT_FINISH",
                    "estimated_flight": quad_estimate,
                    "mission_under_2min": bool(quad_estimate["mission_s"] <= 120.0),
                },
            ],
        }
    )
    if abs(core_length - 1200.0) > 1e-6:
        raise RuntimeError(f"quick core length {core_length} != 1200")
    if not payload["mission_under_2min"]:
        raise RuntimeError("quick core exceeds two minutes")
    return payload


# ---------------------------------------------------------------------------
# JSON and SDF writers
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _add_material(
    parent: ET.Element,
    ambient: Sequence[float],
    diffuse: Sequence[float],
    specular: Sequence[float],
) -> None:
    material = ET.SubElement(parent, "material")
    ET.SubElement(material, "ambient").text = " ".join(f"{v:.3f}" for v in ambient)
    ET.SubElement(material, "diffuse").text = " ".join(f"{v:.3f}" for v in diffuse)
    ET.SubElement(material, "specular").text = " ".join(f"{v:.3f}" for v in specular)


def _add_box_visual(
    link: ET.Element,
    name: str,
    size: Sequence[float],
    pose: Sequence[float],
    material: Tuple[Sequence[float], Sequence[float], Sequence[float]],
) -> None:
    visual = ET.SubElement(link, "visual", {"name": name})
    ET.SubElement(visual, "pose").text = _pose_text(pose)
    geometry = ET.SubElement(visual, "geometry")
    box = ET.SubElement(geometry, "box")
    ET.SubElement(box, "size").text = " ".join(f"{float(v):.9f}" for v in size)
    _add_material(visual, *material)


def _add_road_link(
    model: ET.Element,
    box: Dict[str, Any],
    include_centerline: bool = True,
) -> None:
    link = ET.SubElement(model, "link", {"name": str(box["link_name"])})
    ET.SubElement(link, "pose").text = _pose_text(box["pose_xyz_rpy"])

    collision = ET.SubElement(link, "collision", {"name": f"{box['link_name']}_collision"})
    geometry = ET.SubElement(collision, "geometry")
    collision_box = ET.SubElement(geometry, "box")
    ET.SubElement(collision_box, "size").text = " ".join(
        f"{float(v):.9f}" for v in box["size_xyz_m"]
    )
    surface = ET.SubElement(collision, "surface")
    friction = ET.SubElement(surface, "friction")
    ode = ET.SubElement(friction, "ode")
    ET.SubElement(ode, "mu").text = "0.95"
    ET.SubElement(ode, "mu2").text = "0.85"

    _add_box_visual(
        link,
        f"{box['link_name']}_asphalt",
        box["size_xyz_m"],
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ((0.055, 0.060, 0.065, 1.0), (0.105, 0.115, 0.125, 1.0), (0.045, 0.045, 0.045, 1.0)),
    )
    if include_centerline:
        mark_pose = (
            0.0,
            0.0,
            ROAD_THICKNESS_M / 2.0 + CENTERLINE_LIFT_M + CENTERLINE_THICKNESS_M / 2.0,
            0.0,
            0.0,
            0.0,
        )
        _add_box_visual(
            link,
            f"{box['link_name']}_white_centerline",
            (
                max(0.20, float(box["size_xyz_m"][0]) - 0.02),
                CENTERLINE_WIDTH_M,
                CENTERLINE_THICKNESS_M,
            ),
            mark_pose,
            ((0.85, 0.85, 0.82, 1.0), (0.96, 0.96, 0.92, 1.0), (0.20, 0.20, 0.20, 1.0)),
        )


def write_world(
    path: Path,
    network: Dict[str, Any],
    environment: Dict[str, Any],
) -> None:
    root = ET.Element("sdf", {"version": SDF_VERSION})
    world = ET.SubElement(root, "world", {"name": WORLD_NAME})

    gui = ET.SubElement(world, "gui")
    camera = ET.SubElement(gui, "camera", {"name": "user_camera"})
    ET.SubElement(camera, "pose").text = _pose_text(
        (600.0, 300.0, 1400.0, 0.0, math.pi / 2.0, math.pi / 2.0)
    )

    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "grid").text = "false"
    ET.SubElement(scene, "origin_visual").text = "false"
    ET.SubElement(scene, "ambient").text = "0.62 0.60 0.54 1.0"
    ET.SubElement(scene, "background").text = "0.67 0.78 0.88 1.0"
    ET.SubElement(scene, "shadows").text = "true"
    sky = ET.SubElement(scene, "sky")
    clouds = ET.SubElement(sky, "clouds")
    ET.SubElement(clouds, "speed").text = "10"

    physics = ET.SubElement(
        world,
        "physics",
        {"name": "px4_lockstep", "default": "0", "type": "ode"},
    )
    ET.SubElement(physics, "gravity").text = "0 0 -9.8066"
    ode = ET.SubElement(physics, "ode")
    solver = ET.SubElement(ode, "solver")
    ET.SubElement(solver, "type").text = "quick"
    ET.SubElement(solver, "iters").text = "100"
    ET.SubElement(solver, "sor").text = "1.3"
    ET.SubElement(solver, "use_dynamic_moi_rescaling").text = "0"
    constraints = ET.SubElement(ode, "constraints")
    ET.SubElement(constraints, "cfm").text = "0"
    ET.SubElement(constraints, "erp").text = "0.2"
    ET.SubElement(constraints, "contact_max_correcting_vel").text = "100"
    ET.SubElement(constraints, "contact_surface_layer").text = "0.001"
    ET.SubElement(physics, "max_step_size").text = "0.004"
    ET.SubElement(physics, "real_time_factor").text = "1"
    ET.SubElement(physics, "real_time_update_rate").text = "250"
    ET.SubElement(physics, "magnetic_field").text = "6.0e-6 2.3e-5 -4.2e-5"

    sun = ET.SubElement(world, "light", {"type": "directional", "name": "sun"})
    ET.SubElement(sun, "pose").text = _pose_text((600.0, 300.0, 1200.0, 0.0, 0.0, 0.0))
    ET.SubElement(sun, "cast_shadows").text = "true"
    ET.SubElement(sun, "diffuse").text = "0.92 0.88 0.78 1.0"
    ET.SubElement(sun, "specular").text = "0.28 0.28 0.28 1.0"
    attenuation = ET.SubElement(sun, "attenuation")
    ET.SubElement(attenuation, "range").text = "5000"
    ET.SubElement(attenuation, "constant").text = "0.9"
    ET.SubElement(attenuation, "linear").text = "0.01"
    ET.SubElement(attenuation, "quadratic").text = "0.001"
    ET.SubElement(sun, "direction").text = "-0.45 0.25 -0.86"

    ground = ET.SubElement(world, "model", {"name": "gobi_ground_4000m"})
    ET.SubElement(ground, "static").text = "true"
    ET.SubElement(ground, "pose").text = _pose_text((600.0, 300.0, 0.0, 0.0, 0.0, 0.0))
    ground_link = ET.SubElement(ground, "link", {"name": "ground_link"})
    ground_collision = ET.SubElement(
        ground_link, "collision", {"name": "ground_plane_collision"}
    )
    ground_geometry = ET.SubElement(ground_collision, "geometry")
    ground_plane = ET.SubElement(ground_geometry, "plane")
    ET.SubElement(ground_plane, "normal").text = "0 0 1"
    ET.SubElement(ground_plane, "size").text = f"{GROUND_SIZE_M:.1f} {GROUND_SIZE_M:.1f}"
    ground_surface = ET.SubElement(ground_collision, "surface")
    ground_friction = ET.SubElement(ground_surface, "friction")
    ground_ode = ET.SubElement(ground_friction, "ode")
    ET.SubElement(ground_ode, "mu").text = "100"
    ET.SubElement(ground_ode, "mu2").text = "50"

    ground_visual = ET.SubElement(ground_link, "visual", {"name": "gobi_visual"})
    ground_visual_geometry = ET.SubElement(ground_visual, "geometry")
    plane_visual = ET.SubElement(ground_visual_geometry, "plane")
    ET.SubElement(plane_visual, "normal").text = "0 0 1"
    ET.SubElement(plane_visual, "size").text = f"{GROUND_SIZE_M:.1f} {GROUND_SIZE_M:.1f}"
    _add_material(
        ground_visual,
        (0.50, 0.42, 0.26, 1.0),
        (0.68, 0.56, 0.35, 1.0),
        (0.02, 0.02, 0.015, 1.0),
    )

    road_model = ET.SubElement(world, "model", {"name": "high_alt_road_network"})
    ET.SubElement(road_model, "static").text = "true"
    ET.SubElement(road_model, "pose").text = _pose_text((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    for box in network["road_boxes"]:
        _add_road_link(road_model, box, include_centerline=True)
    for pad in network["junction_pads"]:
        _add_road_link(road_model, pad, include_centerline=False)

    for obj in environment["objects"]:
        include = ET.SubElement(world, "include")
        ET.SubElement(include, "name").text = str(obj["name"])
        ET.SubElement(include, "pose").text = _pose_text(
            (
                float(obj["x_m"]),
                float(obj["y_m"]),
                float(obj["z_m"]),
                0.0,
                0.0,
                math.radians(float(obj["yaw_deg"])),
            )
        )
        ET.SubElement(include, "uri").text = str(obj["model_uri"])

    ET.indent(root, space="  ")
    tree = ET.ElementTree(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    tree.write(temporary, encoding="utf-8", xml_declaration=True)
    temporary.replace(path)


def build_ground_truth(
    world_path: Path,
    network: Dict[str, Any],
    environment: Dict[str, Any],
    trail: Dict[str, Any],
    checkpoints: List[Dict[str, Any]],
    scale_refs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    zone_records: List[Dict[str, Any]] = []
    for zone in ZONE_DEFS:
        zone_records.append(
            {
                "id": zone["id"],
                "name_zh": zone["name_zh"],
                "name_en": zone["name_en"],
                "description": zone["description"],
                "polygons_xy_m": [
                    [[_round(x, 3), _round(y, 3)] for x, y in polygon]
                    for polygon in zone["polygons"]
                ],
                "dominant_models": list(zone["dominant_models"]),
                "model_count": int(environment["zone_counts"][zone["id"]]),
                "roadside_offset_range_m": [15.0, 55.0],
            }
        )

    ground_truth = {
        "schema_version": 1,
        "dataset": "callis_high_alt_corridor_ground_truth",
        "world_name": WORLD_NAME,
        "world_file": str(world_path),
        "coordinate_frame": {
            "name": "Gazebo world ENU",
            "axes": "+X east, +Y north, +Z up",
            "origin": "south-west main-loop corner (0, 0)",
            "units": "metres, degrees",
        },
        "generator": {
            "script": str(Path(__file__).resolve()),
            "seed": int(environment["seed"]),
            "road_boxes_are_analytic": True,
        },
        "world_extent": {
            "x_m": [WORLD_BOUNDS_M[0], WORLD_BOUNDS_M[1]],
            "y_m": [WORLD_BOUNDS_M[2], WORLD_BOUNDS_M[3]],
        },
        "ground": {
            "type": "static_plane",
            "size_m": [GROUND_SIZE_M, GROUND_SIZE_M],
            "center_xyz_m": [600.0, 300.0, 0.0],
            "z_m": 0.0,
            "material": "light_gobi_earth",
            "collision": True,
            "visual": True,
        },
        "road_spec": {
            "width_m": ROAD_WIDTH_M,
            "surface_offset_z_m": ROAD_SURFACE_Z_M,
            "thickness_m": ROAD_THICKNESS_M,
            "surface_material": "dark_grey_asphalt",
            "centerline_material": "white_paint",
            "centerline_width_m": CENTERLINE_WIDTH_M,
            "total_centerline_length_m": network["total_length_m"],
            "total_3d_surface_length_m": network["total_length_3d_m"],
            "main_loop_perimeter_m": network["main_loop_perimeter_m"],
            "connector_length_m": network["connector_length_m"],
            "main_loop": [
                [0.0, 0.0],
                [1200.0, 0.0],
                [1200.0, 600.0],
                [0.0, 600.0],
                [0.0, 0.0],
            ],
            "connector": [[600.0, 0.0], [600.0, 600.0]],
            "short_test_lengths_m": [1200.0],
            "full_network_length_m": 4200.0,
            "geometry_contract": (
                "Every road segment is one static SDF box with an exact "
                "collision and asphalt visual plus a white centerline visual. "
                "Junction pads are exact 10 m x 10 m road boxes."
            ),
        },
        "elevation_test": {
            "road_id": "north_west",
            "y_m": 600.0,
            "x_range_m": [SLOPE_X_START_M, SLOPE_X_END_M],
            "height_m": SLOPE_HEIGHT_M,
            "segments": SLOPE_SEGMENTS,
            "profile": "z_rel(x) = 3.0 * (1 - cos(2*pi*(x-200)/300))",
            "surface_equation": (
                "z_surface = 0.02 + z_rel(x), sampled into tilted static boxes; "
                "checkpoints use the same sampled box top planes"
            ),
            "breakpoints_xyz_m": [
                [point[0], point[1], point[2]]
                for point in network["roads_by_id"]["north_west"]["polyline_xyz_m"]
            ],
        },
        "terrain_zones": zone_records,
        "roads": network["logical_roads"],
        "road_boxes": network["road_boxes"],
        "junction_pads": network["junction_pads"],
        "junctions": [
            {
                "name": pad["junction_name"],
                "pose_xyz_rpy": pad["pose_xyz_rpy"],
                "size_xyz_m": pad["size_xyz_m"],
                "connected_roads": pad["connected_roads"],
            }
            for pad in network["junction_pads"]
        ],
        "checkpoints": checkpoints,
        "checkpoint_summary": {
            "interval_m": 100.0,
            "phase_m": 50.0,
            "first_chainage_m": 50.0,
            "last_chainage_m": 4150.0,
            "points_per_1000m": 10,
            "total_count": len(checkpoints),
            "segment_count": 5,
            "segment_counts": {
                "0000-1000": 10,
                "1000-2000": 10,
                "2000-3000": 10,
                "3000-4000": 10,
                "4000-4200": 2,
            },
            "contains_normal": True,
        },
        "scale_refs": scale_refs,
        "scale_ref_summary": {
            "group_count": len(scale_refs),
            "member_count": sum(len(ref["members"]) for ref in scale_refs),
            "spacing_tolerance_m": 0.001,
        },
        "model_inventory": {
            "roadside_instances": len(environment["objects"]),
            "world_model_instances": 2 + len(environment["objects"]),
            "road_network_models": 1,
            "ground_models": 1,
            "road_box_links": len(network["all_primitives"]),
            "per_uri": {
                f"model://{model}": int(count)
                for model, count in sorted(environment["per_model_count"].items())
            },
            "zone_counts": dict(environment["zone_counts"]),
        },
        "truth_trail": {
            "order": list(trail["order"]),
            "total_length_m": trail["total_length_m"],
            "start_xyz_m": trail["start_xyz_m"],
            "end_xyz_m": trail["end_xyz_m"],
            "note": "Euler trail covering every unique road box exactly once.",
        },
        "performance_target": {
            "gazebo_classic": "1.6",
            "m400_min_agl_m": 100.0,
            "min_speed_mps": 10.0,
            "target_rtf": 0.95,
            "roadside_model_budget": 110,
        },
    }
    return ground_truth


# ---------------------------------------------------------------------------
# Validation and CLI
# ---------------------------------------------------------------------------


def _text(parent: ET.Element, name: str) -> str:
    child = parent.find(name)
    return (child.text or "").strip() if child is not None else ""


def validate_outputs(
    world_path: Path,
    gt_path: Path,
    route_path: Path,
    quick_path: Path,
    network: Dict[str, Any],
    environment: Dict[str, Any],
) -> Dict[str, Any]:
    tree = ET.parse(world_path)
    root = tree.getroot()
    if _local_name(root.tag) != "sdf" or root.get("version") != SDF_VERSION:
        raise RuntimeError("world is not an SDF 1.6 document")
    world = root.find("world")
    if world is None or world.get("name") != WORLD_NAME:
        raise RuntimeError("world element missing or misnamed")

    physics = world.find("physics")
    if physics is None or physics.get("type") != "ode":
        raise RuntimeError("ODE physics missing")
    if _text(physics, "max_step_size") != "0.004":
        raise RuntimeError("max_step_size mismatch")
    if _text(physics, "real_time_factor") != "1":
        raise RuntimeError("real_time_factor mismatch")
    if _text(physics, "real_time_update_rate") != "250":
        raise RuntimeError("real_time_update_rate mismatch")
    if _text(physics, "gravity") != "0 0 -9.8066":
        raise RuntimeError("gravity mismatch")
    if _text(physics, "magnetic_field") != "6.0e-6 2.3e-5 -4.2e-5":
        raise RuntimeError("magnetic field mismatch")
    solver = physics.find("ode/solver")
    if solver is None or _text(solver, "type") != "quick":
        raise RuntimeError("ODE quick solver missing")

    gui_camera = world.find("gui/camera")
    if gui_camera is None or gui_camera.get("name") != "user_camera":
        raise RuntimeError("user_camera missing")
    sky = world.find("scene/sky/clouds")
    if sky is None:
        raise RuntimeError("cloud layer missing")
    sun = world.find("light")
    if sun is None or sun.get("name") != "sun" or sun.get("type") != "directional":
        raise RuntimeError("directional sun missing")

    direct_models = [child for child in world if _local_name(child.tag) == "model"]
    includes = [child for child in world if _local_name(child.tag) == "include"]
    if len(includes) != 74:
        raise RuntimeError(f"expected 74 includes, got {len(includes)}")
    if len(direct_models) != 2:
        raise RuntimeError(f"expected ground and road models, got {len(direct_models)}")

    ground = next((model for model in direct_models if model.get("name") == "gobi_ground_4000m"), None)
    if ground is None:
        raise RuntimeError("ground model missing")
    ground_plane = ground.find("link/collision/geometry/plane")
    if ground_plane is None or _text(ground_plane, "size") != "4000.0 4000.0":
        raise RuntimeError("ground plane is not 4000 x 4000")

    road_model = next(
        (model for model in direct_models if model.get("name") == "high_alt_road_network"),
        None,
    )
    if road_model is None:
        raise RuntimeError("road network model missing")
    road_links = [child for child in road_model if _local_name(child.tag) == "link"]
    if len(road_links) != len(network["all_primitives"]):
        raise RuntimeError("road link count mismatch")
    for link in road_links:
        if link.find("collision/geometry/box") is None:
            raise RuntimeError(f"road link {link.get('name')} lacks box collision")
        visuals = [child for child in link if _local_name(child.tag) == "visual"]
        if not visuals:
            raise RuntimeError(f"road link {link.get('name')} lacks visual")

    include_names: List[str] = []
    include_uris: List[str] = []
    for include in includes:
        include_names.append(_text(include, "name"))
        include_uris.append(_text(include, "uri"))
    if len(set(include_names)) != len(include_names):
        raise RuntimeError("duplicate include names")
    for uri in include_uris:
        if uri not in ALLOWED_MODEL_URIS:
            raise RuntimeError(f"unexpected OSRF URI {uri}")
    if len(include_uris) > 110:
        raise RuntimeError("roadside model budget exceeded")

    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    if abs(float(gt["road_spec"]["total_centerline_length_m"]) - 4200.0) > 1e-6:
        raise RuntimeError("ground-truth road length mismatch")
    if len(gt["checkpoints"]) != 42:
        raise RuntimeError("ground-truth checkpoint count mismatch")
    if len(gt["scale_refs"]) != 6:
        raise RuntimeError("ground-truth scale reference count mismatch")
    for checkpoint in gt["checkpoints"]:
        normal = checkpoint["normal_xyz"]
        norm = math.sqrt(sum(float(value) ** 2 for value in normal))
        if abs(norm - 1.0) > 1e-5:
            raise RuntimeError(f"non-unit checkpoint normal {checkpoint['id']}")
    for zone in gt["terrain_zones"]:
        if int(zone["model_count"]) <= 0:
            raise RuntimeError(f"empty terrain zone {zone['id']}")

    route = json.loads(route_path.read_text(encoding="utf-8"))
    route_length = _route_length_2d(route["waypoints"])
    if abs(route_length - float(route["expected_length_m"])) > 1e-6:
        raise RuntimeError("full route declared length mismatch")
    if len(route["waypoint_settle_seconds"]) != len(route["waypoints"]) - 1:
        raise RuntimeError("full route settle array mismatch")
    if float(route["preferred_altitude_m"]) < 100.0:
        raise RuntimeError("full route altitude below 100 m AGL")
    if float(route["preferred_speed_mps"]) < 10.0:
        raise RuntimeError("full route speed below 10 m/s")

    quick = json.loads(quick_path.read_text(encoding="utf-8"))
    quick_length = _route_length_2d(quick["waypoints"])
    if abs(quick_length - float(quick["expected_length_m"])) > 1e-6:
        raise RuntimeError("quick route declared length mismatch")
    if len(quick["waypoint_settle_seconds"]) != len(quick["waypoints"]) - 1:
        raise RuntimeError("quick route settle array mismatch")
    if not bool(quick["mission_under_2min"]):
        raise RuntimeError("quick route exceeds two minutes")
    if float(quick["estimated_flight"]["mission_s"]) > 120.0:
        raise RuntimeError("quick route mission estimate exceeds two minutes")
    if len(quick["route_variants"]) != 2:
        raise RuntimeError("quick route variants missing")

    slope_checkpoints = [
        item for item in gt["checkpoints"] if float(item["surface_z_m"]) > 0.5
    ]
    if not slope_checkpoints:
        raise RuntimeError("no elevated slope checkpoints")
    if max(float(item["surface_z_m"]) for item in slope_checkpoints) < 5.5:
        raise RuntimeError("slope checkpoints do not reach the raised profile")

    return {
        "xml_valid": True,
        "sdf_version": SDF_VERSION,
        "world_path": str(world_path),
        "ground_truth_path": str(gt_path),
        "route_path": str(route_path),
        "quick_route_path": str(quick_path),
        "road_network_total_length_m": float(network["total_length_m"]),
        "road_network_3d_length_m": float(network["total_length_3d_m"]),
        "road_box_primitives": len(network["all_primitives"]),
        "roadside_include_count": len(includes),
        "world_model_instances": len(direct_models) + len(includes),
        "zone_model_counts": dict(environment["zone_counts"]),
        "checkpoint_count": len(gt["checkpoints"]),
        "scale_ref_group_count": len(gt["scale_refs"]),
        "full_route_length_m": _round(route_length, 6),
        "full_route_altitude_agl_m": float(route["preferred_altitude_m"]),
        "full_route_speed_mps": float(route["preferred_speed_mps"]),
        "quick_route_length_m": _round(quick_length, 6),
        "quick_route_mission_s": float(quick["estimated_flight"]["mission_s"]),
        "quick_route_under_2min": bool(quick["mission_under_2min"]),
        "all_osrf_uris_allowed": True,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, default=DEFAULT_WORLD)
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT)
    parser.add_argument("--route", type=Path, default=DEFAULT_ROUTE)
    parser.add_argument("--quick-route", type=Path, default=DEFAULT_QUICK_ROUTE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    network = build_road_network()
    environment = build_environment(int(args.seed), network)
    trail = build_truth_trail(network)
    checkpoints = build_checkpoints(trail)
    scale_refs = build_scale_refs(environment)

    write_world(args.world, network, environment)
    ground_truth = build_ground_truth(
        args.world, network, environment, trail, checkpoints, scale_refs
    )
    _write_json(args.gt, ground_truth)

    full_route = build_full_route(args.world, args.gt, args.quick_route, trail)
    quick_route = build_quick_route(args.world, args.gt)
    _write_json(args.route, full_route)
    _write_json(args.quick_route, quick_route)

    summary = validate_outputs(
        args.world, args.gt, args.route, args.quick_route, network, environment
    )
    print("Callis high-altitude corridor generated and validated")
    print(f"  world_xml_valid              : {summary['xml_valid']}")
    print(f"  sdf_version                  : {summary['sdf_version']}")
    print(f"  road_network_total_length_m  : {summary['road_network_total_length_m']:.3f}")
    print(f"  road_box_primitives          : {summary['road_box_primitives']}")
    print(
        "  world_model_instances        : "
        f"{summary['world_model_instances']} "
        f"(2 direct + {summary['roadside_include_count']} roadside includes)"
    )
    print(f"  terrain_zone_model_counts    : {summary['zone_model_counts']}")
    print(f"  checkpoints                  : {summary['checkpoint_count']}")
    print(f"  scale_ref_groups             : {summary['scale_ref_group_count']}")
    print(
        f"  full_route                   : {summary['full_route_length_m']:.3f} m, "
        f"{summary['full_route_altitude_agl_m']:.1f} m AGL, "
        f"{summary['full_route_speed_mps']:.1f} m/s"
    )
    print(
        f"  quick_route                  : {summary['quick_route_length_m']:.3f} m, "
        f"{summary['quick_route_mission_s']:.1f} s "
        f"(under 2 min: {summary['quick_route_under_2min']})"
    )
    print(f"  world                        : {summary['world_path']}")
    print(f"  ground_truth                 : {summary['ground_truth_path']}")
    print(f"  route                        : {summary['route_path']}")
    print(f"  quick_route                  : {summary['quick_route_path']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ET.ParseError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)