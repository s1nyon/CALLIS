"""Procedural geometry, terrain, roadbed, layout, GT, and route kernel for Callis Western Valley.

Pure Python + NumPy module (no ROS dependency) implementing the ``callis_western_valley``
high-altitude (>=100 m AGL) multi-biome emergency survey scenario aligned with
``doc/source.pdf`` sections 1.1, 3.1.2, 3.2.1, 3.3.2.2, 3.3.2.5, 3.3.2.6, 3.4.2, and 4.2.

Core area:  X in [-300, +300] m, Y in [-250, +250] m (600 m x 500 m, 0.30 km^2)
Skirt area: X in [-500, +500] m, Y in [-450, +450] m (1000 m x 900 m, prevents edge drop-off
            under 105 m AGL / 70 deg FOV nadir camera and 260 m LiDAR)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


WORLD_NAME = "callis_western_valley"
DEFAULT_SEED = 20261202

CORE_BOUNDS_M = (-300.0, 300.0, -250.0, 250.0)
SKIRT_BOUNDS_M = (-500.0, 500.0, -450.0, 450.0)

ROAD_SURFACE_LIFT_M = 0.045
ROAD_SKIRT_DEPTH_M = 0.45
SIDEWALK_WIDTH_M = 1.9
SIDEWALK_LIFT_M = 0.16
SIDEWALK_SKIRT_DEPTH_M = 0.45

HELIPAD_CENTER_XY = (0.0, 0.0)
HELIPAD_SIZE_M = 11.0
HELIPAD_FLAT_RADIUS_M = 24.0


@dataclass(frozen=True)
class RoadSegmentSpec:
    road_id: str
    start_node: str
    end_node: str
    control_xy: Tuple[Tuple[float, float], ...]
    width_m: float
    surface: str  # "asphalt" | "rural" | "gobi" | "desert"
    zone: str     # "town" | "rural" | "forest" | "gobi" | "desert"
    has_sidewalk: bool = False


@dataclass
class SampledRoad:
    spec: RoadSegmentSpec
    points_xyz: np.ndarray       # (N, 3) centerline points on road top surface
    tangents_xy: np.ndarray      # (N, 2) unit XY tangent
    cum_s: np.ndarray            # (N,) arc length in metres
    length_m: float


@dataclass
class PlacedAsset:
    name: str
    model: str
    uri: str
    zone: str
    category: str                # "building" | "vegetation" | "vehicle" | "other"
    x: float
    y: float
    z: float
    yaw: float
    radius_m: float
    bbox_m: Tuple[float, float, float]


# Verified real bounding envelopes from local maps/osrf_gazebo_models and collection
MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "apartment":         {"radius": 15.5, "bbox": (20.3, 22.3, 14.8), "cat": "building", "sink": 0.18},
    "osrf_first_office": {"radius": 16.5, "bbox": (26.2, 18.3, 5.7),  "cat": "building", "sink": 0.18},
    "gas_station":       {"radius": 18.5, "bbox": (20.6, 30.0, 9.0),  "cat": "building", "sink": 0.18},
    "fast_food":         {"radius": 15.5, "bbox": (25.2, 16.6, 11.1), "cat": "building", "sink": 0.05},
    "law_office":        {"radius": 5.5,  "bbox": (7.1,  6.3,  13.9), "cat": "building", "sink": 0.15},
    "post_office":       {"radius": 6.8,  "bbox": (10.4, 7.3,  3.9),  "cat": "building", "sink": 0.15},
    "salon":             {"radius": 5.6,  "bbox": (7.6,  6.2,  13.1), "cat": "building", "sink": 0.15},
    "thrift_shop":       {"radius": 5.6,  "bbox": (7.6,  6.2,  13.1), "cat": "building", "sink": 0.15},
    "house_1":           {"radius": 10.8, "bbox": (16.5, 12.9, 7.7),  "cat": "building", "sink": 0.22},
    "house_2":           {"radius": 8.4,  "bbox": (12.7, 9.8,  7.2),  "cat": "building", "sink": 0.22},
    "house_3":           {"radius": 8.2,  "bbox": (13.2, 8.7,  9.2),  "cat": "building", "sink": 0.22},
    "radio_tower":       {"radius": 9.2,  "bbox": (11.7, 13.4, 44.2), "cat": "other",    "sink": 0.25},
    "oak_tree":          {"radius": 5.4,  "bbox": (10.6, 8.5,  6.6),  "cat": "vegetation", "sink": 0.20},
    "pine_tree":         {"radius": 2.1,  "bbox": (3.2,  3.2,  5.1),  "cat": "vegetation", "sink": 0.20},
    "ambulance":         {"radius": 4.2,  "bbox": (3.0,  7.5,  2.9),  "cat": "vehicle",  "sink": 0.02},
    "pickup":            {"radius": 3.4,  "bbox": (2.5,  5.7,  1.9),  "cat": "vehicle",  "sink": 0.02},
    "suv":               {"radius": 3.1,  "bbox": (2.6,  5.0,  2.2),  "cat": "vehicle",  "sink": 0.02},
    "hatchback":         {"radius": 2.6,  "bbox": (2.1,  4.0,  1.6),  "cat": "vehicle",  "sink": 0.02},
    "hatchback_blue":    {"radius": 2.6,  "bbox": (2.1,  4.0,  1.6),  "cat": "vehicle",  "sink": 0.02},
    "hatchback_red":     {"radius": 2.6,  "bbox": (2.1,  4.0,  1.6),  "cat": "vehicle",  "sink": 0.02},
    "lamp_post":         {"radius": 1.8,  "bbox": (0.5,  3.2,  9.3),  "cat": "other",    "sink": 0.08},
    "stop_light_post":   {"radius": 2.6,  "bbox": (4.9,  0.3,  6.0),  "cat": "other",    "sink": 0.08},
    "stop_sign":         {"radius": 0.9,  "bbox": (0.6,  0.1,  1.8),  "cat": "other",    "sink": 0.05},
    "telephone_pole":    {"radius": 1.4,  "bbox": (2.1,  0.2,  9.2),  "cat": "other",    "sink": 0.12},
    "fire_hydrant":      {"radius": 0.6,  "bbox": (0.4,  0.4,  0.9),  "cat": "other",    "sink": 0.02},
    "gazebo":            {"radius": 5.8,  "bbox": (8.1,  8.1,  8.0),  "cat": "other",    "sink": 0.15},
    "fountain":          {"radius": 1.8,  "bbox": (1.8,  1.8,  2.7),  "cat": "other",    "sink": 0.10},
    "brick_wall_2":      {"radius": 1.5,  "bbox": (0.3,  2.0,  2.0),  "cat": "other",    "sink": 0.15},
    "brick_wall_3":      {"radius": 2.4,  "bbox": (0.3,  4.0,  2.0),  "cat": "other",    "sink": 0.15},
    "brick_wall_hole_1": {"radius": 4.2,  "bbox": (0.3,  8.0,  2.0),  "cat": "other",    "sink": 0.15},
    "brick_wall_hole_2": {"radius": 4.2,  "bbox": (0.3,  8.0,  2.0),  "cat": "other",    "sink": 0.15},
    "wall_debris":       {"radius": 1.0,  "bbox": (0.8,  1.0,  0.3),  "cat": "other",    "sink": 0.01},
}


# 16 named graph junctions spanning all 5 biomes
JUNCTION_NODES: Dict[str, Tuple[float, float]] = {
    "N_SW": (-210.0, -175.0),
    "N_S1": (-90.0,  -175.0),
    "N_S2": (45.0,   -175.0),
    "N_SE": (215.0,  -175.0),
    "N_W1": (-230.0, -35.0),
    "N_T1": (-90.0,  -55.0),
    "N_T2": (45.0,   -55.0),
    "N_V1": (150.0,  -55.0),
    "N_E1": (235.0,  -35.0),
    "N_T3": (-90.0,  55.0),
    "N_T4": (45.0,   55.0),
    "N_V2": (150.0,  55.0),
    "N_NW": (-210.0, 175.0),
    "N_N1": (-65.0,  185.0),
    "N_N2": (85.0,   195.0),
    "N_NE": (225.0,  170.0),
}


def build_road_specs() -> List[RoadSegmentSpec]:
    """Return the multi-biome road network specification (~3.2 km, 16 junctions)."""
    n = JUNCTION_NODES
    return [
        # Continuous southern corridor (part of >600 m UGV GPS-denied test track)
        RoadSegmentSpec(
            "desert_south_link", "N_SW", "N_S1",
            (n["N_SW"], (-150.0, -178.0), n["N_S1"]),
            width_m=8.0, surface="desert", zone="desert",
        ),
        RoadSegmentSpec(
            "town_south_main", "N_S1", "N_S2",
            (n["N_S1"], n["N_S2"]),
            width_m=8.6, surface="asphalt", zone="town", has_sidewalk=True,
        ),
        RoadSegmentSpec(
            "rural_south_main", "N_S2", "N_SE",
            (n["N_S2"], (130.0, -175.0), n["N_SE"]),
            width_m=7.4, surface="rural", zone="rural",
        ),
        RoadSegmentSpec(
            "rural_east_main", "N_SE", "N_E1",
            (n["N_SE"], (232.0, -110.0), n["N_E1"]),
            width_m=7.4, surface="rural", zone="rural",
        ),
        # Mountain forest climbing S-curve & ridge road
        RoadSegmentSpec(
            "forest_east_climb", "N_E1", "N_NE",
            (n["N_E1"], (252.0, 35.0), (218.0, 108.0), n["N_NE"]),
            width_m=7.2, surface="asphalt", zone="forest",
        ),
        RoadSegmentSpec(
            "forest_north_ridge", "N_NE", "N_N2",
            (n["N_NE"], (160.0, 205.0), n["N_N2"]),
            width_m=7.2, surface="asphalt", zone="forest",
        ),
        # Northern Gobi gravel corridor
        RoadSegmentSpec(
            "gobi_north_east", "N_N2", "N_N1",
            (n["N_N2"], (10.0, 198.0), n["N_N1"]),
            width_m=8.0, surface="gobi", zone="gobi",
        ),
        RoadSegmentSpec(
            "gobi_north_west", "N_N1", "N_NW",
            (n["N_N1"], (-142.0, 190.0), n["N_NW"]),
            width_m=8.0, surface="gobi", zone="gobi",
        ),
        # Western desert twin-rut sandy track
        RoadSegmentSpec(
            "desert_west_north", "N_NW", "N_W1",
            (n["N_NW"], (-248.0, 75.0), n["N_W1"]),
            width_m=7.6, surface="desert", zone="desert",
        ),
        RoadSegmentSpec(
            "desert_west_south", "N_W1", "N_SW",
            (n["N_W1"], (-245.0, -112.0), n["N_SW"]),
            width_m=7.6, surface="desert", zone="desert",
        ),
        # Town core arterial grid (surrounding the (0,0) emergency helipad)
        RoadSegmentSpec(
            "town_west_south", "N_S1", "N_T1",
            (n["N_S1"], n["N_T1"]),
            width_m=8.6, surface="asphalt", zone="town", has_sidewalk=True,
        ),
        RoadSegmentSpec(
            "town_west_north", "N_T1", "N_T3",
            (n["N_T1"], n["N_T3"]),
            width_m=8.6, surface="asphalt", zone="town", has_sidewalk=True,
        ),
        RoadSegmentSpec(
            "town_east_south", "N_S2", "N_T2",
            (n["N_S2"], n["N_T2"]),
            width_m=8.6, surface="asphalt", zone="town", has_sidewalk=True,
        ),
        RoadSegmentSpec(
            "town_east_north", "N_T2", "N_T4",
            (n["N_T2"], n["N_T4"]),
            width_m=8.6, surface="asphalt", zone="town", has_sidewalk=True,
        ),
        RoadSegmentSpec(
            "town_mid_main", "N_T1", "N_T2",
            (n["N_T1"], n["N_T2"]),
            width_m=8.4, surface="asphalt", zone="town", has_sidewalk=True,
        ),
        RoadSegmentSpec(
            "town_north_main", "N_T3", "N_T4",
            (n["N_T3"], n["N_T4"]),
            width_m=8.4, surface="asphalt", zone="town", has_sidewalk=True,
        ),
        # Cross-biome connectors & intersections
        RoadSegmentSpec(
            "desert_town_link", "N_W1", "N_T1",
            (n["N_W1"], (-162.0, -48.0), n["N_T1"]),
            width_m=7.6, surface="desert", zone="desert",
        ),
        RoadSegmentSpec(
            "gobi_diag_branch", "N_W1", "N_T3",
            (n["N_W1"], (-168.0, 22.0), n["N_T3"]),
            width_m=7.6, surface="gobi", zone="gobi",
        ),
        RoadSegmentSpec(
            "gobi_center_link", "N_T3", "N_N1",
            (n["N_T3"], (-82.0, 122.0), n["N_N1"]),
            width_m=8.0, surface="gobi", zone="gobi",
        ),
        RoadSegmentSpec(
            "rural_mid_west", "N_T2", "N_V1",
            (n["N_T2"], n["N_V1"]),
            width_m=7.0, surface="rural", zone="rural",
        ),
        RoadSegmentSpec(
            "rural_mid_east", "N_V1", "N_E1",
            (n["N_V1"], (196.0, -46.0), n["N_E1"]),
            width_m=7.0, surface="rural", zone="rural",
        ),
        RoadSegmentSpec(
            "rural_village_spur", "N_V1", "N_V2",
            (n["N_V1"], n["N_V2"]),
            width_m=6.6, surface="rural", zone="rural",
        ),
        RoadSegmentSpec(
            "rural_forest_west", "N_T4", "N_V2",
            (n["N_T4"], (98.0, 58.0), n["N_V2"]),
            width_m=7.0, surface="rural", zone="rural",
        ),
        RoadSegmentSpec(
            "forest_center_climb", "N_V2", "N_N2",
            (n["N_V2"], (142.0, 128.0), (112.0, 168.0), n["N_N2"]),
            width_m=7.2, surface="asphalt", zone="forest",
        ),
    ]


# ---------------------------------------------------------------------------
# Smooth curve interpolation & continuous valley elevation field
# ---------------------------------------------------------------------------

def _catmull_rom_chain(pts: Sequence[Tuple[float, float]], step_m: float = 4.0) -> np.ndarray:
    """Sample a C1-smooth polyline through 2+ control points at ~step_m spacing."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[0] == 2:
        dist = float(np.linalg.norm(arr[1] - arr[0]))
        n_seg = max(2, int(math.ceil(dist / step_m)))
        u = np.linspace(0.0, 1.0, n_seg + 1)[:, None]
        return arr[0] * (1.0 - u) + arr[1] * u

    # Pad endpoints linearly so Catmull-Rom stays tangent-smooth at ends
    p_first = 2.0 * arr[0] - arr[1]
    p_last = 2.0 * arr[-1] - arr[-2]
    ext = np.vstack([p_first, arr, p_last])

    out: List[np.ndarray] = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        seg_len = float(np.linalg.norm(p2 - p1))
        n_sub = max(3, int(math.ceil(seg_len / step_m)))
        ts = np.linspace(0.0, 1.0, n_sub, endpoint=(i == len(ext) - 3))
        for t in ts:
            t2 = t * t
            t3 = t2 * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pt)
    return np.asarray(out, dtype=np.float64)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    if edge1 < edge0:
        return 1.0 - _smoothstep(edge1, edge0, x)
    t = np.clip((x - edge0) / max(1e-9, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def base_terrain_height(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Analytic, C-infinity continuous valley terrain before roadbed grading.

    * South-west / central town basin & helipad (0, 0): ~0.0 - 1.2 m (flat takeoff pad)
    * South-east rural terraced fields: ~0.5 - 4.0 m
    * North-west Gobi gravel bench: ~2.0 - 7.5 m
    * West desert gentle dune ripples: ~1.0 - 5.5 m
    * North-east mountain forest plateau: ~6.0 - 16.0 m (max road grade < 8%)
    * Outer valley hills (beyond core bounds): gently rising rim up to ~28 m
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    # 1. Northeast mountain forest plateau (broad smooth rise, max road grade < 8%)
    ne_ridge = 13.8 * np.exp(-(((x - 245.0) / 260.0) ** 2 + ((y - 200.0) / 215.0) ** 2))

    # 2. Northwest Gobi elevated gravel bench
    nw_bench = 5.0 * np.exp(-(((x + 155.0) / 220.0) ** 2 + ((y - 170.0) / 170.0) ** 2))

    # 3. Gentle multi-frequency valley undulation (adds realistic 3D geometry outside flat town)
    undul = (
        0.75 * np.sin(x * 0.011 + 0.4) * np.cos(y * 0.013 - 0.2)
        + 0.35 * np.cos((x + y) * 0.018)
        + 0.20 * np.sin((x - 1.3 * y) * 0.024)
    )

    # 4. West desert soft dune wavelets
    w_mask = (1.0 - _smoothstep(-230.0, -115.0, x)) * (1.0 - _smoothstep(40.0, 160.0, y))
    dunes = w_mask * (1.6 + 0.55 * np.sin(x * 0.045 + y * 0.022))

    # 5. Outer valley mountain rim outside core area (scenic backdrop for 105 m views)
    rx = np.maximum(0.0, np.abs(x) - 295.0) / 210.0
    ry = np.maximum(0.0, np.abs(y) - 245.0) / 210.0
    rim_r = np.hypot(rx, ry)
    rim = 16.0 * (rim_r ** 1.6) * (0.75 + 0.25 * np.sin(x * 0.018) * np.cos(y * 0.021))

    z_raw = np.maximum(0.0, ne_ridge + nw_bench + undul + dunes + rim)

    # Flatten the town core & emergency helipad basin smoothly to near-zero datum
    # Helipad (0, 0) within 24 m is strictly z = 0.0 m
    r_pad = np.hypot(x - HELIPAD_CENTER_XY[0], y - HELIPAD_CENTER_XY[1])
    pad_weight = _smoothstep(HELIPAD_FLAT_RADIUS_M, HELIPAD_FLAT_RADIUS_M + 55.0, r_pad)

    # Town flat apron around X in [-115, 65], Y in [-195, 65] with gentle 165 m transition
    tx = np.maximum(0.0, np.maximum(-115.0 - x, x - 65.0))
    ty = np.maximum(0.0, np.maximum(-195.0 - y, y - 65.0))
    d_town = np.hypot(tx, ty)
    town_damp = 0.18 + 0.82 * _smoothstep(0.0, 165.0, d_town)

    return z_raw * pad_weight * town_damp


class WesternValleyScene:
    """Complete deterministic scene state for ``callis_western_valley``."""

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed = int(seed)
        self.road_specs = build_road_specs()
        self.roads: List[SampledRoad] = []
        self._road_seg_a: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._road_seg_b: np.ndarray = np.empty((0, 2), dtype=np.float64)
        self._road_seg_za: np.ndarray = np.empty(0, dtype=np.float64)
        self._road_seg_zb: np.ndarray = np.empty(0, dtype=np.float64)
        self._road_seg_half_w: np.ndarray = np.empty(0, dtype=np.float64)
        self._build_roads()
        self.assets: List[PlacedAsset] = self._generate_assets()

    def _build_roads(self) -> None:
        seg_a: List[np.ndarray] = []
        seg_b: List[np.ndarray] = []
        seg_za: List[np.ndarray] = []
        seg_zb: List[np.ndarray] = []
        seg_hw: List[np.ndarray] = []

        for spec in self.road_specs:
            xy = _catmull_rom_chain(spec.control_xy, step_m=4.0)
            z_base = base_terrain_height(xy[:, 0], xy[:, 1])
            # Mild 1D Gaussian-like smoothing along road interior while pinning exact endpoints
            # so junctions always meet at identical elevations.
            z_smooth = z_base.copy()
            for _ in range(3):
                if len(z_smooth) > 2:
                    z_smooth[1:-1] = 0.25 * z_smooth[:-2] + 0.5 * z_smooth[1:-1] + 0.25 * z_smooth[2:]

            pts_xyz = np.column_stack([xy[:, 0], xy[:, 1], z_smooth + ROAD_SURFACE_LIFT_M])
            diffs = np.diff(xy, axis=0)
            seg_lens = np.linalg.norm(diffs, axis=1)
            cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])

            tangents = np.zeros_like(xy)
            if len(xy) >= 2:
                tangents[0] = diffs[0] / max(1e-9, seg_lens[0])
                tangents[-1] = diffs[-1] / max(1e-9, seg_lens[-1])
                if len(xy) > 2:
                    mid = xy[2:] - xy[:-2]
                    nrm = np.maximum(1e-9, np.linalg.norm(mid, axis=1, keepdims=True))
                    tangents[1:-1] = mid / nrm

            self.roads.append(
                SampledRoad(
                    spec=spec,
                    points_xyz=pts_xyz,
                    tangents_xy=tangents,
                    cum_s=cum_s,
                    length_m=float(cum_s[-1]),
                )
            )
            seg_a.append(xy[:-1])
            seg_b.append(xy[1:])
            seg_za.append(z_smooth[:-1])
            seg_zb.append(z_smooth[1:])
            seg_hw.append(np.full(len(xy) - 1, 0.5 * spec.width_m, dtype=np.float64))

        self._road_seg_a = np.vstack(seg_a)
        self._road_seg_b = np.vstack(seg_b)
        self._road_seg_za = np.concatenate(seg_za)
        self._road_seg_zb = np.concatenate(seg_zb)
        self._road_seg_half_w = np.concatenate(seg_hw)

    def distance_to_road(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized shortest distance from query XY points to road centerlines.

        Returns ``(dist_from_edge_m, dist_from_center_m, nearest_roadbed_z_m)`` where
        ``dist_from_edge_m <= 0`` means inside the paved/tracked road surface.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        orig_shape = x_arr.shape
        px = x_arr.ravel()
        py = y_arr.ravel()
        n_pts = px.size

        a = self._road_seg_a
        ab = self._road_seg_b - a
        ab_len2 = np.maximum(1e-9, np.sum(ab * ab, axis=1))
        za = self._road_seg_za
        dz = self._road_seg_zb - za
        hw = self._road_seg_half_w

        best_edge_d = np.full(n_pts, np.inf, dtype=np.float64)
        best_center_d = np.full(n_pts, np.inf, dtype=np.float64)
        best_z = np.zeros(n_pts, dtype=np.float64)

        # Process in chunks to keep peak memory small even for 4096x4096 textures
        chunk = 8192
        for start in range(0, n_pts, chunk):
            end = min(n_pts, start + chunk)
            qx = px[start:end, None]
            qy = py[start:end, None]
            apx = qx - a[None, :, 0]
            apy = qy - a[None, :, 1]
            t = np.clip((apx * ab[None, :, 0] + apy * ab[None, :, 1]) / ab_len2[None, :], 0.0, 1.0)
            cx = a[None, :, 0] + t * ab[None, :, 0]
            cy = a[None, :, 1] + t * ab[None, :, 1]
            dc = np.hypot(qx - cx, qy - cy)
            de = dc - hw[None, :]
            idx = np.argmin(de, axis=1)
            rows = np.arange(end - start)
            best_edge_d[start:end] = de[rows, idx]
            best_center_d[start:end] = dc[rows, idx]
            best_z[start:end] = za[idx] + t[rows, idx] * dz[idx]

        return (
            best_edge_d.reshape(orig_shape),
            best_center_d.reshape(orig_shape),
            best_z.reshape(orig_shape),
        )

    def terrain_height(self, x: Any, y: Any) -> np.ndarray:
        """Graded terrain elevation with smooth C1 roadbed cut-and-fill blending."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        z_nat = base_terrain_height(x_arr, y_arr)
        edge_d, _, road_z = self.distance_to_road(x_arr, y_arr)
        # Flatten terrain within 2.4 m outside road edge; smoothly blend to natural terrain by 13.5 m
        w_nat = _smoothstep(2.4, 13.5, edge_d)
        return road_z * (1.0 - w_nat) + z_nat * w_nat

    def terrain_height_scalar(self, x: float, y: float) -> float:
        return float(self.terrain_height(np.array([x]), np.array([y]))[0])

    def biome_weights(self, x: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
        """Soft spatial blend weights summing to 1.0 across all 5 source.pdf biomes."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        # Organic boundary warping so zone borders look natural from 105 m AGL
        warp_x = 16.0 * np.sin(y * 0.021 + 0.5) + 8.0 * np.cos((x + y) * 0.037)
        warp_y = 16.0 * np.cos(x * 0.019 - 0.3) + 8.0 * np.sin((x - y) * 0.033)
        xw = x + warp_x
        yw = y + warp_y

        # Biome score fields (smooth Gaussian / half-plane affinities)
        w_town = (
            _smoothstep(-135.0, -90.0, xw)
            * (1.0 - _smoothstep(55.0, 95.0, xw))
            * _smoothstep(-215.0, -175.0, yw)
            * (1.0 - _smoothstep(65.0, 105.0, yw))
        )
        w_rural = (
            _smoothstep(55.0, 100.0, xw)
            * (1.0 - _smoothstep(45.0, 95.0, yw))
        )
        w_forest = (
            _smoothstep(25.0, 90.0, xw)
            * _smoothstep(45.0, 95.0, yw)
        )
        w_gobi = (
            (1.0 - _smoothstep(25.0, 90.0, xw))
            * _smoothstep(55.0, 105.0, yw)
            * _smoothstep(-215.0, -165.0, xw)
        )
        w_desert = (
            (1.0 - _smoothstep(-185.0, -125.0, xw))
            * (1.0 - _smoothstep(135.0, 185.0, yw))
        )

        # Fallback Gobi/desert baseline outside core so sum never drops to 0
        w_gobi = w_gobi + 0.08 * _smoothstep(-60.0, 60.0, yw) + 0.03
        w_desert = w_desert + 0.05 * (1.0 - _smoothstep(-120.0, 20.0, xw))
        w_rural = w_rural + 0.03 * _smoothstep(40.0, 140.0, xw) * (1.0 - _smoothstep(20.0, 90.0, yw))

        total = np.maximum(1e-9, w_town + w_rural + w_forest + w_gobi + w_desert)
        return {
            "town": w_town / total,
            "rural": w_rural / total,
            "forest": w_forest / total,
            "gobi": w_gobi / total,
            "desert": w_desert / total,
        }

    def dominant_biome(self, x: float, y: float) -> str:
        w = self.biome_weights(np.array([x]), np.array([y]))
        return max(w.keys(), key=lambda k: float(w[k][0]))

    # -----------------------------------------------------------------------
    # High-density deterministic 3D asset placement
    # -----------------------------------------------------------------------

    def _generate_assets(self) -> List[PlacedAsset]:
        rng = np.random.default_rng(self.seed)
        placed: List[PlacedAsset] = []
        counters: Dict[str, int] = {}

        def _can_place(
            x: float,
            y: float,
            radius: float,
            min_road_edge_clearance: float,
            min_pad_dist: float = 17.0,
            overlap_factor: float = 0.88,
        ) -> bool:
            if not (CORE_BOUNDS_M[0] - 25.0 <= x <= CORE_BOUNDS_M[1] + 25.0):
                return False
            if not (CORE_BOUNDS_M[2] - 25.0 <= y <= CORE_BOUNDS_M[3] + 25.0):
                return False
            if math.hypot(x - HELIPAD_CENTER_XY[0], y - HELIPAD_CENTER_XY[1]) < min_pad_dist + radius * 0.5:
                return False
            edge_d, _, _ = self.distance_to_road(np.array([x]), np.array([y]))
            if float(edge_d[0]) < min_road_edge_clearance:
                return False
            for other in placed:
                min_sep = (radius + other.radius_m) * overlap_factor
                if (x - other.x) ** 2 + (y - other.y) ** 2 < min_sep * min_sep:
                    return False
            return True

        def _add(model: str, x: float, y: float, yaw: float, zone: str, force: bool = False,
                 min_road_clear: float = 2.0, min_pad: float = 17.0, overlap_factor: float = 0.88) -> bool:
            info = MODEL_CATALOG[model]
            rad = float(info["radius"])
            if not force and not _can_place(x, y, rad, min_road_clear, min_pad, overlap_factor):
                return False
            z = self.terrain_height_scalar(x, y) - float(info["sink"])
            counters[model] = counters.get(model, 0) + 1
            name = f"{zone}_{model}_{counters[model]:03d}"
            placed.append(
                PlacedAsset(
                    name=name,
                    model=model,
                    uri=f"model://{model}",
                    zone=zone,
                    category=str(info["cat"]),
                    x=float(x),
                    y=float(y),
                    z=float(z),
                    yaw=float(yaw),
                    radius_m=rad,
                    bbox_m=tuple(info["bbox"]),
                )
            )
            return True

        # --- 1. Curated Landmark & Scale-Reference Structures (100% deterministic) ---
        # Town downtown & emergency hub around helipad (0, 0)
        curated_town = [
            ("apartment",         -62.0, -112.0, 0.0),
            ("apartment",         -22.0, -112.0, math.pi / 2.0),
            ("osrf_first_office",  12.0, -115.0, 0.0),
            ("gas_station",       -126.0, -115.0, math.pi / 2.0),
            ("fast_food",         -126.0, -2.0, 0.0),
            ("post_office",       -58.0, -12.0, 0.0),
            ("law_office",        -58.0,  22.0, 0.0),
            ("salon",             -36.0,  28.0, -math.pi / 2.0),
            ("thrift_shop",        22.0, -25.0, math.pi),
            ("house_1",           -60.0,  86.0, 0.0),
            ("house_2",           -22.0,  86.0, 0.0),
            ("house_3",            14.0,  86.0, 0.0),
            ("house_1",           -125.0, 88.0, math.pi / 2.0),
            ("law_office",         72.0, -120.0, math.pi),
            ("salon",              72.0, -95.0, math.pi),
            ("house_2",           -62.0, -148.0, math.pi),
            ("house_3",           -22.0, -148.0, math.pi),
            ("post_office",        16.0, -148.0, math.pi),
            ("gazebo",            -26.0, -24.0, 0.0),
            ("fountain",           16.0,  22.0, 0.0),
            # Emergency disaster/collapse rescue site on town south-west block (source.pdf 1.1)
            ("brick_wall_hole_1", -114.0, -150.0, 0.15),
            ("brick_wall_hole_2", -122.0, -144.0, 1.45),
            ("brick_wall_3",      -114.0, -138.0, -0.20),
            ("wall_debris",       -110.0, -146.0, 0.4),
            ("wall_debris",       -118.0, -148.0, 1.2),
            ("ambulance",         -102.0, -146.0, 0.0),
            ("ambulance",         -102.0, -134.0, 0.15),
            # Parked town emergency / civilian vehicles
            ("ambulance",          16.0,  -4.0, math.pi / 2.0),
            ("pickup",            -38.0, -72.0, math.pi / 2.0),
            ("suv",               -12.0, -72.0, math.pi / 2.0),
            ("hatchback_blue",     26.0,  38.0, 0.0),
            ("hatchback_red",     -76.0, -92.0, 0.0),
            ("hatchback",         -76.0,  18.0, 0.0),
            ("suv",                32.0, -140.0, 0.0),
        ]
        for model, x, y, yaw in curated_town:
            _add(model, x, y, yaw, "town", min_road_clear=1.8, min_pad=13.0, overlap_factor=0.72)

        # Town streetlights & traffic signs along town road intersections
        town_intersections = [
            (-90.0, -175.0), (45.0, -175.0), (-90.0, -55.0),
            (45.0, -55.0), (-90.0, 55.0), (45.0, 55.0),
        ]
        for jx, jy in town_intersections:
            _add("stop_light_post", jx + 7.2, jy + 7.2, math.pi, "town", min_road_clear=1.2, min_pad=12.0, overlap_factor=0.65)
            _add("lamp_post", jx - 7.5, jy - 7.5, 0.0, "town", min_road_clear=1.2, min_pad=12.0, overlap_factor=0.65)
            _add("stop_sign", jx + 7.0, jy - 7.0, math.pi / 2.0, "town", min_road_clear=1.0, min_pad=12.0, overlap_factor=0.65)
            _add("fire_hydrant", jx - 7.0, jy + 7.0, 0.0, "town", min_road_clear=1.0, min_pad=12.0, overlap_factor=0.65)

        # --- 2. Rural Village Compounds (SE quadrant) ---
        curated_rural = [
            ("house_1",     96.0,  -92.0,  0.0),
            ("house_2",     126.0, -95.0,  0.0),
            ("house_3",     175.0, -95.0,  math.pi / 2.0),
            ("house_2",     102.0, -138.0, math.pi),
            ("house_1",     152.0, -142.0, math.pi),
            ("house_3",     192.0, -142.0, -math.pi / 2.0),
            ("house_2",     95.0,  -15.0,  0.0),
            ("house_3",     122.0,  18.0,  math.pi / 2.0),
            ("house_1",     185.0, -12.0,  0.0),
            ("house_2",     185.0,  22.0,  math.pi),
            ("house_3",     112.0, -206.0, 0.0),
            ("house_1",     168.0, -206.0, 0.0),
            ("post_office", 125.0, -26.0,  math.pi),
            ("brick_wall_3", 96.0, -106.0, math.pi / 2.0),
            ("brick_wall_3", 152.0, -128.0, math.pi / 2.0),
            ("brick_wall_3", 185.0, -26.0, math.pi / 2.0),
            ("pickup",      112.0, -72.0,  math.pi / 2.0),
            ("pickup",      166.0, -72.0,  math.pi / 2.0),
            ("suv",         135.0,  36.0,  0.0),
            ("hatchback",   198.0, -162.0, math.pi / 2.0),
            ("pickup",      218.0, -82.0,  0.0),
        ]
        for model, x, y, yaw in curated_rural:
            _add(model, x, y, yaw, "rural", min_road_clear=2.5, min_pad=18.0, overlap_factor=0.78)

        # --- 3. Gobi Gravel Outpost & Landmarks (NW quadrant) ---
        curated_gobi = [
            ("gas_station",  -142.0, 148.0, 0.0),
            ("osrf_first_office", -28.0, 145.0, 0.0),
            ("house_3",      -108.0, 146.0, math.pi),
            ("house_2",       -15.0, 222.0, 0.0),
            ("house_3",      -165.0, 218.0, 0.15),
            ("brick_wall_3", -132.0, 130.0, math.pi / 2.0),
            ("brick_wall_3", -152.0, 130.0, math.pi / 2.0),
            ("pickup",       -122.0, 174.0, math.pi / 2.0),
            ("suv",           -48.0, 172.0, math.pi / 2.0),
            ("suv",           -98.0, 108.0, 0.1),
            ("pickup",       -182.0,  42.0, -0.6),
            ("ambulance",     -42.0, 152.0, math.pi / 2.0),
            ("telephone_pole", -120.0, 198.0, 0.0),
            ("telephone_pole",  -40.0, 200.0, 0.0),
            ("telephone_pole",   30.0, 208.0, 0.0),
        ]
        for model, x, y, yaw in curated_gobi:
            _add(model, x, y, yaw, "gobi", min_road_clear=2.8, min_pad=18.0, overlap_factor=0.80)

        # --- 4. Mountain Forest Ranger Station & Radio Tower (NE quadrant) ---
        curated_forest = [
            ("radio_tower", 192.0, 145.0, 0.0),
            ("house_3",     168.0, 118.0, -0.4),
            ("house_2",     116.0, 222.0, 0.2),
            ("house_3",     252.0, 145.0, 1.3),
            ("suv",         156.0, 118.0, 0.2),
            ("pickup",      196.0, 185.0, 1.4),
        ]
        for model, x, y, yaw in curated_forest:
            _add(model, x, y, yaw, "forest", min_road_clear=3.0, min_pad=18.0, overlap_factor=0.80)

        # --- 5. Desert Track Checkpoints & Survey Vehicles (W edge) ---
        curated_desert = [
            ("house_3",        -188.0, -96.0,  0.3),
            ("house_2",        -188.0, -210.0, 0.0),
            ("brick_wall_2",   -206.0, -82.0,  0.2),
            ("brick_wall_2",   -214.0, -86.0,  1.6),
            ("pickup",         -228.0, -76.0,  0.1),
            ("suv",            -228.0,  22.0, -0.15),
            ("pickup",         -180.0, -162.0, math.pi / 2.0),
            ("suv",            -224.0, 118.0,  0.25),
            ("telephone_pole", -260.0, -90.0,  0.0),
            ("telephone_pole", -260.0,  10.0,  0.0),
            ("telephone_pole", -260.0, 110.0,  0.0),
        ]
        for model, x, y, yaw in curated_desert:
            _add(model, x, y, yaw, "desert", min_road_clear=2.8, min_pad=18.0, overlap_factor=0.80)

        # --- 6. High-density Biome-Driven Vegetation & Road-Side Trees ---
        # A. Dense mixed pine + oak forest in NE mountain sector (target ~150 trees)
        forest_attempts = 0
        forest_placed = 0
        while forest_placed < 155 and forest_attempts < 2400:
            forest_attempts += 1
            x = float(rng.uniform(48.0, 295.0))
            y = float(rng.uniform(62.0, 245.0))
            # Concentrate along mountain forest corridors and ridges
            edge_d, _, _ = self.distance_to_road(np.array([x]), np.array([y]))
            if float(edge_d[0]) > 75.0 and rng.random() > 0.35:
                continue
            model = "pine_tree" if rng.random() < 0.72 else "oak_tree"
            # Allow close canopy clustering in forest while keeping road lanes clear
            clear = 2.6 if model == "pine_tree" else 4.2
            if _add(model, x, y, float(rng.uniform(0, 2 * math.pi)), "forest",
                    min_road_clear=clear, min_pad=22.0, overlap_factor=0.72):
                forest_placed += 1

        # B. Rural village shade trees & farm windbreaks (target ~48 trees)
        rural_attempts = 0
        rural_placed = 0
        while rural_placed < 48 and rural_attempts < 900:
            rural_attempts += 1
            x = float(rng.uniform(62.0, 275.0))
            y = float(rng.uniform(-230.0, 58.0))
            model = "oak_tree" if rng.random() < 0.65 else "pine_tree"
            clear = 3.8 if model == "oak_tree" else 2.5
            if _add(model, x, y, float(rng.uniform(0, 2 * math.pi)), "rural",
                    min_road_clear=clear, min_pad=22.0, overlap_factor=0.85):
                rural_placed += 1

        # C. Town avenue & park trees (target ~28 trees)
        town_attempts = 0
        town_placed = 0
        while town_placed < 28 and town_attempts < 700:
            town_attempts += 1
            x = float(rng.uniform(-145.0, 62.0))
            y = float(rng.uniform(-210.0, 105.0))
            model = "oak_tree" if rng.random() < 0.55 else "pine_tree"
            clear = 4.4 if model == "oak_tree" else 3.2
            if _add(model, x, y, float(rng.uniform(0, 2 * math.pi)), "town",
                    min_road_clear=clear, min_pad=18.0, overlap_factor=0.88):
                town_placed += 1

        # D. Sparse Gobi & desert road-shoulder scrub trees (provides 3.3.2.6 visual features)
        arid_attempts = 0
        arid_placed = 0
        while arid_placed < 34 and arid_attempts < 900:
            arid_attempts += 1
            x = float(rng.uniform(-285.0, 25.0))
            y = float(rng.uniform(-220.0, 235.0))
            zone = self.dominant_biome(x, y)
            if zone not in ("gobi", "desert"):
                continue
            edge_d, _, _ = self.distance_to_road(np.array([x]), np.array([y]))
            if not (4.0 <= float(edge_d[0]) <= 36.0):
                continue
            model = "pine_tree" if rng.random() < 0.55 else "oak_tree"
            if _add(model, x, y, float(rng.uniform(0, 2 * math.pi)), zone,
                    min_road_clear=4.0, min_pad=22.0, overlap_factor=1.1):
                arid_placed += 1

        return placed

    # -----------------------------------------------------------------------
    # Ground Truth JSON (compatible with stage_h0_metrics.py & source.pdf 4.2)
    # -----------------------------------------------------------------------

    def build_ground_truth(self, world_path: str) -> Dict[str, Any]:
        roads_gt: List[Dict[str, Any]] = []
        total_len = 0.0
        for r in self.roads:
            total_len += r.length_m
            roads_gt.append(
                {
                    "id": r.spec.road_id,
                    "start_node": r.spec.start_node,
                    "end_node": r.spec.end_node,
                    "width_m": r.spec.width_m,
                    "surface": r.spec.surface,
                    "terrain_zone": r.spec.zone,
                    "length_m": round(r.length_m, 3),
                    "points": [[round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)]
                               for p in r.points_xyz],
                }
            )

        # Build independent 1000 m segments across chained main network routes per 4.2(1)
        # Chaining ordered roads produces >=3 full 1000 m evaluation segments.
        chained_order = [
            ("desert_south_link", False),
            ("town_south_main", False),
            ("rural_south_main", False),
            ("rural_east_main", False),
            ("forest_east_climb", False),
            ("forest_north_ridge", False),
            ("gobi_north_east", False),
            ("gobi_north_west", False),
            ("desert_west_north", False),
            ("desert_west_south", False),
            ("town_west_south", False),
            ("town_west_north", False),
            ("town_north_main", False),
            ("town_east_north", True),
            ("town_east_south", True),
            ("rural_mid_west", False),
            ("rural_village_spur", False),
            ("forest_center_climb", False),
            ("gobi_center_link", False),
        ]
        road_map = {r.spec.road_id: r for r in self.roads}
        chain_pts: List[np.ndarray] = []
        chain_w: List[float] = []
        for rid, rev in chained_order:
            pts = road_map[rid].points_xyz[::-1] if rev else road_map[rid].points_xyz
            if chain_pts and np.linalg.norm(chain_pts[-1][-1, :2] - pts[0, :2]) < 1.0:
                chain_pts.append(pts[1:])
            else:
                chain_pts.append(pts)
            chain_w.append(road_map[rid].spec.width_m)

        # Generate 10 deterministic checkpoints per 1000 m segment on road surfaces
        checkpoints: List[Dict[str, Any]] = []
        lateral_pattern = (-0.75, -0.35, 0.0, 0.35, 0.75)
        cum_m = 0.0
        seg_len_m = 1000.0
        next_cp_idx = 0
        # Walk each road in order and drop checkpoints every 100 m (10 per 1000 m segment)
        for rid, rev in chained_order:
            r = road_map[rid]
            pts = r.points_xyz[::-1] if rev else r.points_xyz
            diffs = np.diff(pts, axis=0)
            lens = np.linalg.norm(diffs, axis=1)
            local_s = np.concatenate([[0.0], np.cumsum(lens)])
            r_len = float(local_s[-1])
            while (next_cp_idx + 0.5) * 100.0 < cum_m + r_len:
                target_global = (next_cp_idx + 0.5) * 100.0
                target_local = target_global - cum_m
                idx = int(np.searchsorted(local_s, target_local, side="right") - 1)
                idx = max(0, min(len(pts) - 2, idx))
                span = max(1e-9, float(local_s[idx + 1] - local_s[idx]))
                u = (target_local - float(local_s[idx])) / span
                c = pts[idx] * (1.0 - u) + pts[idx + 1] * u
                tan = pts[idx + 1] - pts[idx]
                tan = tan / max(1e-9, float(np.linalg.norm(tan)))
                lat = np.array([-tan[1], tan[0], 0.0], dtype=np.float64)
                lat = lat / max(1e-9, float(np.linalg.norm(lat)))
                nrm = np.cross(tan, lat)
                nrm = nrm / max(1e-9, float(np.linalg.norm(nrm)))
                if nrm[2] < 0.0:
                    nrm = -nrm
                offset = lateral_pattern[next_cp_idx % len(lateral_pattern)] * (0.5 * r.spec.width_m)
                xyz = c + lat * offset
                seg_id = int(target_global // seg_len_m)
                checkpoints.append(
                    {
                        "segment_id": seg_id,
                        "chainage_m": round(target_global, 2),
                        "road_id": rid,
                        "terrain_zone": r.spec.zone,
                        "xyz": [round(float(v), 4) for v in xyz],
                        "normal": [round(float(v), 6) for v in nrm],
                    }
                )
                next_cp_idx += 1
            cum_m += r_len

        # Junction inventory (degree >= 2)
        deg: Dict[str, int] = {k: 0 for k in JUNCTION_NODES}
        for spec in self.road_specs:
            deg[spec.start_node] += 1
            deg[spec.end_node] += 1
        junctions_gt = [
            {
                "id": jid,
                "degree": deg[jid],
                "kind": "4-way" if deg[jid] >= 4 else ("3-way" if deg[jid] == 3 else "corner"),
                "xyz": [
                    round(xy[0], 3),
                    round(xy[1], 3),
                    round(self.terrain_height_scalar(xy[0], xy[1]) + ROAD_SURFACE_LIFT_M, 4),
                ],
                "terrain_zone": self.dominant_biome(xy[0], xy[1]),
            }
            for jid, xy in JUNCTION_NODES.items()
        ]

        # Independent scale-check reference pairs per source.pdf 3.3.2.2 / 4.2(2)
        scale_refs = [
            {
                "id": "scale_town_block_ns",
                "description": "Town west arterial block N_S1 to N_T1 centre-to-centre span",
                "p0_xy": list(JUNCTION_NODES["N_S1"]),
                "p1_xy": list(JUNCTION_NODES["N_T1"]),
                "true_distance_m": round(float(np.hypot(
                    JUNCTION_NODES["N_T1"][0] - JUNCTION_NODES["N_S1"][0],
                    JUNCTION_NODES["N_T1"][1] - JUNCTION_NODES["N_S1"][1],
                )), 4),
            },
            {
                "id": "scale_town_block_ew",
                "description": "Town south main N_S1 to N_S2 centre-to-centre span",
                "p0_xy": list(JUNCTION_NODES["N_S1"]),
                "p1_xy": list(JUNCTION_NODES["N_S2"]),
                "true_distance_m": round(float(np.hypot(
                    JUNCTION_NODES["N_S2"][0] - JUNCTION_NODES["N_S1"][0],
                    JUNCTION_NODES["N_S2"][1] - JUNCTION_NODES["N_S1"][1],
                )), 4),
            },
            {
                "id": "scale_helipad_width",
                "description": "Emergency helipad concrete pad width",
                "center_xy": list(HELIPAD_CENTER_XY),
                "true_distance_m": HELIPAD_SIZE_M,
            },
            {
                "id": "scale_rural_spur",
                "description": "Rural village spur N_V1 to N_V2 span",
                "p0_xy": list(JUNCTION_NODES["N_V1"]),
                "p1_xy": list(JUNCTION_NODES["N_V2"]),
                "true_distance_m": round(float(np.hypot(
                    JUNCTION_NODES["N_V2"][0] - JUNCTION_NODES["N_V1"][0],
                    JUNCTION_NODES["N_V2"][1] - JUNCTION_NODES["N_V1"][1],
                )), 4),
            },
            {
                "id": "scale_gobi_outpost",
                "description": "Gobi gas_station nominal building footprint length",
                "center_xy": [-142.0, 148.0],
                "true_distance_m": 30.0,
            },
        ]

        # Continuous UGV GPS-denied corridor (>=550 m, low grade)
        ugv_corridor_ids = ["desert_south_link", "town_south_main", "rural_south_main", "rural_east_main"]
        ugv_len = sum(road_map[rid].length_m for rid in ugv_corridor_ids)

        zone_counts: Dict[str, int] = {}
        cat_counts: Dict[str, int] = {}
        for a in self.assets:
            zone_counts[a.zone] = zone_counts.get(a.zone, 0) + 1
            cat_counts[a.category] = cat_counts.get(a.category, 0) + 1

        return {
            "schema_version": 1,
            "dataset": "callis_western_valley_ground_truth",
            "world_name": WORLD_NAME,
            "world_file": world_path,
            "coordinate_frame": {
                "name": "Gazebo world ENU",
                "axes": "+X east, +Y north, +Z up",
                "origin": "Emergency helipad center (0, 0, 0)",
                "units": "metres, degrees",
            },
            "generator": {
                "seed": self.seed,
                "core_bounds_m": list(CORE_BOUNDS_M),
                "skirt_bounds_m": list(SKIRT_BOUNDS_M),
            },
            "summary": {
                "road_segments": len(self.roads),
                "total_road_length_m": round(total_len, 2),
                "junction_count": len(junctions_gt),
                "multi_way_intersections": sum(1 for j in junctions_gt if j["degree"] >= 3),
                "ugv_gps_denied_corridor_ids": ugv_corridor_ids,
                "ugv_gps_denied_corridor_length_m": round(ugv_len, 2),
                "total_3d_assets": len(self.assets),
                "assets_by_zone": zone_counts,
                "assets_by_category": cat_counts,
            },
            "roads": roads_gt,
            "checkpoints": checkpoints,
            "junctions": junctions_gt,
            "scale_references": scale_refs,
        }

    # -----------------------------------------------------------------------
    # Terrain-following >=100 m AGL high-altitude survey routes
    # -----------------------------------------------------------------------

    def build_survey_route(
        self,
        route_name: str,
        world_path: str,
        gt_path: str,
        alt_agl_m: float = 105.0,
        speed_mps: float = 10.0,
        quick: bool = False,
    ) -> Dict[str, Any]:
        """Build a smooth terrain-following 105 m AGL survey route covering the valley.

        At 105 m AGL with 70 deg HFOV (~147 m ground swath), a 4-strip lawnmower +
        perimeter pass with ~115 m strip spacing gives full multi-view overlap across
        the entire 600 m x 500 m core and every road/intersection in 3-4 minutes.
        """
        if quick:
            xy_track = [
                (0.0, 0.0),
                (-190.0, -165.0),
                (195.0, -165.0),
                (215.0, 145.0),
                (-180.0, 155.0),
                (0.0, 0.0),
            ]
            desc = "Quick 105 m AGL perimeter loop (~1.5 km, ~2.5 min) over all 5 Western Valley biomes."
        else:
            # 4 overlapping east-west strips (spacing 112 m < 147 m swath => >=24% sidelap)
            # plus eastern mountain-forest climb & western desert track coverage
            xy_track = [
                (0.0, 0.0),
                (-235.0, -175.0),
                (230.0, -175.0),
                (230.0, -60.0),
                (-235.0, -60.0),
                (-235.0, 60.0),
                (235.0, 60.0),
                (235.0, 180.0),
                (-225.0, 180.0),
                (-100.0, 55.0),
                (0.0, 0.0),
            ]
            desc = (
                "Full 105 m AGL terrain-following survey (~2.8 km, ~4.5 min @ 10 m/s) "
                "achieving 100% multi-view coverage of the 600 m x 500 m Western Valley "
                "(town, rural, mountain forest, Gobi gravel, desert tracks)."
            )

        # Densify long legs every ~110 m so terrain-following Z smoothly tracks valley slopes
        dense_xy: List[Tuple[float, float]] = [xy_track[0]]
        for p0, p1 in zip(xy_track[:-1], xy_track[1:]):
            dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            n_sub = max(1, int(math.ceil(dist / 110.0)))
            for k in range(1, n_sub + 1):
                u = k / float(n_sub)
                dense_xy.append((p0[0] * (1.0 - u) + p1[0] * u, p0[1] * (1.0 - u) + p1[1] * u))

        waypoints: List[Dict[str, Any]] = []
        total_dist = 0.0
        for idx, (x, y) in enumerate(dense_xy):
            surf_z = self.terrain_height_scalar(x, y)
            z_abs = surf_z + alt_agl_m
            if idx > 0:
                total_dist += math.hypot(x - dense_xy[idx - 1][0], y - dense_xy[idx - 1][1])
            if idx + 1 < len(dense_xy):
                dx = dense_xy[idx + 1][0] - x
                dy = dense_xy[idx + 1][1] - y
                yaw_rad = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-3 else 0.0
            else:
                yaw_rad = 0.0
            waypoints.append(
                {
                    "x_m": round(x, 2),
                    "y_m": round(y, 2),
                    "z_m": round(z_abs, 2),
                    "surface_z_m": round(surf_z, 2),
                    "altitude_agl_m": round(alt_agl_m, 2),
                    "yaw_rad": round(yaw_rad, 5),
                    "yaw_deg": round(math.degrees(yaw_rad), 2),
                    "terrain_zone": self.dominant_biome(x, y),
                }
            )

        return {
            "schema_version": 1,
            "route_name": route_name,
            "description": desc,
            "world": world_path,
            "ground_truth": gt_path,
            "coordinate_frame": "MAVROS_LOCAL_ENU",
            "spawn_world_xyz_m": [0.0, 0.0, 0.35],
            "cruise_alt_agl_m": float(alt_agl_m),
            "cruise_speed_mps": float(speed_mps),
            "total_horizontal_length_m": round(total_dist, 1),
            "estimated_duration_s": round(total_dist / max(1.0, speed_mps) + 45.0, 1),
            "waypoints": waypoints,
        }
