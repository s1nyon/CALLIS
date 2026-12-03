#!/usr/bin/env python3
"""Acceptance tests for the Callis Western Valley Stage H0 scene.

The suite validates the procedural scene kernel
(``callis_sim.western_valley_scene``), its ground truth, its terrain-following
survey routes, and — when they have already been generated — the Gazebo world,
environment model and ground-truth JSON artefacts.

Run from the repository root with::

    python3 catkin_ws/src/callis_sim/scripts/test_western_valley_world.py -v

or::

    python3 -m unittest catkin_ws/src/callis_sim/scripts/test_western_valley_world.py -v
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PKG_ROOT = SCRIPT_DIR.parent
PKG_SRC = PKG_ROOT / "src"
REPO_ROOT = PKG_ROOT.parents[2]

if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from callis_sim import stage_h0_metrics  # noqa: E402
from callis_sim.western_valley_scene import (  # noqa: E402
    CORE_BOUNDS_M,
    HELIPAD_CENTER_XY,
    MODEL_CATALOG,
    WORLD_NAME,
    WesternValleyScene,
)


WORLD_PATH = PKG_ROOT / "worlds" / "callis_western_valley.world"
MODEL_SDF_PATH = PKG_ROOT / "models" / "callis_western_valley_env" / "model.sdf"
GT_JSON_CANDIDATES = (
    PKG_ROOT / "worlds" / "western_valley_gt.json",
    PKG_ROOT / "western_valley_gt.json",
    PKG_ROOT / "config" / "western_valley_gt.json",
    PKG_ROOT / "maps" / "western_valley_gt.json",
)

MODEL_ROOTS = (
    PKG_ROOT / "models",
    REPO_ROOT / "maps" / "osrf_gazebo_models",
    REPO_ROOT / "maps" / "gazebo_models_worlds_collection" / "models",
)

XML_ASSET_SUFFIXES = {".obj", ".png", ".jpg", ".jpeg"}

# Geometry / acceptance thresholds from doc/source.pdf and the Stage H0 plan.
HELIPAD_FLAT_CHECK_RADIUS_M = 20.0
HELIPAD_FLAT_TOLERANCE_M = 0.02
CORE_MIN_PEAK_M = 10.0
MAX_ROAD_GRADE = 0.09
MIN_TOTAL_ROAD_LENGTH_M = 2200.0
MIN_TRUE_JUNCTIONS = 10
MIN_UGV_CORRIDOR_M = 550.0
MIN_ASSET_COUNT = 250
MIN_ROAD_EDGE_CLEARANCE_M = 0.8
HELIPAD_OBSTACLE_RADIUS_M = 12.0
ASSET_Z_OFFSET_RANGE_M = (-0.35, 0.15)
MIN_GT_CHECKPOINTS = 25
MIN_GT_SCALE_REFERENCES = 5
CORRIDOR_MAX_RMSE_M = 0.05
SURVEY_AGL_M = 105.0
SURVEY_MIN_AGL_M = 100.0
SURVEY_SPEED_MPS = 10.0
SURVEY_MIN_Z_SPAN_M = 8.0


@lru_cache(maxsize=None)
def _is_model_dir(path: Path) -> bool:
    """True when ``path`` is a Gazebo model directory with a config/SDF."""
    if not path.is_dir():
        return False
    if (path / "model.config").is_file():
        return True
    return any(child.suffix.lower() == ".sdf" for child in path.iterdir() if child.is_file())


@lru_cache(maxsize=None)
def resolve_model_dir(model_name: str):
    """Resolve a ``model://<name>`` URI against the local model collections."""
    for root in MODEL_ROOTS:
        for candidate in (root / model_name, root / "models" / model_name):
            if _is_model_dir(candidate):
                return candidate

    # Defensive fallback for collections that nest models one level deeper.
    for root in MODEL_ROOTS:
        if not root.is_dir():
            continue
        for dirpath, _dirnames, _filenames in os.walk(root):
            candidate = Path(dirpath)
            if candidate.name == model_name and _is_model_dir(candidate):
                return candidate
    return None


def _local_tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


class WesternValleySceneAcceptanceTest(unittest.TestCase):
    """End-to-end acceptance checks for the Western Valley scene."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = WesternValleyScene()
        cls.world_label = str(WORLD_PATH)
        cls.gt_path_label = str(GT_JSON_CANDIDATES[0])
        cls.gt = cls.scene.build_ground_truth(cls.world_label)
        cls.full_route = cls.scene.build_survey_route(
            "callis_western_valley_full_survey",
            cls.world_label,
            cls.gt_path_label,
            alt_agl_m=SURVEY_AGL_M,
            speed_mps=SURVEY_SPEED_MPS,
            quick=False,
        )
        cls.quick_route = cls.scene.build_survey_route(
            "callis_western_valley_quick_survey",
            cls.world_label,
            cls.gt_path_label,
            alt_agl_m=SURVEY_AGL_M,
            speed_mps=SURVEY_SPEED_MPS,
            quick=True,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _terrain_grid(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Evaluate ``terrain_height`` over a mesh grid in memory-safe chunks."""
        grid_x, grid_y = np.meshgrid(xs, ys)
        flat_x = grid_x.ravel()
        flat_y = grid_y.ravel()
        chunks = []
        for start in range(0, flat_x.size, 256):
            stop = start + 256
            chunks.append(self.scene.terrain_height(flat_x[start:stop], flat_y[start:stop]))
        return np.concatenate(chunks)

    @staticmethod
    def _road_grades(scene: WesternValleyScene):
        """Per-road maximum longitudinal grade (|dz| / horizontal ds)."""
        results = []
        for road in scene.roads:
            points = road.points_xyz
            horizontal = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))
            vertical = np.abs(np.diff(points[:, 2]))
            valid = horizontal > 1e-6
            if not np.any(valid):
                continue
            grade = vertical[valid] / horizontal[valid]
            results.append((road.spec.road_id, float(np.max(grade))))
        return results

    @staticmethod
    def _ideal_road_surface_cloud(scene: WesternValleyScene) -> np.ndarray:
        """Synthesise a noise-free point cloud lying on every road surface.

        Each road centreline is resampled at 1 m arc-length spacing and widened
        laterally across its full carriageway at roughly 0.5 m spacing.  The
        lateral surface is horizontal at the centreline elevation, matching the
        scene's roadbed model.  This is an independent idealisation of what a
        perfect LiDAR map of the road surface would contain.
        """
        clouds = []
        for road in scene.roads:
            points = road.points_xyz
            cumulative = road.cum_s
            if len(points) < 2 or cumulative[-1] <= 0.0:
                continue

            stations = np.arange(0.0, cumulative[-1] + 1e-9, 1.0)
            if stations[-1] < cumulative[-1] - 1e-9:
                stations = np.append(stations, cumulative[-1])

            centre_x = np.interp(stations, cumulative, points[:, 0])
            centre_y = np.interp(stations, cumulative, points[:, 1])
            centre_z = np.interp(stations, cumulative, points[:, 2])

            grad_x = np.gradient(centre_x)
            grad_y = np.gradient(centre_y)
            norm = np.hypot(grad_x, grad_y)
            norm[norm < 1e-9] = 1.0
            normal_x = -grad_y / norm
            normal_y = grad_x / norm

            half_width = 0.5 * float(road.spec.width_m)
            lateral_count = max(2, int(round(road.spec.width_m / 0.5)) + 1)
            offsets = np.linspace(-half_width, half_width, lateral_count)

            cloud_x = centre_x[:, None] + normal_x[:, None] * offsets[None, :]
            cloud_y = centre_y[:, None] + normal_y[:, None] * offsets[None, :]
            cloud_z = np.broadcast_to(centre_z[:, None], cloud_x.shape)
            clouds.append(np.column_stack((cloud_x.ravel(), cloud_y.ravel(), cloud_z.ravel())))

        if not clouds:
            return np.empty((0, 3), dtype=np.float64)
        return np.vstack(clouds)

    def _assert_waypoints_follow_terrain(self, route, label: str) -> None:
        self.assertGreaterEqual(len(route["waypoints"]), 10, f"{label}: too few waypoints")
        self.assertAlmostEqual(
            float(route["cruise_alt_agl_m"]), SURVEY_AGL_M, places=6, msg=f"{label}: cruise AGL"
        )
        self.assertGreaterEqual(
            float(route["cruise_speed_mps"]), SURVEY_SPEED_MPS, f"{label}: cruise speed"
        )

        z_values = []
        forest_z = []
        non_forest_z = []
        for waypoint in route["waypoints"]:
            for key in ("x_m", "y_m", "z_m", "surface_z_m", "altitude_agl_m"):
                self.assertTrue(
                    math.isfinite(float(waypoint[key])),
                    f"{label}: non-finite waypoint field {key}",
                )

            x = float(waypoint["x_m"])
            y = float(waypoint["y_m"])
            surface_z = float(waypoint["surface_z_m"])
            z_abs = float(waypoint["z_m"])
            agl = z_abs - surface_z

            self.assertGreaterEqual(
                agl, SURVEY_MIN_AGL_M, f"{label}: waypoint ({x}, {y}) only {agl:.3f} m AGL"
            )
            self.assertLessEqual(
                abs(agl - SURVEY_AGL_M),
                0.5,
                f"{label}: waypoint ({x}, {y}) AGL {agl:.3f} m is not 105 +/- 0.5 m",
            )
            self.assertAlmostEqual(
                float(waypoint["altitude_agl_m"]),
                SURVEY_AGL_M,
                places=6,
                msg=f"{label}: altitude_agl_m field",
            )
            self.assertAlmostEqual(
                surface_z,
                self.scene.terrain_height_scalar(x, y),
                delta=0.006,
                msg=f"{label}: surface_z_m does not match terrain_height at ({x}, {y})",
            )

            z_values.append(z_abs)
            if waypoint["terrain_zone"] == "forest":
                forest_z.append(z_abs)
            else:
                non_forest_z.append(z_abs)

        z_array = np.asarray(z_values, dtype=float)
        z_span = float(np.max(z_array) - np.min(z_array))
        self.assertGreaterEqual(
            z_span,
            SURVEY_MIN_Z_SPAN_M,
            f"{label}: absolute z only varies by {z_span:.2f} m; terrain following not visible",
        )

        highest = max(route["waypoints"], key=lambda item: float(item["z_m"]))
        self.assertEqual(
            highest["terrain_zone"],
            "forest",
            f"{label}: highest waypoint ({highest['x_m']}, {highest['y_m']}) is not in the "
            "north-east forest",
        )
        self.assertTrue(forest_z, f"{label}: no north-east forest waypoints")
        self.assertTrue(non_forest_z, f"{label}: no non-forest waypoints")
        self.assertGreaterEqual(
            float(max(forest_z) - min(non_forest_z)),
            SURVEY_MIN_Z_SPAN_M,
            f"{label}: forest climb does not lift absolute z by >= 8 m above the valley floor",
        )

    def _find_gt_json(self):
        for candidate in GT_JSON_CANDIDATES:
            if candidate.is_file():
                return candidate
        return None

    def _parse_xml(self, path: Path) -> ET.Element:
        try:
            return ET.parse(str(path)).getroot()
        except ET.ParseError as exc:  # pragma: no cover - only on broken artefacts
            self.fail(f"{path} is not well-formed XML: {exc}")

    def _candidate_asset_paths(self, reference: str, xml_path: Path):
        reference = reference.strip()
        candidates = []

        if reference.startswith("model://"):
            remainder = reference[len("model://"):]
            model_name, _, tail = remainder.partition("/")
            base = resolve_model_dir(model_name)
            if base is not None:
                candidates.append(base / tail if tail else base)
            for root in MODEL_ROOTS:
                candidates.append(root / remainder)
        elif reference.startswith("file://"):
            candidates.append(Path(reference[len("file://"):]))
        elif reference.startswith("package://"):
            remainder = reference[len("package://"):]
            candidates.extend((PKG_ROOT / remainder, REPO_ROOT / remainder))
        else:
            raw_path = Path(reference)
            if raw_path.is_absolute():
                candidates.append(raw_path)
            else:
                candidates.extend(
                    (
                        xml_path.parent / raw_path,
                        PKG_ROOT / raw_path,
                        REPO_ROOT / raw_path,
                        REPO_ROOT / "catkin_ws" / raw_path,
                    )
                )

        # Re-map container-absolute paths (e.g. /workspace/... or /catkin_ws/...).
        for marker in ("/catkin_ws/", "/workspace/"):
            index = reference.find(marker)
            if index >= 0:
                suffix = reference[index + len(marker):]
                candidates.append(REPO_ROOT / suffix)
                if marker == "/catkin_ws/":
                    candidates.append(REPO_ROOT / "catkin_ws" / suffix)

        unique = []
        seen = set()
        for candidate in candidates:
            key = str(candidate)
            if key not in seen:
                seen.add(key)
                unique.append(candidate)
        return unique

    def _collect_xml_asset_references(self, root: ET.Element):
        references = []
        for element in root.iter():
            if _local_tag(element) in {
                "uri",
                "texture",
                "mesh",
                "filename",
                "albedo_map",
                "normal_map",
                "diffuse",
            }:
                text = (element.text or "").strip()
                if text:
                    references.append(text)
            for value in element.attrib.values():
                value = value.strip()
                if value:
                    references.append(value)
        return references

    def _assert_xml_assets_exist(self, root: ET.Element, xml_path: Path, label: str) -> None:
        checked = set()
        for reference in self._collect_xml_asset_references(root):
            suffix = Path(reference.split("?", 1)[0]).suffix.lower()
            if suffix not in XML_ASSET_SUFFIXES:
                continue
            if reference in checked:
                continue
            checked.add(reference)

            resolved = next(
                (path for path in self._candidate_asset_paths(reference, xml_path) if path.is_file()),
                None,
            )
            self.assertIsNotNone(
                resolved,
                f"{label}: referenced asset {reference!r} does not exist locally",
            )
            self.assertGreater(
                resolved.stat().st_size,
                0,
                f"{label}: referenced asset {reference!r} resolved to empty file {resolved}",
            )

    # ------------------------------------------------------------------
    # 1. Terrain, helipad and road grades
    # ------------------------------------------------------------------
    def test_terrain_flat_helipad_and_continuous_relief(self) -> None:
        """Helipad is flat, the core has real relief, and roads stay below 9% grade."""
        step = 1.0
        axis = np.arange(-HELIPAD_FLAT_CHECK_RADIUS_M, HELIPAD_FLAT_CHECK_RADIUS_M + step / 2.0, step)
        grid_x, grid_y = np.meshgrid(axis, axis)
        inside = grid_x ** 2 + grid_y ** 2 <= HELIPAD_FLAT_CHECK_RADIUS_M ** 2
        pad_z = self.scene.terrain_height(grid_x[inside], grid_y[inside])

        self.assertTrue(np.all(np.isfinite(pad_z)), "helipad terrain contains non-finite heights")
        max_pad_deviation = float(np.max(np.abs(pad_z)))
        self.assertLess(
            max_pad_deviation,
            HELIPAD_FLAT_TOLERANCE_M,
            f"helipad is not flat: max |z| = {max_pad_deviation:.4f} m within "
            f"{HELIPAD_FLAT_CHECK_RADIUS_M:.0f} m of {HELIPAD_CENTER_XY}",
        )
        self.assertLess(
            abs(self.scene.terrain_height_scalar(*HELIPAD_CENTER_XY)),
            1e-6,
            "helipad centre is not at z = 0",
        )

        # Full core relief: a real mountain should rise well above the valley floor.
        core_xs = np.arange(CORE_BOUNDS_M[0], CORE_BOUNDS_M[1] + 1e-9, 10.0)
        core_ys = np.arange(CORE_BOUNDS_M[2], CORE_BOUNDS_M[3] + 1e-9, 10.0)
        core_z = self._terrain_grid(core_xs, core_ys)
        self.assertTrue(np.all(np.isfinite(core_z)), "core terrain contains non-finite heights")
        core_peak = float(np.max(core_z))
        self.assertGreaterEqual(
            core_peak,
            CORE_MIN_PEAK_M,
            f"core terrain is too flat: max z = {core_peak:.2f} m < {CORE_MIN_PEAK_M:.1f} m",
        )

        # Continuity: adjacent 5 m samples must not show cliffs or discontinuities.
        for y in (-200.0, -100.0, 0.0, 100.0, 200.0):
            xs = np.arange(CORE_BOUNDS_M[0], CORE_BOUNDS_M[1] + 1e-9, 5.0)
            transect_z = self.scene.terrain_height(xs, np.full_like(xs, y))
            self.assertTrue(np.all(np.isfinite(transect_z)), f"transect y={y} is not finite")
            max_delta = float(np.max(np.abs(np.diff(transect_z))))
            self.assertLess(
                max_delta,
                5.0,
                f"terrain is discontinuous along y={y}: adjacent 5 m samples differ by "
                f"{max_delta:.2f} m",
            )
        for x in (-250.0, 0.0, 250.0):
            ys = np.arange(CORE_BOUNDS_M[2], CORE_BOUNDS_M[3] + 1e-9, 5.0)
            transect_z = self.scene.terrain_height(np.full_like(ys, x), ys)
            self.assertTrue(np.all(np.isfinite(transect_z)), f"transect x={x} is not finite")
            max_delta = float(np.max(np.abs(np.diff(transect_z))))
            self.assertLess(
                max_delta,
                5.0,
                f"terrain is discontinuous along x={x}: adjacent 5 m samples differ by "
                f"{max_delta:.2f} m",
            )

        # Longitudinal road grades: |dz| / horizontal ds between centreline samples.
        grades = self._road_grades(self.scene)
        self.assertTrue(grades, "scene contains no sampled roads")
        violations = [(road_id, grade) for road_id, grade in grades if grade >= MAX_ROAD_GRADE]
        detail = ", ".join(f"{road_id}={grade:.4f}" for road_id, grade in sorted(
            violations, key=lambda item: item[1], reverse=True
        ))
        self.assertFalse(
            violations,
            f"{len(violations)} road(s) exceed the {MAX_ROAD_GRADE:.0%} maximum grade: {detail}",
        )

    # ------------------------------------------------------------------
    # 2. Road network scale, biomes and intersections
    # ------------------------------------------------------------------
    def test_road_network_scale_biomes_and_intersections(self) -> None:
        """Network length, biome/material coverage, junctions and UGV corridor."""
        roads = self.scene.roads
        self.assertGreaterEqual(len(roads), 20, "road network has too few sampled links")

        total_length = float(sum(road.length_m for road in roads))
        self.assertGreaterEqual(
            total_length,
            MIN_TOTAL_ROAD_LENGTH_M,
            f"total road length {total_length:.1f} m < {MIN_TOTAL_ROAD_LENGTH_M:.0f} m",
        )

        expected_biomes = {"town", "rural", "forest", "gobi", "desert"}
        road_biomes = {road.spec.zone for road in roads}
        self.assertEqual(
            road_biomes, expected_biomes, f"road network biomes are {sorted(road_biomes)}"
        )

        expected_surfaces = {"asphalt", "rural", "gobi", "desert"}
        surfaces = {road.spec.surface for road in roads}
        self.assertEqual(
            surfaces, expected_surfaces, f"road surfaces are {sorted(surfaces)}"
        )
        for road in roads:
            self.assertIn(road.spec.surface, expected_surfaces)
            self.assertIn(road.spec.zone, expected_biomes)
            self.assertGreater(road.spec.width_m, 0.0)

        # The mathematical biome field must actually produce all five dominants.
        sample_xs = np.arange(CORE_BOUNDS_M[0] + 10.0, CORE_BOUNDS_M[1], 15.0)
        sample_ys = np.arange(CORE_BOUNDS_M[2] + 10.0, CORE_BOUNDS_M[3], 15.0)
        dominant = {
            self.scene.dominant_biome(float(x), float(y))
            for x in sample_xs
            for y in sample_ys
        }
        self.assertEqual(
            dominant, expected_biomes, f"biome field dominant classes are {sorted(dominant)}"
        )

        checkpoint_biomes = {cp["terrain_zone"] for cp in self.gt["checkpoints"]}
        self.assertEqual(
            checkpoint_biomes,
            expected_biomes,
            f"GT checkpoints cover only {sorted(checkpoint_biomes)}",
        )

        # Junction degrees are derived from the road endpoint graph.
        expected_degrees = Counter()
        for spec in self.scene.road_specs:
            expected_degrees[spec.start_node] += 1
            expected_degrees[spec.end_node] += 1

        junctions = self.gt["junctions"]
        reported_degrees = {junction["id"]: int(junction["degree"]) for junction in junctions}
        self.assertEqual(
            reported_degrees,
            dict(expected_degrees),
            "GT junction degrees disagree with the road endpoint graph",
        )

        true_junctions = [junction for junction in junctions if int(junction["degree"]) >= 3]
        self.assertGreaterEqual(
            len(true_junctions),
            MIN_TRUE_JUNCTIONS,
            f"only {len(true_junctions)} true junctions (degree >= 3); "
            f"need >= {MIN_TRUE_JUNCTIONS}",
        )
        self.assertEqual(
            int(self.gt["summary"]["multi_way_intersections"]),
            len(true_junctions),
            "GT summary multi_way_intersections is inconsistent",
        )
        for junction in true_junctions:
            self.assertEqual(
                str(junction["kind"]),
                "4-way" if int(junction["degree"]) >= 4 else "3-way",
            )

        # Continuous, low-grade UGV GPS-denied corridor.
        summary = self.gt["summary"]
        corridor_ids = list(summary["ugv_gps_denied_corridor_ids"])
        self.assertGreaterEqual(len(corridor_ids), 2, "UGV corridor needs multiple links")
        roads_by_id = {road.spec.road_id: road for road in roads}
        for road_id in corridor_ids:
            self.assertIn(road_id, roads_by_id, f"UGV corridor references unknown road {road_id}")

        for previous_id, next_id in zip(corridor_ids[:-1], corridor_ids[1:]):
            previous = roads_by_id[previous_id]
            following = roads_by_id[next_id]
            self.assertEqual(
                previous.spec.end_node,
                following.spec.start_node,
                f"UGV corridor is discontinuous between {previous_id} and {next_id}",
            )

        corridor_length = float(sum(roads_by_id[road_id].length_m for road_id in corridor_ids))
        self.assertGreaterEqual(
            corridor_length,
            MIN_UGV_CORRIDOR_M,
            f"UGV corridor is only {corridor_length:.1f} m; need >= {MIN_UGV_CORRIDOR_M:.0f} m",
        )
        self.assertAlmostEqual(
            float(summary["ugv_gps_denied_corridor_length_m"]),
            corridor_length,
            places=2,
            msg="UGV corridor length in GT summary is inconsistent",
        )
        self.assertAlmostEqual(
            float(summary["total_road_length_m"]),
            total_length,
            places=2,
            msg="total road length in GT summary is inconsistent",
        )
        self.assertEqual(int(summary["road_segments"]), len(roads))

    # ------------------------------------------------------------------
    # 3. Assets, clearance and local model availability
    # ------------------------------------------------------------------
    def test_assets_clearance_and_local_model_existence(self) -> None:
        """Asset density, categories, local model files, road/pad clearance and grounding."""
        assets = self.scene.assets
        self.assertGreaterEqual(
            len(assets), MIN_ASSET_COUNT, f"only {len(assets)} 3D assets placed"
        )

        categories = Counter(asset.category for asset in assets)
        for category in ("building", "vegetation", "vehicle", "other"):
            self.assertGreater(
                categories.get(category, 0), 0, f"asset category {category!r} is not covered"
            )
        self.assertEqual(
            set(categories),
            {"building", "vegetation", "vehicle", "other"},
            f"unexpected asset categories: {sorted(categories)}",
        )

        xs = np.empty(len(assets), dtype=np.float64)
        ys = np.empty(len(assets), dtype=np.float64)
        for index, asset in enumerate(assets):
            self.assertIn(asset.model, MODEL_CATALOG, f"unknown model {asset.model!r}")
            self.assertEqual(asset.uri, f"model://{asset.model}")
            self.assertEqual(asset.category, MODEL_CATALOG[asset.model]["cat"])
            self.assertGreater(asset.radius_m, 0.0)
            self.assertEqual(len(asset.bbox_m), 3)
            self.assertTrue(all(float(value) > 0.0 for value in asset.bbox_m))
            self.assertTrue(
                all(math.isfinite(float(value)) for value in (asset.x, asset.y, asset.z, asset.yaw))
            )

            model_dir = resolve_model_dir(asset.model)
            self.assertIsNotNone(
                model_dir,
                f"model {asset.uri!r} was not found under "
                f"{MODEL_ROOTS[0]} or {MODEL_ROOTS[1]}",
            )
            xs[index] = asset.x
            ys[index] = asset.y

        # No asset may intrude onto a carriageway: 0.8 m minimum edge clearance.
        edge_distance, centre_distance, _road_z = self.scene.distance_to_road(xs, ys)
        self.assertTrue(np.all(np.isfinite(edge_distance)))
        too_close = [
            (asset.name, float(distance))
            for asset, distance in zip(assets, edge_distance)
            if float(distance) < MIN_ROAD_EDGE_CLEARANCE_M
        ]
        detail = ", ".join(f"{name}={distance:.2f} m" for name, distance in too_close[:10])
        self.assertFalse(
            too_close,
            f"{len(too_close)} asset(s) intrude the road surface (< "
            f"{MIN_ROAD_EDGE_CLEARANCE_M} m edge clearance): {detail}",
        )
        self.assertTrue(
            np.all(centre_distance >= edge_distance),
            "distance_to_road returned centre distance < edge distance",
        )

        # Helipad approach/departure envelope must stay obstacle-free.
        pad_distances = np.hypot(xs, ys)
        pad_intrusions = [
            (asset.name, float(distance), float(asset.radius_m))
            for asset, distance in zip(assets, pad_distances)
            if float(distance) - float(asset.radius_m) < HELIPAD_OBSTACLE_RADIUS_M
        ]
        detail = ", ".join(
            f"{name} at {distance:.1f} m (r={radius:.1f})"
            for name, distance, radius in pad_intrusions[:10]
        )
        self.assertFalse(
            pad_intrusions,
            f"{len(pad_intrusions)} asset footprint(s) enter the {HELIPAD_OBSTACLE_RADIUS_M:.0f} m "
            f"helipad keep-out: {detail}",
        )

        # Grounding: z = terrain_height - model sink, within the accepted range.
        terrain_z = self.scene.terrain_height(xs, ys)
        z_offsets = np.asarray([asset.z for asset in assets]) - terrain_z
        low, high = ASSET_Z_OFFSET_RANGE_M
        self.assertGreaterEqual(
            float(np.min(z_offsets)),
            low,
            f"asset sinks too far below terrain: min offset {float(np.min(z_offsets)):.3f} m",
        )
        self.assertLessEqual(
            float(np.max(z_offsets)),
            high,
            f"asset floats above terrain: max offset {float(np.max(z_offsets)):.3f} m",
        )

    # ------------------------------------------------------------------
    # 4. Ground truth and 3.3.2.2 metric compatibility
    # ------------------------------------------------------------------
    def test_ground_truth_and_stage_h0_metrics_compatibility(self) -> None:
        """GT checkpoints/scale references and a passing 3.3.2.2 corridor evaluation."""
        ground_truth = self.gt
        checkpoints = ground_truth["checkpoints"]
        self.assertGreaterEqual(
            len(checkpoints), MIN_GT_CHECKPOINTS, f"only {len(checkpoints)} GT checkpoints"
        )

        by_segment = defaultdict(list)
        for checkpoint in checkpoints:
            self.assertIn("segment_id", checkpoint)
            self.assertIn("xyz", checkpoint)
            self.assertEqual(len(checkpoint["xyz"]), 3)
            self.assertTrue(np.all(np.isfinite(np.asarray(checkpoint["xyz"], dtype=float))))
            self.assertEqual(len(checkpoint["normal"]), 3)

            segment_id = int(checkpoint["segment_id"])
            chainage = float(checkpoint["chainage_m"])
            self.assertEqual(
                segment_id,
                int(chainage // 1000.0),
                f"checkpoint chainage {chainage} does not belong to segment {segment_id}",
            )
            by_segment[segment_id].append(chainage)

        self.assertGreaterEqual(len(by_segment), 2, "checkpoints cover fewer than two segments")
        complete_segments = [
            segment_id
            for segment_id, chainages in by_segment.items()
            if len(chainages) >= 10
            and min(chainages) >= segment_id * 1000.0
            and max(chainages) < (segment_id + 1) * 1000.0
        ]
        self.assertGreaterEqual(
            len(complete_segments),
            2,
            f"only {len(complete_segments)} complete 1000 m checkpoint segment(s)",
        )
        chainage_span = float(
            max(checkpoint["chainage_m"] for checkpoint in checkpoints)
            - min(checkpoint["chainage_m"] for checkpoint in checkpoints)
        )
        self.assertGreaterEqual(
            chainage_span, 2000.0, f"checkpoint chainage only spans {chainage_span:.1f} m"
        )

        scale_references = ground_truth["scale_references"]
        self.assertGreaterEqual(
            len(scale_references),
            MIN_GT_SCALE_REFERENCES,
            f"only {len(scale_references)} scale references",
        )
        self.assertEqual(
            len({reference["id"] for reference in scale_references}),
            len(scale_references),
            "duplicate scale reference ids",
        )
        for reference in scale_references:
            true_distance = float(reference["true_distance_m"])
            self.assertTrue(math.isfinite(true_distance) and true_distance > 0.0)
            has_pair = "p0_xy" in reference and "p1_xy" in reference
            has_centre = "center_xy" in reference
            self.assertTrue(
                has_pair or has_centre,
                f"scale reference {reference['id']} lacks endpoints",
            )

        # Ideal point cloud on the road surface, then the independent oracle.
        cloud = self._ideal_road_surface_cloud(self.scene)
        self.assertGreater(cloud.shape[0], 0, "failed to synthesise a road-surface point cloud")
        self.assertTrue(np.all(np.isfinite(cloud)))

        result = stage_h0_metrics.evaluate_corridor_pointcloud_accuracy(
            cloud,
            {"roads": ground_truth["roads"], "checkpoints": checkpoints},
            segment_length_m=1000.0,
            corridor_half_width_m=10.0,
            checkpoints_per_segment=10,
            search_radius_m=1.5,
        )

        self.assertEqual(
            int(result["checkpoint_count"]),
            len(checkpoints),
            "metric did not evaluate every GT checkpoint",
        )
        self.assertEqual(
            int(result["matched_checkpoints"]),
            len(checkpoints),
            "some GT checkpoints had no map support",
        )
        self.assertTrue(
            result["pass_3_3_2_2"],
            "3.3.2.2 evaluation failed: "
            f"frac<0.3m={result['frac_lt_0p3m']:.3f}, "
            f"frac<0.5m={result['frac_lt_0p5m']:.3f}, "
            f"max_segment_rmse={result['max_segment_rmse_m']:.4f} m",
        )
        self.assertGreaterEqual(float(result["frac_lt_0p3m"]), 0.70)
        self.assertGreaterEqual(float(result["frac_lt_0p5m"]), 0.95)
        self.assertLess(float(result["overall_rmse_m"]), CORRIDOR_MAX_RMSE_M)

        segment_rmse = {
            int(segment_id): float(value)
            for segment_id, value in result["segment_rmse_m"].items()
        }
        self.assertTrue(segment_rmse, "metric returned no per-segment RMSE values")
        self.assertTrue(
            set(by_segment).issubset(segment_rmse.keys()),
            "metric did not report RMSE for every checkpoint segment",
        )
        worst_segment, worst_rmse = max(segment_rmse.items(), key=lambda item: item[1])
        self.assertLess(
            worst_rmse,
            CORRIDOR_MAX_RMSE_M,
            f"segment {worst_segment} RMSE {worst_rmse:.4f} m exceeds "
            f"{CORRIDOR_MAX_RMSE_M:.2f} m",
        )

    # ------------------------------------------------------------------
    # 5. Terrain-following survey routes
    # ------------------------------------------------------------------
    def test_survey_routes_terrain_following(self) -> None:
        """Full and quick routes fly 105 m AGL, climb the NE forest and cruise >= 10 m/s."""
        self._assert_waypoints_follow_terrain(self.full_route, "full route")
        self._assert_waypoints_follow_terrain(self.quick_route, "quick route")

        full = self.full_route
        quick = self.quick_route
        self.assertEqual(full["coordinate_frame"], "MAVROS_LOCAL_ENU")
        self.assertEqual(full["world"], self.world_label)
        self.assertEqual(full["ground_truth"], self.gt_path_label)
        self.assertGreater(float(full["total_horizontal_length_m"]), 2500.0)
        self.assertGreater(float(quick["total_horizontal_length_m"]), 1200.0)
        self.assertGreater(
            float(full["total_horizontal_length_m"]),
            float(quick["total_horizontal_length_m"]),
            "full survey route should be longer than the quick perimeter loop",
        )

        # Every leg must be physically reachable at the stated cruise speed.
        for route, label in ((full, "full route"), (quick, "quick route")):
            self.assertGreater(float(route["estimated_duration_s"]), 0.0)
            waypoints = route["waypoints"]
            for first, second in zip(waypoints[:-1], waypoints[1:]):
                leg = math.hypot(
                    float(second["x_m"]) - float(first["x_m"]),
                    float(second["y_m"]) - float(first["y_m"]),
                )
                self.assertLess(
                    leg,
                    120.0,
                    f"{label}: waypoint spacing {leg:.1f} m is too coarse for terrain following",
                )

    # ------------------------------------------------------------------
    # 6. Generated artefacts (only when present)
    # ------------------------------------------------------------------
    def test_generated_artifacts_if_present(self) -> None:
        """Validate generated world/model XML, referenced assets and GT JSON when available."""
        world_exists = WORLD_PATH.is_file()
        model_sdf_exists = MODEL_SDF_PATH.is_file()
        gt_json_path = self._find_gt_json()

        if not (world_exists or model_sdf_exists or gt_json_path is not None):
            self.skipTest(
                "generated artefacts are absent: "
                f"{WORLD_PATH}, {MODEL_SDF_PATH}, western_valley_gt.json"
            )

        if world_exists:
            world_root = self._parse_xml(WORLD_PATH)
            self.assertTrue(
                any(_local_tag(element) == "world" for element in world_root.iter()),
                f"{WORLD_PATH} does not contain an SDF <world> element",
            )
            self._assert_xml_assets_exist(world_root, WORLD_PATH, "world")

        if model_sdf_exists:
            model_root = self._parse_xml(MODEL_SDF_PATH)
            self.assertTrue(
                any(_local_tag(element) == "model" for element in model_root.iter()),
                f"{MODEL_SDF_PATH} does not contain an SDF <model> element",
            )
            self._assert_xml_assets_exist(model_root, MODEL_SDF_PATH, "environment model")

        if gt_json_path is not None:
            try:
                ground_truth = json.loads(gt_json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                self.fail(f"{gt_json_path} is not valid JSON: {exc}")

            self.assertIsInstance(ground_truth, dict, f"{gt_json_path} root must be an object")
            self.assertEqual(ground_truth.get("world_name"), WORLD_NAME)
            self.assertIn("schema_version", ground_truth)
            self.assertIn("coordinate_frame", ground_truth)

            for key in ("roads", "checkpoints", "junctions", "scale_references"):
                self.assertIsInstance(ground_truth.get(key), list, f"missing GT list {key!r}")
                self.assertGreater(len(ground_truth[key]), 0, f"empty GT list {key!r}")

            self.assertGreaterEqual(
                len(ground_truth["checkpoints"]),
                MIN_GT_CHECKPOINTS,
                f"{gt_json_path} has too few checkpoints",
            )
            self.assertGreaterEqual(
                len(ground_truth["scale_references"]),
                MIN_GT_SCALE_REFERENCES,
                f"{gt_json_path} has too few scale references",
            )
            for checkpoint in ground_truth["checkpoints"]:
                xyz = np.asarray(checkpoint["xyz"], dtype=float).reshape(-1)
                self.assertEqual(xyz.size, 3)
                self.assertTrue(np.all(np.isfinite(xyz)))
            for road in ground_truth["roads"]:
                self.assertIn("id", road)
                self.assertIn("points", road)
                self.assertGreaterEqual(len(road["points"]), 2)
                self.assertGreater(float(road.get("width_m", 0.0)), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)