#!/usr/bin/env python3
"""Unit tests for callis_satellite_roads (schema, imagery, visual baseline, graph_builder, quality_check)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from callis_satellite_roads.extractors import VisualRoadBaselineExtractor
from callis_satellite_roads.graph_builder import build_road_graph
from callis_satellite_roads.imagery import (
    build_topdown_camera_geotransform,
    load_satellite_image,
    resample_to_gsd,
    save_satellite_image,
)
from callis_satellite_roads.quality_check import evaluate_road_extraction, load_world_roads
from callis_satellite_roads.schema import ExtractionResult, GeoTransform, RoadGraph


class TestSatelliteRoads(unittest.TestCase):
    def test_geotransform_roundtrip(self) -> None:
        geo = build_topdown_camera_geotransform(36.0, 0.0, 450.0, 0.5, 512, 512)
        uv = np.array([[0.0, 0.0], [255.5, 255.5], [511.0, 511.0]])
        xy = geo.pixels_to_world_array(uv)
        uv_back = geo.world_to_pixels_array(xy)
        np.testing.assert_allclose(uv, uv_back, atol=1e-6)
        self.assertAlmostEqual(xy[1, 0], 36.0, places=4)
        self.assertAlmostEqual(xy[1, 1], 0.0, places=4)

    def test_imagery_save_load_resample(self) -> None:
        geo = GeoTransform(-50.0, 50.0, 0.5, 0.5, 200, 200)
        rgb = np.full((200, 200, 3), 80, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sat.png"
            img_p, geo_p = save_satellite_image(rgb, geo, p, {"unit": "test"})
            rgb2, geo2, meta = load_satellite_image(img_p, geo_p)
            self.assertEqual(rgb2.shape, rgb.shape)
            self.assertEqual(geo2, geo)
            self.assertEqual(meta["metadata"]["unit"], "test")
            res, geo_res = resample_to_gsd(rgb2, geo2, 1.0)
            self.assertEqual(res.shape[:2], (100, 100))
            self.assertAlmostEqual(geo_res.pixel_size_x_m, 1.0, places=5)

    def test_native_topology_graph_builder(self) -> None:
        geo = GeoTransform(0.0, 100.0, 1.0, 1.0, 100, 100)
        mask = np.zeros((100, 100), dtype=bool)
        mask[46:54, 10:90] = True
        mask[10:90, 46:54] = True
        prob = mask.astype(np.float32) * 0.9
        raw_nodes = np.array([[10, 50], [50, 50], [90, 50], [50, 10], [50, 90]], dtype=float)
        raw_edges = np.array([[0, 1], [1, 2], [3, 1], [1, 4]], dtype=np.int32)
        res = ExtractionResult("sam_road", prob, mask, None, raw_nodes, raw_edges, {})
        graph = build_road_graph(res, geo, min_component_length_m=10.0)
        self.assertEqual(len(graph.nodes), 5)
        self.assertEqual(len(graph.edges), 4)
        self.assertGreater(graph.total_length_m, 150.0)
        kinds = sorted(n.kind for n in graph.nodes)
        self.assertEqual(kinds.count("junction"), 1)
        self.assertEqual(kinds.count("endpoint"), 4)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "g.json"
            graph.save_json(out)
            reloaded = RoadGraph.load_json(out)
            self.assertEqual(len(reloaded.edges), len(graph.edges))

    def test_visual_baseline_and_quality_check(self) -> None:
        geo = GeoTransform(-60.0, 60.0, 1.0, 1.0, 120, 120)
        rgb = np.full((120, 120, 3), [20, 90, 30], dtype=np.uint8)  # green grass
        rgb[56:64, 10:110] = [65, 65, 65]  # dark gray asphalt road
        res = VisualRoadBaselineExtractor().extract(rgb, geo)
        graph = build_road_graph(res, geo, min_component_length_m=15.0)
        self.assertGreater(res.road_mask.sum(), 500)
        self.assertGreater(graph.total_length_m, 70.0)

        world_xml = (
            "<sdf version='1.6'><world name='t'>"
            "<road name='r1'><width>8.0</width>"
            "<point>-50 0 0</point><point>50 0 0</point>"
            "</road></world></sdf>"
        )
        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "t.world"
            wp.write_text(world_xml, encoding="utf-8")
            roads = load_world_roads(wp)
            self.assertEqual(len(roads), 1)
            qc = evaluate_road_extraction(res, graph, wp, geo)
            self.assertGreater(qc["road_iou"], 0.7)
            self.assertLess(qc["pred_to_gt_mean_m"], 1.5)


if __name__ == "__main__":
    unittest.main()
