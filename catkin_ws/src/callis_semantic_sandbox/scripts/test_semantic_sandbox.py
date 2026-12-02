#!/usr/bin/env python3
"""Unit tests for the pure NumPy/Pillow semantic sandbox query module."""

import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sandbox_query import SemanticSandbox


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _grid(x0, y0, nx, ny, step, z, label):
    xs = x0 + np.arange(nx, dtype=np.float64) * step
    ys = y0 + np.arange(ny, dtype=np.float64) * step
    gx, gy = np.meshgrid(xs, ys)
    xyz = np.column_stack(
        (gx.ravel(), gy.ravel(), np.full(gx.size, float(z), dtype=np.float64))
    )
    labels = np.full(gx.size, int(label), dtype=np.uint8)
    return xyz, labels


def make_scene():
    """A small synthetic city with an exact, easy-to-count composition."""
    parts = []
    parts.append(_grid(-5.0 + 0.12, -5.0 + 0.12, 21, 21, 0.5, 0.0, 6))  # terrain
    parts.append(_grid(-1.0, -1.0, 5, 5, 0.5, 0.0, 1))  # road
    parts.append(_grid(5.0, -5.0, 3, 3, 0.2, 8.0, 2))  # building (z 8.0..8.4)
    parts.append(_grid(0.0, 2.0, 5, 5, 0.2, 0.5, 7))  # vehicle, next to road
    parts.append(_grid(6.0, 6.0, 4, 4, 0.2, 0.6, 8))  # other, far from road
    unknown_xyz = np.column_stack(
        (
            -6.0 + np.arange(6, dtype=np.float64) * 0.2,
            np.full(6, -6.0),
            np.full(6, 1.2),
        )
    )
    parts.append((unknown_xyz, np.zeros(6, dtype=np.uint8)))
    xyz = np.concatenate([p[0] for p in parts], axis=0)
    labels = np.concatenate([p[1] for p in parts], axis=0)
    # Keep the building at a steadily increasing height (8.0 .. 8.4).
    building = labels == 2
    xyz[building, 2] = 8.0 + np.arange(int(np.count_nonzero(building))) * 0.05
    return xyz, labels


def make_large_scene(n=300, step=0.11):
    gx, gy = np.meshgrid(
        np.arange(n, dtype=np.float64), np.arange(n, dtype=np.float64), indexing="ij"
    )
    x = (gx.ravel() - n / 2.0) * step
    y = (gy.ravel() - n / 2.0) * step
    z = (np.arange(n * n, dtype=np.float64) % 9) * 0.03
    xyz = np.column_stack((x, y, z))
    labels = np.full(n * n, 6, dtype=np.uint8)
    index = np.arange(n * n)
    labels[index % 4 == 0] = 1
    labels[index % 17 == 0] = 7
    labels[index % 23 == 0] = 8
    labels[index % 41 == 0] = 0
    return xyz, labels


class EmptyCloudTest(unittest.TestCase):
    def setUp(self):
        self.sandbox = SemanticSandbox(
            np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.uint8)
        )

    def test_stats_are_safe(self):
        stats = self.sandbox.query_semantic_stats(0.0, 0.0, 20.0)
        self.assertEqual(stats["center_xy"], [0.0, 0.0])
        self.assertEqual(stats["radius_m"], 20.0)
        self.assertEqual(stats["total_voxels"], 0)
        self.assertEqual(stats["known_voxels"], 0)
        self.assertEqual(stats["unknown_voxels"], 0)
        self.assertEqual(stats["known_pct"], 0.0)
        self.assertEqual(stats["class_counts"], {})
        self.assertEqual(stats["class_pcts"], {})
        self.assertIsNone(stats["building_z_max_m"])
        self.assertEqual(stats["low_obstacles"], [])
        for name in ("ground", "facade", "roof"):
            layer = stats["layers"][name]
            self.assertEqual(layer["total"], 0)
            self.assertEqual(layer["known"], 0)
            self.assertEqual(layer["unknown"], 0)
            self.assertEqual(layer["known_pct"], 0.0)

    def test_view_and_hotspots_are_safe(self):
        png, stats = self.sandbox.query_3d_view(0.0, 0.0, 10.0)
        self.assertEqual(png[:8], PNG_SIGNATURE)
        self.assertGreater(len(png), 100)
        self.assertEqual(stats["total_voxels"], 0)
        self.assertEqual(self.sandbox.find_semantic_hotspots([1, 2]), [])


class StatsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xyz, cls.labels = make_scene()
        cls.sandbox = SemanticSandbox(cls.xyz, cls.labels, voxel_m=0.10)

    def test_exact_global_statistics(self):
        stats = self.sandbox.query_semantic_stats(0.0, 0.0, 20.0)
        self.assertEqual(stats["total_voxels"], 522)
        self.assertEqual(stats["known_voxels"], 516)
        self.assertEqual(stats["unknown_voxels"], 6)
        self.assertAlmostEqual(stats["known_pct"], 516.0 / 522.0 * 100.0, places=9)
        self.assertEqual(
            stats["class_counts"],
            {
                "Unknown": 6,
                "Road": 25,
                "Building": 9,
                "Terrain": 441,
                "Vehicle": 25,
                "Other": 16,
            },
        )
        for name, count in stats["class_counts"].items():
            self.assertAlmostEqual(
                stats["class_pcts"][name], count / 522.0 * 100.0, places=9
            )

    def test_layers_and_building_height(self):
        stats = self.sandbox.query_semantic_stats(0.0, 0.0, 20.0)
        ground = stats["layers"]["ground"]
        facade = stats["layers"]["facade"]
        roof = stats["layers"]["roof"]
        self.assertEqual(ground["total"], 513)
        self.assertEqual(ground["known"], 507)
        self.assertEqual(ground["unknown"], 6)
        self.assertEqual(facade["total"], 0)
        self.assertEqual(roof["total"], 9)
        self.assertEqual(roof["known"], 9)
        self.assertAlmostEqual(roof["known_pct"], 100.0, places=9)
        self.assertAlmostEqual(stats["building_z_max_m"], 8.4, places=9)

    def test_low_obstacles_and_near_road(self):
        stats = self.sandbox.query_semantic_stats(0.0, 0.0, 20.0)
        obstacles = stats["low_obstacles"]
        self.assertEqual(len(obstacles), 2)

        vehicle = obstacles[0]
        self.assertEqual(vehicle["class_name"], "Vehicle")
        self.assertEqual(vehicle["voxel_count"], 25)
        self.assertTrue(vehicle["near_road"])
        np.testing.assert_allclose(vehicle["centroid_xyz"], [0.4, 2.4, 0.5], atol=1e-9)
        np.testing.assert_allclose(vehicle["size_xyz"], [0.8, 0.8, 0.0], atol=1e-9)

        other = obstacles[1]
        self.assertEqual(other["class_name"], "Other")
        self.assertEqual(other["voxel_count"], 16)
        self.assertFalse(other["near_road"])

    def test_other_cluster_away_from_road(self):
        stats = self.sandbox.query_semantic_stats(6.0, 6.0, 2.0)
        self.assertEqual(len(stats["low_obstacles"]), 1)
        self.assertEqual(stats["low_obstacles"][0]["class_name"], "Other")
        self.assertFalse(stats["low_obstacles"][0]["near_road"])

    def test_z_range_and_radius_filters(self):
        stats = self.sandbox.query_semantic_stats(
            0.0, 0.0, 20.0, z_min=7.0, z_max=9.0
        )
        self.assertEqual(stats["total_voxels"], 9)
        self.assertEqual(stats["class_counts"], {"Building": 9})
        self.assertEqual(stats["layers"]["ground"]["total"], 0)
        self.assertEqual(stats["layers"]["roof"]["total"], 9)
        self.assertAlmostEqual(stats["building_z_max_m"], 8.4, places=9)
        self.assertEqual(stats["low_obstacles"], [])

        local = self.sandbox.query_semantic_stats(0.0, 0.0, 1.5)
        self.assertGreater(local["total_voxels"], 0)
        self.assertEqual(local["class_counts"].get("Road"), 25)
        self.assertNotIn("Vehicle", local["class_counts"])
        self.assertNotIn("Other", local["class_counts"])


class HotspotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parts = [
            _grid(0.0, 0.0, 4, 4, 0.5, 0.5, 7),  # 16 vehicle
            _grid(10.0, 0.0, 3, 3, 0.5, 5.0, 7),  # 9 vehicle, elevated
            _grid(20.0, 0.0, 2, 2, 0.5, 0.5, 2),  # 4 building
            _grid(30.0, 0.0, 4, 4, 0.5, 2.0, 7),  # mixed cluster, 10 veh + 6 other
        ]
        cls.xyz = np.concatenate([p[0] for p in parts], axis=0)
        labels = np.concatenate([p[1] for p in parts], axis=0)
        # Re-label the last 6 voxels of the mixed 4x4 grid as Other (8).
        labels[-6:] = 8
        cls.labels = labels
        cls.sandbox = SemanticSandbox(cls.xyz, cls.labels, voxel_m=0.10)

    def test_clusters_are_sorted_and_described(self):
        hotspots = self.sandbox.find_semantic_hotspots(
            [7], max_clusters=8, min_voxels=8, cell_m=2.0
        )
        # The mixed cluster (z=2) contributes its 10 Vehicle voxels here.
        self.assertEqual([h["voxel_count"] for h in hotspots], [16, 10, 9])
        first = hotspots[0]
        self.assertEqual(first["dominant_class_id"], 7)
        self.assertEqual(first["dominant_class_name"], "Vehicle")
        np.testing.assert_allclose(first["centroid_xyz"], [0.75, 0.75, 0.5], atol=1e-9)
        np.testing.assert_allclose(first["bbox_xy"], [0.0, 0.0, 1.5, 1.5], atol=1e-9)

    def test_z_range_selects_elevated_cluster(self):
        low = self.sandbox.find_semantic_hotspots(
            [7], min_voxels=8, z_max=1.0, cell_m=2.0
        )
        high = self.sandbox.find_semantic_hotspots(
            [7], min_voxels=8, z_min=4.0, cell_m=2.0
        )
        self.assertEqual([h["voxel_count"] for h in low], [16])
        self.assertEqual([h["voxel_count"] for h in high], [9])

    def test_dominant_class_in_mixed_cluster(self):
        hotspots = self.sandbox.find_semantic_hotspots(
            [7, 8], min_voxels=8, z_min=1.5, z_max=2.5, cell_m=2.0
        )
        self.assertEqual(len(hotspots), 1)
        self.assertEqual(hotspots[0]["voxel_count"], 16)
        self.assertEqual(hotspots[0]["dominant_class_id"], 7)
        self.assertEqual(hotspots[0]["dominant_class_name"], "Vehicle")

    def test_eight_neighbour_connectivity(self):
        xyz = np.array(
            [[0.0, 0.0, 0.5], [2.1, 2.1, 0.5], [10.0, 10.0, 0.5]],
            dtype=np.float64,
        )
        labels = np.full(3, 7, dtype=np.uint8)
        sandbox = SemanticSandbox(xyz, labels, voxel_m=0.10)
        hotspots = sandbox.find_semantic_hotspots(
            [7], min_voxels=2, cell_m=2.0
        )
        self.assertEqual(len(hotspots), 1)
        self.assertEqual(hotspots[0]["voxel_count"], 2)
        np.testing.assert_allclose(
            hotspots[0]["bbox_xy"], [0.0, 0.0, 2.1, 2.1], atol=1e-9
        )

    def test_min_voxels_and_max_clusters(self):
        self.assertEqual(
            self.sandbox.find_semantic_hotspots([7], min_voxels=17, cell_m=2.0), []
        )
        hotspots = self.sandbox.find_semantic_hotspots(
            [7], max_clusters=1, min_voxels=8, cell_m=2.0
        )
        self.assertEqual(len(hotspots), 1)
        self.assertEqual(hotspots[0]["voxel_count"], 16)
        self.assertEqual(
            self.sandbox.find_semantic_hotspots([], min_voxels=1), []
        )


class RenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xyz, cls.labels = make_scene()
        cls.sandbox = SemanticSandbox(
            cls.xyz, cls.labels, voxel_m=0.10, uav_xyz=[0.0, 0.0, 1.0]
        )

    def test_three_views_return_png_quickly(self):
        for view in ("oblique", "topdown", "slice"):
            started = time.perf_counter()
            png, stats = self.sandbox.query_3d_view(
                0.0, 0.0, 22.0, view=view, z_band="all", size_px=512
            )
            elapsed = time.perf_counter() - started
            self.assertEqual(png[:8], PNG_SIGNATURE, msg=view)
            self.assertGreater(len(png), 1000, msg=view)
            self.assertEqual(stats["total_voxels"], 522, msg=view)
            self.assertLess(elapsed, 1.0, msg="%s rendered in %.3fs" % (view, elapsed))

    def test_all_z_bands_render(self):
        for z_band in ("all", "ground", "facade", "roof"):
            png, stats = self.sandbox.query_3d_view(
                0.0, 0.0, 22.0, view="oblique", z_band=z_band, size_px=384
            )
            self.assertEqual(png[:8], PNG_SIGNATURE, msg=z_band)
            self.assertGreater(len(png), 500, msg=z_band)
            self.assertEqual(stats["total_voxels"], 522)

    def test_large_cloud_sampling_is_deterministic_and_fast(self):
        xyz, labels = make_large_scene()
        sandbox = SemanticSandbox(xyz, labels, voxel_m=0.10)
        self.assertGreater(sandbox.xyz.shape[0], 60000)

        started = time.perf_counter()
        png, stats = sandbox.query_3d_view(
            0.0, 0.0, 30.0, view="oblique", z_band="all", size_px=512
        )
        elapsed = time.perf_counter() - started
        self.assertEqual(png[:8], PNG_SIGNATURE)
        self.assertGreater(len(png), 1000)
        self.assertGreater(stats["total_voxels"], 60000)
        self.assertLess(elapsed, 1.0, msg="large render took %.3fs" % elapsed)

        png_again, _ = sandbox.query_3d_view(
            0.0, 0.0, 30.0, view="oblique", z_band="all", size_px=512
        )
        self.assertEqual(png, png_again)

    def test_unknown_only_and_no_uav(self):
        xyz = np.array([[0.0, 0.0, 1.0], [0.5, 0.5, 1.0]], dtype=np.float64)
        labels = np.zeros(2, dtype=np.uint8)
        sandbox = SemanticSandbox(xyz, labels)
        png, stats = sandbox.query_3d_view(0.0, 0.0, 5.0, size_px=128)
        self.assertEqual(png[:8], PNG_SIGNATURE)
        self.assertEqual(stats["unknown_voxels"], 2)
        self.assertEqual(stats["known_pct"], 0.0)


class ValidationTest(unittest.TestCase):
    def setUp(self):
        self.xyz = np.zeros((2, 3), dtype=np.float64)
        self.labels = np.zeros(2, dtype=np.uint8)

    def test_bad_xyz_and_labels(self):
        with self.assertRaises(ValueError):
            SemanticSandbox(np.zeros(3), self.labels)
        with self.assertRaises(ValueError):
            SemanticSandbox(np.zeros((2, 2)), self.labels)
        with self.assertRaises(ValueError):
            SemanticSandbox(self.xyz, np.zeros(3, dtype=np.uint8))
        with self.assertRaises(TypeError):
            SemanticSandbox(self.xyz, np.zeros(2, dtype=np.int64))
        with self.assertRaises(ValueError):
            SemanticSandbox(np.array([[0.0, 0.0, np.nan]]), np.zeros(1, np.uint8))

    def test_bad_options(self):
        with self.assertRaises(ValueError):
            SemanticSandbox(self.xyz, self.labels, voxel_m=0.0)
        with self.assertRaises(ValueError):
            SemanticSandbox(
                self.xyz, self.labels, palette_256x3=np.zeros((16, 3), dtype=np.uint8)
            )
        with self.assertRaises(ValueError):
            SemanticSandbox(self.xyz, self.labels, uav_xyz=[1.0, 2.0])

    def test_bad_query_arguments(self):
        sandbox = SemanticSandbox(self.xyz, self.labels)
        with self.assertRaises(ValueError):
            sandbox.query_semantic_stats(0.0, 0.0, -1.0)
        with self.assertRaises(ValueError):
            sandbox.query_semantic_stats(0.0, 0.0, 5.0, z_min=2.0, z_max=1.0)
        with self.assertRaises(ValueError):
            sandbox.query_3d_view(0.0, 0.0, 5.0, view="isometric")
        with self.assertRaises(ValueError):
            sandbox.query_3d_view(0.0, 0.0, 5.0, z_band="sky")
        with self.assertRaises(ValueError):
            sandbox.query_3d_view(0.0, 0.0, 5.0, size_px=32)
        with self.assertRaises(ValueError):
            sandbox.find_semantic_hotspots([1], cell_m=0.0)
        with self.assertRaises(ValueError):
            sandbox.find_semantic_hotspots([300])

    def test_palette_and_class_name_overrides(self):
        xyz = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64)
        labels = np.array([1, 7], dtype=np.uint8)
        palette = np.zeros((256, 3), dtype=np.uint8)
        palette[1] = (10, 20, 30)
        palette[7] = (40, 50, 60)
        sandbox = SemanticSandbox(
            xyz,
            labels,
            palette_256x3=palette,
            class_names={0: "Background", 1: "Street", 7: "Car"},
        )
        stats = sandbox.query_semantic_stats(0.0, 0.0, 5.0)
        self.assertEqual(stats["class_counts"], {"Street": 1, "Car": 1})
        self.assertEqual(tuple(int(v) for v in sandbox.palette[1]), (10, 20, 30))

    def test_roof_and_facade_views_omit_low_obstacle_overlays(self):
        xyz, labels = make_scene()
        sandbox = SemanticSandbox(xyz, labels, voxel_m=0.10)
        called_bands = []
        orig_draw = sandbox._draw_obstacles

        def spy_draw(*args, **kwargs):
            called_bands.append(True)
            return orig_draw(*args, **kwargs)

        sandbox._draw_obstacles = spy_draw
        for band, expect_called in (("all", True), ("ground", True), ("facade", False), ("roof", False)):
            called_bands.clear()
            png, _ = sandbox.query_3d_view(0.0, 0.0, 20.0, view="oblique", z_band=band, size_px=128)
            self.assertEqual(png[:8], PNG_SIGNATURE)
            self.assertEqual(bool(called_bands), expect_called, msg="z_band=%s" % band)


if __name__ == "__main__":
    unittest.main(verbosity=2)