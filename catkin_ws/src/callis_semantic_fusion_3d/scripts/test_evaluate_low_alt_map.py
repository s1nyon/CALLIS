#!/usr/bin/env python3
"""Unit and end-to-end tests for evaluate_low_alt_map.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import evaluate_low_alt_map as evaluator  # noqa: E402


def _road_points(layers):
    """A 1 m x 1 m patch with dense cells so local-thickness bins are active."""
    x, y = np.meshgrid(
        np.linspace(0.05, 0.95, 4, dtype=np.float64),
        np.linspace(0.05, 0.95, 4, dtype=np.float64),
    )
    base = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    if layers == 1:
        return base
    ghost = base.copy()
    ghost[:, 2] = 0.35
    return np.vstack((base, ghost))


def _wall_points(normal_offset=0.0, noisy=True, seed=7):
    """A dense vertical wall patch inside one 1 m x 1 m x 1 m cell."""
    rng = np.random.default_rng(seed)
    y, z = np.meshgrid(
        np.linspace(0.10, 0.90, 5, dtype=np.float64),
        np.linspace(1.10, 1.90, 4, dtype=np.float64),
    )
    # Keep both the base wall and an optional ghost plane inside x-cell [0, 1).
    x = np.full(y.size, 0.50 + normal_offset, dtype=np.float64)
    if noisy:
        x = x + rng.normal(0.0, 0.004, x.size)
    return np.column_stack((x, y.ravel(), z.ravel()))


class MapLoaderTest(unittest.TestCase):
    def test_loads_label_alias_and_optional_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "map.npz"
            np.savez(
                path,
                xyz=np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]),
                label=np.array([1, 2], dtype=np.uint8),
                confidence=np.array([0.8, 0.9]),
                observation_counts=np.array([3, 4]),
                point_counts=np.array([30, 40]),
                voxel_m=np.array([0.05]),
            )
            loaded = evaluator.load_semantic_map_npz(path)

        self.assertEqual(loaded["label_key"], "label")
        np.testing.assert_allclose(loaded["xyz"][1], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(loaded["labels"], [1, 2])
        np.testing.assert_allclose(loaded["confidence"], [0.8, 0.9])
        np.testing.assert_allclose(loaded["observation_counts"], [3, 4])
        np.testing.assert_allclose(loaded["point_counts"], [30, 40])
        self.assertAlmostEqual(loaded["voxel_m"], 0.05)

    def test_empty_map_npz_is_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.npz"
            np.savez(
                path,
                xyz=np.empty((0, 3), dtype=np.float64),
                labels=np.empty((0,), dtype=np.uint8),
            )
            loaded = evaluator.load_semantic_map_npz(path)

        self.assertEqual(loaded["xyz"].shape, (0, 3))
        self.assertEqual(loaded["labels"].size, 0)
        self.assertAlmostEqual(loaded["voxel_m"], evaluator.DEFAULT_VOXEL_M)


class HeightCoverageTest(unittest.TestCase):
    def test_three_layers_and_boundaries(self):
        xyz = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 2.5],
                [0.2, 0.0, 2.5001],
                [0.3, 0.0, 6.9],
                [0.4, 0.0, 6.9001],
                [0.5, 0.0, 10.0],
            ],
            dtype=np.float64,
        )
        labels = np.array([1, 1, 2, 2, 3, 0], dtype=np.int64)
        coverage = evaluator.compute_height_stratified_coverage(xyz, labels)

        self.assertEqual(coverage["overall"]["voxel_count"], 6)
        self.assertEqual(coverage["overall"]["labeled_voxels"], 5)
        self.assertEqual(coverage["overall"]["unknown_voxels"], 1)
        self.assertAlmostEqual(coverage["overall"]["labeled_pct"], 100.0 * 5 / 6)

        ground = coverage["ground_le_2p5m"]
        facade = coverage["facade_2p5_to_6p9m"]
        roof = coverage["roof_gt_6p9m"]
        self.assertEqual(ground["voxel_count"], 2)
        self.assertEqual(facade["voxel_count"], 2)
        self.assertEqual(roof["voxel_count"], 2)
        self.assertEqual(ground["class_counts"][1], 2)
        self.assertEqual(facade["class_counts"][2], 2)
        self.assertEqual(roof["class_counts"][0], 1)
        self.assertEqual(roof["class_counts"][3], 1)
        self.assertAlmostEqual(ground["labeled_pct"], 100.0)
        self.assertAlmostEqual(roof["labeled_pct"], 50.0)
        self.assertAlmostEqual(roof["unknown_pct"], 50.0)


class GeometryQualityTest(unittest.TestCase):
    def test_double_layer_road_has_more_thickness_than_flat_road(self):
        flat = _road_points(1)
        ghost = _road_points(2)
        flat_metrics = evaluator.compute_geometry_quality(
            flat, np.ones(flat.shape[0], dtype=np.int64)
        )
        ghost_metrics = evaluator.compute_geometry_quality(
            ghost, np.ones(ghost.shape[0], dtype=np.int64)
        )

        self.assertEqual(flat_metrics["road_local_cells_evaluated"], 1)
        self.assertEqual(ghost_metrics["road_local_cells_evaluated"], 1)
        self.assertAlmostEqual(flat_metrics["road_local_thickness_p95_m"], 0.0, places=6)
        self.assertGreater(ghost_metrics["road_z_std_m"], 0.1)
        self.assertGreater(ghost_metrics["road_z_span_p95_p05_m"], 0.3)
        self.assertGreater(
            ghost_metrics["road_local_thickness_p95_m"],
            flat_metrics["road_local_thickness_p95_m"] + 0.2,
        )

    def test_building_wall_thickness_detection(self):
        thin = _wall_points(normal_offset=0.0)
        thick = np.vstack((_wall_points(0.0, seed=11), _wall_points(0.35, seed=12)))
        thin_metrics = evaluator.compute_geometry_quality(
            thin, np.full(thin.shape[0], 2, dtype=np.int64)
        )
        thick_metrics = evaluator.compute_geometry_quality(
            thick, np.full(thick.shape[0], 2, dtype=np.int64)
        )

        self.assertEqual(thin_metrics["facade_cells_evaluated"], 1)
        self.assertEqual(thick_metrics["facade_cells_evaluated"], 1)
        self.assertLess(thin_metrics["facade_thickness_p95_m"], 0.05)
        self.assertGreater(thick_metrics["facade_thickness_p95_m"], 0.10)
        self.assertGreater(
            thick_metrics["facade_thickness_p95_m"],
            thin_metrics["facade_thickness_p95_m"],
        )


class FusionLogTest(unittest.TestCase):
    def test_parses_counters_and_reassemble_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "fusion.log"
            log_path.write_text(
                "\n".join(
                    [
                        "[INFO] Reassembled global semantic map #1 (async, 12.5 ms) "
                        "from 2 chunks -> 100 voxels (motion_gated_scans=4)",
                        "[INFO] Reassembled global semantic map #2 (async, 7.5 ms) "
                        "from 3 chunks -> 120 voxels (motion_gated_scans=6)",
                        "[WARN] Dropping scan (total_rejected=3)",
                        "[WARN] Dropping scan (total_rejected=9)",
                        "[WARN] Skipped semantic fusion: stale frame",
                        "[WARN] Skipped semantic fusion: no confidence",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            parsed = evaluator.parse_fusion_log(log_path)

        self.assertEqual(parsed["reassemble_count"], 2)
        self.assertEqual(parsed["reassemble_ms_list"], [12.5, 7.5])
        self.assertAlmostEqual(parsed["max_reassemble_ms"], 12.5)
        self.assertAlmostEqual(parsed["mean_reassemble_ms"], 10.0)
        self.assertEqual(parsed["scan_dropped_total"], 9)
        self.assertEqual(parsed["semantic_skipped_count"], 2)
        self.assertEqual(parsed["motion_gated_scans"], 6)

    def test_empty_log_returns_zeroes(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "empty.log"
            log_path.write_text("", encoding="utf-8")
            parsed = evaluator.parse_fusion_log(log_path)
        self.assertEqual(parsed["reassemble_count"], 0)
        self.assertEqual(parsed["reassemble_ms_list"], [])
        self.assertEqual(parsed["scan_dropped_total"], 0)
        self.assertEqual(parsed["semantic_skipped_count"], 0)


class PurityAndEmptyMapTest(unittest.TestCase):
    def test_isolated_and_floating_road(self):
        # Three adjacent voxels of the same class are not isolated.  The fourth
        # voxel is isolated in Z and is also a floating road point.
        xyz = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.08, 0.0, 0.0],
                [0.16, 0.0, 0.0],
                [0.0, 0.0, 3.0],
            ],
            dtype=np.float64,
        )
        labels = np.array([1, 1, 1, 1], dtype=np.int64)
        purity = evaluator.compute_semantic_purity(xyz, labels, voxel_m=0.08)
        self.assertEqual(purity["isolated_label_voxels"], 1)
        self.assertAlmostEqual(purity["isolated_label_pct"], 25.0)
        self.assertEqual(purity["floating_road_voxels"], 1)
        self.assertAlmostEqual(purity["floating_road_pct"], 25.0)

    def test_empty_map_does_not_crash(self):
        xyz = np.empty((0, 3), dtype=np.float64)
        labels = np.empty((0,), dtype=np.int64)
        report = evaluator.evaluate_map(xyz, labels)

        self.assertEqual(report["map"]["voxel_count"], 0)
        self.assertEqual(report["height_stratified_coverage"]["overall"]["voxel_count"], 0)
        self.assertEqual(report["geometry_quality"]["road_voxel_count"], 0)
        self.assertEqual(report["semantic_purity"]["known_voxel_count"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "empty.json"
            evaluator.write_json_report(report, output)
            loaded = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(loaded["map"]["voxel_count"], 0)


class ComparisonOutputTest(unittest.TestCase):
    def test_before_after_text_and_markdown(self):
        baseline = {
            "map": {"voxel_count": 100},
            "height_stratified_coverage": {"overall": {"labeled_pct": 60.0}},
            "geometry_quality": {
                "road_local_thickness_p95_m": 0.50,
                "facade_thickness_p95_m": 0.20,
            },
            "semantic_purity": {"isolated_label_pct": 8.0},
            "fusion_log": {"reassemble_count": 4, "mean_reassemble_ms": 20.0},
        }
        current = {
            "schema_version": 1,
            "tool": evaluator.TOOL_NAME,
            "generated_at": "2026-01-01T00:00:00+00:00",
            "map": {"voxel_count": 100, "voxel_m": 0.08, "source": "map.npz"},
            "classes": evaluator.load_semantic_classes(),
            "height_stratified_coverage": {
                "overall": {
                    "voxel_count": 100,
                    "labeled_voxels": 80,
                    "unknown_voxels": 20,
                    "labeled_pct": 80.0,
                    "unknown_pct": 20.0,
                    "class_counts": {class_id: 0 for class_id in range(9)},
                    "class_pct": {class_id: 0.0 for class_id in range(9)},
                },
                "ground_le_2p5m": {"voxel_count": 100, "labeled_pct": 80.0, "unknown_pct": 20.0},
                "facade_2p5_to_6p9m": {"voxel_count": 0, "labeled_pct": 0.0, "unknown_pct": 0.0},
                "roof_gt_6p9m": {"voxel_count": 0, "labeled_pct": 0.0, "unknown_pct": 0.0},
            },
            "geometry_quality": {
                "road_voxel_count": 20,
                "road_z_mean_m": 0.0,
                "road_z_std_m": 0.02,
                "road_z_p05_m": 0.0,
                "road_z_p50_m": 0.0,
                "road_z_p95_m": 0.02,
                "road_z_span_p95_p05_m": 0.02,
                "road_local_cells_evaluated": 1,
                "road_local_thickness_p50_m": 0.01,
                "road_local_thickness_p95_m": 0.02,
                "facade_voxel_count": 0,
                "facade_cells_evaluated": 0,
                "facade_thickness_p50_m": 0.0,
                "facade_thickness_p95_m": 0.0,
            },
            "semantic_purity": {
                "known_voxel_count": 80,
                "purity_sample_size": 80,
                "isolated_label_voxels": 1,
                "isolated_label_pct": 1.25,
                "floating_road_voxels": 0,
                "floating_road_pct": 0.0,
            },
            "fusion_log": {
                "reassemble_count": 3,
                "mean_reassemble_ms": 10.0,
                "max_reassemble_ms": 12.0,
                "scan_dropped_total": 0,
                "semantic_skipped_count": 0,
                "motion_gated_scans": 0,
            },
            "trajectory": None,
            "trajectory_alignment": None,
        }
        rows = evaluator.build_comparison(current, baseline)
        text = evaluator.format_comparison_text(rows)
        markdown = evaluator.format_comparison_markdown(rows)
        summary = evaluator.render_markdown(current, rows)

        self.assertGreaterEqual(len(rows), 4)
        self.assertIn("Before vs After", text)
        self.assertIn("Before", text)
        self.assertIn("After", text)
        self.assertIn("Delta", text)
        self.assertIn("| Metric | Before | After | Delta | Delta % |", markdown)
        self.assertIn("## Before vs After", summary)
        thickness_row = next(
            row for row in rows if row["path"] == "geometry_quality.road_local_thickness_p95_m"
        )
        self.assertAlmostEqual(thickness_row["delta"], -0.48)
        self.assertTrue(thickness_row["improved"])


class CliEndToEndTest(unittest.TestCase):
    def test_cli_writes_json_markdown_and_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            road = _road_points(2)
            wall = _wall_points()
            xyz = np.vstack((road, wall))
            labels = np.concatenate(
                (
                    np.ones(road.shape[0], dtype=np.uint8),
                    np.full(wall.shape[0], 2, dtype=np.uint8),
                )
            )
            np.savez(tmp_path / "map.npz", xyz=xyz, labels=labels, voxel_m=0.08)

            (tmp_path / "fusion.log").write_text(
                "\n".join(
                    [
                        "Reassembled global semantic map #1 (async, 10.0 ms) "
                        "(motion_gated_scans=2)",
                        "Reassembled global semantic map #2 (async, 14.0 ms) "
                        "(motion_gated_scans=3)",
                        "Dropping scan (total_rejected=4)",
                        "Skipped semantic fusion: no depth",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (tmp_path / "trajectory.csv").write_text(
                "timestamp,x,y,z\n"
                "0.0,0.0,0.0,2.0\n"
                "1.0,1.0,0.0,2.0\n"
                "2.0,2.0,0.0,2.0\n",
                encoding="utf-8",
            )
            (tmp_path / "truth.csv").write_text(
                "stamp,est_x,est_y,est_z\n"
                "0.0,0.0,0.0,2.1\n"
                "2.0,2.0,0.0,2.1\n",
                encoding="utf-8",
            )
            baseline = {
                "map": {"voxel_count": 10},
                "height_stratified_coverage": {"overall": {"labeled_pct": 50.0}},
                "geometry_quality": {
                    "road_local_thickness_p95_m": 0.7,
                    "facade_thickness_p95_m": 0.5,
                },
                "fusion_log": {
                    "reassemble_count": 5,
                    "mean_reassemble_ms": 25.0,
                },
            }
            (tmp_path / "baseline.json").write_text(
                json.dumps(baseline), encoding="utf-8"
            )

            json_path = tmp_path / "report.json"
            md_path = tmp_path / "report.md"
            command = [
                sys.executable,
                str(SCRIPT_DIR / "evaluate_low_alt_map.py"),
                "--map-npz",
                str(tmp_path / "map.npz"),
                "--fusion-log",
                str(tmp_path / "fusion.log"),
                "--trajectory-csv",
                str(tmp_path / "trajectory.csv"),
                "--truth-trajectory-csv",
                str(tmp_path / "truth.csv"),
                "--compare-json",
                str(tmp_path / "baseline.json"),
                "--output-json",
                str(json_path),
                "--output-md",
                str(md_path),
            ]
            result = subprocess.run(
                command, capture_output=True, text=True, check=False
            )

            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("Before vs After", result.stdout)
            self.assertIn("Before", result.stdout)
            self.assertIn("After", result.stdout)
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())

            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["map"]["voxel_count"], xyz.shape[0])
            self.assertEqual(report["fusion_log"]["reassemble_count"], 2)
            self.assertAlmostEqual(report["fusion_log"]["mean_reassemble_ms"], 12.0)
            self.assertEqual(report["trajectory_alignment"]["matched_samples"], 3)
            self.assertAlmostEqual(report["trajectory_alignment"]["z_rmse_m"], 0.1, places=5)
            self.assertGreater(
                report["geometry_quality"]["road_local_thickness_p95_m"], 0.3
            )
            self.assertGreater(
                report["geometry_quality"]["facade_thickness_p95_m"], 0.0
            )

            markdown = md_path.read_text(encoding="utf-8")
            self.assertIn("Height-stratified coverage", markdown)
            self.assertIn("Before vs After", markdown)
            self.assertIn("| Metric | Before | After |", markdown)


if __name__ == "__main__":
    unittest.main(verbosity=2)