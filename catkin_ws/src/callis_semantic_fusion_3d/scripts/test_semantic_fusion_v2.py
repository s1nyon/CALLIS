#!/usr/bin/env python3
"""Phase-3 semantic fusion regression tests (host-only, no ROS/torch required).

Run from the repository root::

    python3 -m unittest discover \
      -s catkin_ws/src/callis_semantic_fusion_3d/scripts -p 'test_*.py'
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[3]
sys.path.insert(0, str(SCRIPTS))
# fuse_road_semantics imports Matplotlib during its guarded ROS probe; keep the
# cache writable on headless CI before importing the fusion module.
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="callis-mpl-"))

import fuse_semantic_classes as fusion
import merge_semantic_maps as merger
import semantic_fusion_utils as utils

CLASS_CONFIG = {
    "schema_version": 1,
    "name": "Callis semantic classes v1",
    "ignore_id": 255,
    "classes": [
        {"id": 0, "name_en": "Unknown", "color": "#64748B", "trainable": False},
        {"id": 1, "name_en": "Road", "color": "#3B82F6", "train_index": 0, "trainable": True},
        {"id": 2, "name_en": "Building", "color": "#E9A23B", "train_index": 1, "trainable": True},
        {"id": 3, "name_en": "Vegetation", "color": "#16865D", "train_index": 2, "trainable": True},
        {"id": 4, "name_en": "Grass", "color": "#8BCB77", "trainable": False},
    ],
}
CLASS_IDS = [1, 2, 3]


class FakeCalibration:
    """Minimal sensor_msgs/CameraInfo stand-in for the pure projector."""

    def __init__(self, width=100, height=100):
        self.width = width
        self.height = height
        self.distortion_model = "plumb_bob"
        self.D = np.zeros(5, dtype=np.float64)
        self.K = np.asarray(
            [100.0, 0.0, 50.0, 0.0, 100.0, 50.0, 0.0, 0.0, 1.0],
            dtype=np.float64)


def _camera_identity():
    return np.eye(4, dtype=np.float64)


class ProjectionTests(unittest.TestCase):
    def test_z_buffer_tolerance_keeps_surface_and_rejects_occluded_background(self):
        # All three points project to pixel (50, 50) on the optical axis.
        points = np.asarray(
            [[0.0, 0.0, 5.00], [0.0, 0.0, 5.20], [0.0, 0.0, 5.26]],
            dtype=np.float64)
        calibration = FakeCalibration()

        idx0, pix0, u0, v0, z0 = fusion.project_visible_pixels(
            points, _camera_identity(), calibration, z_buffer_tolerance_m=0.0)
        self.assertEqual(idx0.tolist(), [0])
        self.assertEqual(pix0.tolist(), [50 * calibration.width + 50])
        self.assertTrue(np.allclose(z0, [5.0]))

        idx_tol, _, _, _, z_tol = fusion.project_visible_pixels(
            points, _camera_identity(), calibration, z_buffer_tolerance_m=0.25)
        self.assertEqual(sorted(idx_tol.tolist()), [0, 1])
        self.assertTrue(np.allclose(sorted(z_tol.tolist()), [5.0, 5.2]))
        self.assertNotIn(2, idx_tol.tolist())  # 5.26 > 5.00 + 0.25, strictly occluded

    def test_camera_max_depth_is_configurable(self):
        points = np.asarray([[1.0, 0.0, 31.0], [0.0, 0.0, 5.0]], dtype=np.float64)
        calibration = FakeCalibration()
        idx, _, _, _, _ = fusion.project_visible_pixels(
            points, _camera_identity(), calibration, camera_max_depth_m=30.0)
        self.assertEqual(idx.tolist(), [1])
        idx, _, _, _, _ = fusion.project_visible_pixels(
            points, _camera_identity(), calibration, camera_max_depth_m=40.0)
        self.assertEqual(sorted(idx.tolist()), [0, 1])

    def test_causal_vs_global_projection_mode(self):
        # Scan A exists at t=100, scan B at t=200.  A frame at t=150 may only
        # use A in causal mode; global mode projects the full-bag map A+B.
        causal_xyz = np.asarray([[0.0, 0.0, 5.0]])
        full_xyz = np.asarray([[0.0, 0.0, 5.0], [1.0, 0.0, 7.0]])
        self.assertEqual(
            fusion.map_points_for_projection("causal", full_xyz, causal_xyz).tolist(),
            causal_xyz.tolist())
        self.assertEqual(
            fusion.map_points_for_projection("global", full_xyz, causal_xyz).tolist(),
            full_xyz.tolist())
        calibration = FakeCalibration()
        mask = np.zeros((100, 100), dtype=np.uint8)
        conf = np.ones((100, 100), dtype=np.float32)
        causal = fusion.project_visible_pixels(
            fusion.map_points_for_projection("causal", full_xyz, causal_xyz),
            _camera_identity(), calibration)
        global_view = fusion.project_visible_pixels(
            fusion.map_points_for_projection("global", full_xyz, causal_xyz),
            _camera_identity(), calibration)
        self.assertEqual(len(causal[0]), 1)
        self.assertEqual(len(global_view[0]), 2)
        self.assertEqual(causal[2].tolist(), [50])
        self.assertEqual(sorted(global_view[2].tolist()), [50, 64])


class ProbabilityTests(unittest.TestCase):
    def test_soft_probability_accumulation_beats_legacy_vote_majority(self):
        distributions = np.asarray([
            [0.60, 0.30, 0.10],
            [0.40, 0.45, 0.15],
            [0.40, 0.45, 0.15],
        ], dtype=np.float32)
        scores = np.zeros((1, 3), dtype=np.float64)
        votes = np.zeros((1, 3), dtype=np.uint16)
        legacy_confidence = np.zeros((1, 3), dtype=np.float32)
        observations = np.zeros(1, dtype=np.uint16)
        for row in distributions:
            fusion.accumulate_probability_observations(
                scores, votes, observations, np.asarray([0]), row[None, :],
                np.asarray([5.0]), legacy_confidence_sum=legacy_confidence)

        labels, confidence, stats = utils.finalize_probability_labels(
            scores, observations, CLASS_IDS, min_views=2)
        self.assertEqual(labels.tolist(), [1])
        self.assertAlmostEqual(float(confidence[0]), 1.4 / 3.0, places=5)
        self.assertEqual(stats["single_view_accepted"], 0)
        # Hard per-frame majority would choose class 2 (two frames vs one).
        self.assertEqual(votes[0].tolist(), [1, 2, 0])
        # The legacy field stores winning probabilities, never full score mass.
        self.assertTrue(np.allclose(legacy_confidence[0], [0.60, 0.90, 0.0]))
        self.assertLessEqual(float(legacy_confidence.max()), 1.0)

        legacy_scores = np.zeros((1, 3), dtype=np.float32)
        legacy_votes = np.zeros((1, 3), dtype=np.uint16)
        for row in distributions:
            winner = int(np.argmax(row))
            legacy_votes[0, winner] += 1
            legacy_scores[0, winner] += float(row[winner])
        legacy_labels, _ = fusion.choose_labels(
            legacy_votes, legacy_scores, observations, 2, CLASS_IDS)
        self.assertEqual(legacy_labels.tolist(), [2])

    def test_probs_u8_archive_loader_and_probability_scale(self):
        probs = np.zeros((3, 2, 2), dtype=np.uint8)
        probs[:, 0, 0] = np.asarray([153, 102, 0], dtype=np.uint8)  # 0.6, 0.4, 0.0
        with tempfile.TemporaryDirectory(prefix="callis-probs-test-") as tmp:
            path = Path(tmp) / "000001.npz"
            np.savez_compressed(
                path, probs_u8=probs,
                semantic_ids_by_channel=np.asarray(CLASS_IDS, dtype=np.uint8))
            loaded = fusion.load_frame_probabilities(path, CLASS_IDS, 2, 2)
            rows, valid, max_prob = fusion.probability_observations(
                loaded, np.asarray([0]), min_confidence=0.3)
            self.assertTrue(bool(valid[0]))
            self.assertTrue(np.allclose(rows[0], [0.6, 0.4, 0.0], atol=1e-6))
            self.assertAlmostEqual(float(max_prob[0]), 0.6, places=6)
            with self.assertRaises(ValueError):
                fusion.load_frame_probabilities(path, [1, 2], 2, 2)

    def test_single_view_confidence_gating_and_accounting(self):
        scores = np.asarray([
            [0.80, 0.10, 0.10],
            [0.50, 0.30, 0.20],
            [0.60, 0.40, 0.00],
        ], dtype=np.float64)
        observations = np.asarray([1, 1, 2])
        labels, confidence, stats = utils.finalize_probability_labels(
            scores, observations, CLASS_IDS, min_views=2,
            single_view_min_confidence=0.75)
        self.assertEqual(labels.tolist(), [1, 0, 1])
        self.assertAlmostEqual(float(confidence[0]), 0.8, places=5)
        self.assertAlmostEqual(float(confidence[2]), 0.6, places=5)
        self.assertEqual(stats["single_view_accepted"], 1)
        self.assertEqual(stats["single_view_rejected_by_confidence"], 1)
        self.assertEqual(stats["single_view_total"], 2)

        disabled, _, stats_disabled = utils.finalize_probability_labels(
            scores, observations, CLASS_IDS, min_views=2)
        self.assertEqual(disabled.tolist(), [0, 0, 1])
        self.assertEqual(stats_disabled["single_view_accepted"], 0)

    def test_single_view_gating_also_applies_to_legacy_votes(self):
        votes = np.asarray([[1, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.uint16)
        confidence_sum = np.asarray(
            [[0.8, 0.0, 0.0], [0.5, 0.0, 0.0], [1.2, 0.0, 0.0]],
            dtype=np.float32)
        observations = np.asarray([1, 1, 2])
        labels, confidence, stats = utils.finalize_vote_labels(
            votes, confidence_sum, observations, CLASS_IDS, min_views=2,
            single_view_min_confidence=0.75)
        self.assertEqual(labels.tolist(), [1, 0, 1])
        self.assertAlmostEqual(float(confidence[0]), 0.8, places=5)
        self.assertEqual(stats["single_view_accepted"], 1)
        self.assertEqual(stats["single_view_rejected_by_confidence"], 1)


class DiagnosticsTests(unittest.TestCase):
    def test_height_stratified_unknown_breakdown(self):
        xyz = np.asarray([
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 2.5],
            [0.0, 0.0, 2.5001],
            [0.0, 0.0, 6.9],
            [0.0, 0.0, 6.9001],
            [0.0, 0.0, 7.0],
        ])
        labels = np.asarray([0, 1, 0, 2, 0, 3], dtype=np.uint8)
        report = utils.height_stratified_unknown_diagnostics(xyz, labels, CLASS_IDS)
        self.assertEqual(report["total"]["voxel_count"], 6)
        self.assertEqual(report["total"]["unknown_voxels"], 3)
        self.assertAlmostEqual(report["total"]["unknown_fraction"], 0.5)

        ground = report["ground_and_low_z_le_2_5m"]
        self.assertEqual(ground["voxel_count"], 2)
        self.assertEqual(ground["unknown_voxels"], 1)
        self.assertEqual(ground["class_voxel_count"]["1"], 1)

        mid = report["mid_facade_2_5_to_6_9m"]
        self.assertEqual(mid["voxel_count"], 2)
        self.assertEqual(mid["unknown_voxels"], 1)
        self.assertEqual(mid["class_voxel_count"]["2"], 1)

        high = report["above_uav_roof_z_gt_6_9m"]
        self.assertEqual(high["voxel_count"], 2)
        self.assertEqual(high["unknown_voxels"], 1)
        self.assertEqual(high["class_voxel_count"]["3"], 1)

    def test_fusion_cli_defaults_preserve_legacy_behaviour(self):
        parser = fusion.build_parser()
        args = parser.parse_args(["bag", "manifest", "classes", "out"])
        self.assertEqual(args.projection_mode, "causal")
        self.assertEqual(args.z_buffer_tolerance_m, 0.0)
        self.assertEqual(args.camera_max_depth_m, 30.0)
        self.assertIsNone(args.single_view_min_confidence)
        self.assertFalse(args.distance_weight)
        self.assertEqual(args.min_views, 2)
        self.assertIsNone(args.min_confidence)  # resolved to 0.35 for legacy mode
        self.assertAlmostEqual(fusion.effective_min_confidence(args), 0.35)
        with tempfile.TemporaryDirectory(prefix="callis-probs-default-") as tmp:
            probs_args = parser.parse_args([
                "bag", "manifest", "classes", "out", "--probs-dir", tmp])
            self.assertAlmostEqual(fusion.effective_min_confidence(probs_args), 0.0)


def _write_map(path, keys, labels, scores=None, observations=None,
               votes=None, confidence_sum=None, metadata=None, class_ids=CLASS_IDS):
    keys = np.asarray(keys, dtype=np.int32)
    n = len(keys)
    if observations is None:
        observations = np.full(n, 2, dtype=np.uint16)
    if votes is None:
        votes = np.zeros((n, len(class_ids)), dtype=np.uint16)
        for index, label in enumerate(labels):
            if int(label) in class_ids:
                votes[index, class_ids.index(int(label))] = int(observations[index])
    if confidence_sum is None:
        confidence_sum = np.zeros((n, len(class_ids)), dtype=np.float32)
        for index, label in enumerate(labels):
            if int(label) in class_ids:
                confidence_sum[index, class_ids.index(int(label))] = (
                    0.75 * int(observations[index]))
    payload = {
        "xyz": keys.astype(np.float32) * 0.1 + 0.05,
        "intensity": np.zeros(n, dtype=np.float32),
        "voxel_key": keys,
        "geometry_point_count": np.ones(n, dtype=np.uint32),
        "label": np.asarray(labels, dtype=np.uint8),
        "confidence": np.zeros(n, dtype=np.float32),
        "observation_count": np.asarray(observations, dtype=np.uint16),
        "class_vote_count": np.asarray(votes, dtype=np.uint16),
        "class_confidence_sum": np.asarray(confidence_sum, dtype=np.float32),
        "unknown_observation_count": np.zeros(n, dtype=np.uint16),
        "ignore_observation_count": np.zeros(n, dtype=np.uint16),
        "low_confidence_observation_count": np.zeros(n, dtype=np.uint16),
        "unsupported_observation_count": np.zeros(n, dtype=np.uint16),
        "class_ids": np.asarray(class_ids, dtype=np.uint8),
        "first_observation_stamp_ns": np.zeros(n, dtype=np.int64),
        "last_observation_stamp_ns": np.zeros(n, dtype=np.int64),
        "metadata_json": np.asarray(json.dumps(metadata or {
            "map_frame": "test_map", "voxel_m": 0.1,
            "source_bag_sha256": "a" * 64,
            "route_start_ns": 1, "route_end_ns": 2,
        }, sort_keys=True)),
    }
    if scores is not None:
        payload["class_scores"] = np.asarray(scores, dtype=np.float32)
        payload["semantic_ids_by_channel"] = np.asarray(class_ids, dtype=np.uint8)
    np.savez_compressed(path, **payload)


def _load_render_common():
    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="callis-mpl-"))
    path = REPO / "visualization/scripts/render_common.py"
    spec = importlib.util.spec_from_file_location("callis_render_common_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="callis-merge-test-")
        self.root = Path(self.temp.name)
        self.classes = self.root / "classes.json"
        self.classes.write_text(json.dumps(CLASS_CONFIG), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_probability_level_merge_and_npz_schema(self):
        a = self.root / "a.npz"
        b = self.root / "b.npz"
        keys_a = np.asarray([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.int32)
        keys_b = np.asarray([[0, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=np.int32)
        scores_a = np.asarray([
            [0.60, 0.40, 0.00],
            [0.10, 0.20, 0.70],
            [0.00, 0.00, 0.00],
        ], dtype=np.float32)
        scores_b = np.asarray([
            [0.10, 0.90, 0.00],
            [0.00, 0.00, 0.50],
            [0.00, 0.00, 1.00],
        ], dtype=np.float32)
        _write_map(a, keys_a, [1, 3, 0], scores=scores_a,
                   observations=np.asarray([2, 3, 1]))
        _write_map(b, keys_b, [2, 3, 3], scores=scores_b,
                   observations=np.asarray([2, 2, 1]))

        output = self.root / "merged"
        summary = merger.merge_maps(
            [a, b], self.classes, output, min_views=2,
            single_view_min_confidence=0.75)
        self.assertEqual(summary["merge_mode"], "probability_class_scores")
        self.assertEqual(summary["merged_voxels"], 4)
        self.assertEqual(summary["single_view_accepted_voxels"], 1)
        self.assertIn("height_stratified_unknown", summary)
        self.assertEqual(summary["baseline_vs_rescan_geometry_overlap"]["common_5cm_voxels"], 2)

        with np.load(output / "merged_semantic_voxels.npz", allow_pickle=False) as merged:
            keys = set(map(tuple, merged["voxel_key"].tolist()))
            self.assertEqual(keys, {tuple(key) for key in np.vstack((keys_a, keys_b))})
            for key in ("xyz", "label", "confidence", "observation_count",
                        "class_vote_count", "class_confidence_sum", "class_ids",
                        "positions", "semantic_ids", "confidences",
                        "observation_counts", "class_scores",
                        "semantic_ids_by_channel", "metadata_json"):
                self.assertIn(key, merged.files)
            by_key = {tuple(key): index for index, key in enumerate(merged["voxel_key"])}
            shared = by_key[(0, 0, 0)]
            self.assertEqual(int(merged["label"][shared]), 2)
            self.assertAlmostEqual(float(merged["confidence"][shared]), 1.3 / 2.0, places=5)
            self.assertEqual(merged["observation_count"][shared], 4)
            self.assertTrue(np.allclose(
                merged["class_scores"][shared], [0.7, 1.3, 0.0]))
            single = by_key[(3, 0, 0)]
            self.assertEqual(int(merged["label"][single]), 3)
            no_evidence = by_key[(2, 0, 0)]
            self.assertEqual(int(merged["label"][no_evidence]), 0)

        # Legacy filename/schema aliases must remain byte-compatible.
        self.assertTrue((output / merger.LEGACY_NPZ_NAME).is_file())
        self.assertTrue((output / merger.LEGACY_PLY_NAME).is_file())
        self.assertTrue((output / "metrics.json").is_file())
        metrics = json.loads((output / "metrics.json").read_text())
        self.assertEqual(metrics["source_baseline_voxels"], 3)
        self.assertEqual(metrics["source_rescan_voxels"], 3)
        self.assertEqual(metrics["output_npz"], str(output / merger.LEGACY_NPZ_NAME))

        render_common = _load_render_common()
        semantic = render_common.read_semantic(output / "merged_semantic_voxels.npz")
        self.assertEqual(len(semantic["xyz"]), 4)
        self.assertEqual(set(np.unique(semantic["label"]).tolist()), {0, 2, 3})

    def test_merge_reapplies_map_confidence_gate(self):
        a = self.root / "gate_a.npz"
        b = self.root / "gate_b.npz"
        keys = np.asarray([[0, 0, 0]], dtype=np.int32)
        _write_map(a, keys, [1], scores=np.asarray([[0.6, 0.4, 0.0]]),
                   observations=np.asarray([2]))
        _write_map(b, keys, [2], scores=np.asarray([[0.1, 0.9, 0.0]]),
                   observations=np.asarray([2]))
        strict = self.root / "gate_strict"
        summary = merger.merge_maps(
            [a, b], self.classes, strict, min_views=2, min_confidence=0.7)
        self.assertEqual(summary["unknown_voxels"], 1)
        permissive = self.root / "gate_permissive"
        summary = merger.merge_maps(
            [a, b], self.classes, permissive, min_views=2, min_confidence=0.5)
        with np.load(permissive / merger.CANONICAL_NPZ_NAME, allow_pickle=False) as merged:
            self.assertEqual(int(merged["label"][0]), 2)
            self.assertAlmostEqual(float(merged["confidence"][0]), 0.65, places=5)

    def test_mixed_probability_and_legacy_maps_fall_back_safely(self):
        probability = self.root / "mixed_prob.npz"
        legacy = self.root / "mixed_legacy.npz"
        keys = np.asarray([[0, 0, 0]], dtype=np.int32)
        _write_map(probability, keys, [1],
                   scores=np.asarray([[0.9, 0.1, 0.0]]),
                   observations=np.asarray([2]),
                   votes=np.asarray([[2, 0, 0]], dtype=np.uint16),
                   confidence_sum=np.asarray([[1.8, 0.0, 0.0]], dtype=np.float32))
        _write_map(legacy, keys, [2], observations=np.asarray([2]),
                   votes=np.asarray([[0, 1, 0]], dtype=np.uint16),
                   confidence_sum=np.asarray([[0.0, 0.6, 0.0]], dtype=np.float32))
        output = self.root / "mixed_merged"
        summary = merger.merge_maps([probability, legacy], self.classes,
                                    output, min_views=1)
        self.assertEqual(summary["merge_mode"], "legacy_confidence_sum")
        self.assertTrue(summary["mixed_probability_legacy_fallback"])
        with np.load(output / merger.CANONICAL_NPZ_NAME, allow_pickle=False) as merged:
            self.assertEqual(int(merged["label"][0]), 1)
            self.assertAlmostEqual(float(merged["confidence"][0]), 0.9, places=5)
            self.assertLessEqual(float(merged["confidence"][0]), 1.0)

    def test_pure_probability_merge_ignores_incompatible_legacy_field(self):
        a = self.root / "pure_prob_a.npz"
        b = self.root / "pure_prob_b.npz"
        keys = np.asarray([[0, 0, 0]], dtype=np.int32)
        _write_map(a, keys, [1],
                   scores=np.asarray([[0.9, 0.1, 0.0]]),
                   observations=np.asarray([2]),
                   votes=np.asarray([[1, 0, 0]], dtype=np.uint16),
                   confidence_sum=np.asarray([[1.5, 0.5, 0.0]], dtype=np.float32))
        _write_map(b, keys, [1],
                   scores=np.asarray([[0.8, 0.2, 0.0]]),
                   observations=np.asarray([2]),
                   votes=np.asarray([[2, 0, 0]], dtype=np.uint16),
                   confidence_sum=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32))
        output = self.root / "pure_prob_merged"
        summary = merger.merge_maps([a, b], self.classes, output, min_views=2)
        self.assertEqual(summary["merge_mode"], "probability_class_scores")
        self.assertIn("baseline", summary["legacy_confidence_sources_skipped"])
        with np.load(output / merger.CANONICAL_NPZ_NAME, allow_pickle=False) as merged:
            self.assertEqual(int(merged["label"][0]), 1)
            self.assertLessEqual(
                float(merged["class_confidence_sum"][0].max()),
                float(merged["class_vote_count"][0].max()) + 1e-6)

    def test_probability_merge_skips_nan_legacy_confidence_field(self):
        a = self.root / "nan_prob_a.npz"
        b = self.root / "nan_prob_b.npz"
        keys = np.asarray([[0, 0, 0]], dtype=np.int32)
        _write_map(a, keys, [1],
                   scores=np.asarray([[0.9, 0.1, 0.0]]),
                   observations=np.asarray([2]),
                   votes=np.asarray([[2, 0, 0]], dtype=np.uint16),
                   confidence_sum=np.asarray([[np.nan, 0.0, 0.0]], dtype=np.float32))
        _write_map(b, keys, [1],
                   scores=np.asarray([[0.8, 0.2, 0.0]]),
                   observations=np.asarray([2]),
                   votes=np.asarray([[2, 0, 0]], dtype=np.uint16),
                   confidence_sum=np.asarray([[1.5, 0.0, 0.0]], dtype=np.float32))
        output = self.root / "nan_prob_merged"
        summary = merger.merge_maps([a, b], self.classes, output, min_views=2)
        self.assertIn("baseline", summary["legacy_confidence_sources_skipped"])
        with np.load(output / merger.CANONICAL_NPZ_NAME, allow_pickle=False) as merged:
            self.assertTrue(np.isfinite(merged["class_confidence_sum"]).all())
            self.assertEqual(int(merged["label"][0]), 1)

    def test_probability_map_with_incompatible_legacy_confidence_is_rejected(self):
        probability = self.root / "bad_prob_conf.npz"
        legacy = self.root / "bad_prob_conf_legacy.npz"
        keys = np.asarray([[0, 0, 0]], dtype=np.int32)
        _write_map(probability, keys, [1],
                   scores=np.asarray([[0.6, 0.4, 0.0]]),
                   observations=np.asarray([2]),
                   votes=np.asarray([[0, 2, 0]], dtype=np.uint16),
                   confidence_sum=np.asarray([[0.6, 0.4, 0.0]], dtype=np.float32))
        _write_map(legacy, keys, [1], observations=np.asarray([2]))
        with self.assertRaises(ValueError):
            merger.merge_maps([probability, legacy], self.classes,
                              self.root / "bad_prob_conf_merged", min_views=1)

    def test_merge_requires_map_frame_and_voxel_size(self):
        keys = np.asarray([[0, 0, 0]], dtype=np.int32)
        good = self.root / "frame_good.npz"
        no_frame = self.root / "frame_missing.npz"
        no_voxel = self.root / "voxel_missing.npz"
        _write_map(good, keys, [1], observations=np.asarray([2]))
        _write_map(no_frame, keys, [1], observations=np.asarray([2]),
                   metadata={"voxel_m": 0.1})
        _write_map(no_voxel, keys, [1], observations=np.asarray([2]),
                   metadata={"map_frame": "test_map"})
        with self.assertRaises(ValueError):
            merger.merge_maps([good, no_frame], self.classes,
                              self.root / "frame_missing_merged")
        with self.assertRaises(ValueError):
            merger.merge_maps([good, no_voxel], self.classes,
                              self.root / "voxel_missing_merged")

    def test_empty_maps_write_strict_json(self):
        a = self.root / "empty_a.npz"
        b = self.root / "empty_b.npz"
        empty_keys = np.empty((0, 3), dtype=np.int32)
        _write_map(a, empty_keys, [], observations=np.empty(0, dtype=np.uint16),
                   votes=np.zeros((0, 3), dtype=np.uint16),
                   confidence_sum=np.zeros((0, 3), dtype=np.float32))
        _write_map(b, empty_keys, [], observations=np.empty(0, dtype=np.uint16),
                   votes=np.zeros((0, 3), dtype=np.uint16),
                   confidence_sum=np.zeros((0, 3), dtype=np.float32))
        output = self.root / "empty_merged"
        summary = merger.merge_maps([a, b], self.classes, output)
        self.assertEqual(summary["merged_voxels"], 0)
        self.assertEqual(summary["unknown_fraction"], 0.0)
        self.assertEqual(summary["labeled_fraction"], 0.0)
        text = (output / "merge_summary.json").read_text()
        self.assertNotIn("NaN", text)
        json.loads(text)

    def test_optional_trajectory_csvs(self):
        a = self.root / "traj_a.npz"
        b = self.root / "traj_b.npz"
        keys = np.asarray([[0, 0, 0]], dtype=np.int32)
        _write_map(a, keys, [1], scores=np.asarray([[1.0, 0.0, 0.0]]),
                   observations=np.asarray([2]))
        _write_map(b, keys, [1], scores=np.asarray([[1.0, 0.0, 0.0]]),
                   observations=np.asarray([2]))
        trajectory = self.root / "flight_trajectory.csv"
        trajectory.write_text(
            "stamp_ns,lio_x_m,lio_y_m,lio_z_m\n2,1.0,0.0,7.0\n1,0.0,0.0,7.0\n",
            encoding="utf-8")
        output = self.root / "traj_merged"
        summary = merger.merge_maps(
            [a, b], self.classes, output, trajectory_paths=[trajectory])
        self.assertTrue((output / "trajectory_baseline.csv").is_file())
        self.assertTrue((output / "trajectory_summary.csv").is_file())
        self.assertEqual(summary["trajectories"]["sources_with_trajectory"], 1)
        with (output / "trajectory_summary.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["source"], "baseline")
        self.assertEqual(rows[0]["rows"], "2")
        self.assertEqual(rows[0]["start_stamp_ns"], "1")
        self.assertEqual(rows[0]["end_stamp_ns"], "2")
        self.assertAlmostEqual(float(rows[0]["path_length_m"]), 1.0, places=6)

    def test_three_map_probability_merge(self):
        paths = []
        for index in range(3):
            path = self.root / f"map{index}.npz"
            keys = np.asarray([[index, 0, 0]], dtype=np.int32)
            scores = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32)
            scores[0, index] = 1.0
            _write_map(path, keys, [CLASS_IDS[index]], scores=scores,
                       observations=np.asarray([2]))
            paths.append(path)
        output = self.root / "three_merged"
        summary = merger.merge_maps(paths, self.classes, output, min_views=2)
        self.assertEqual(summary["merged_voxels"], 3)
        self.assertEqual(summary["source_map_voxel_counts"],
                         {"baseline": 1, "rescan": 1, "map2": 1})
        self.assertEqual(len(summary["geometry_overlap_5cm"]["pairs"]), 3)
        with np.load(output / merger.CANONICAL_NPZ_NAME, allow_pickle=False) as merged:
            self.assertEqual(sorted(np.unique(merged["label"]).tolist()), [1, 2, 3])

    def test_legacy_confidence_sum_fallback(self):
        a = self.root / "legacy_a.npz"
        b = self.root / "legacy_b.npz"
        keys = np.asarray([[0, 0, 0]], dtype=np.int32)
        _write_map(
            a, keys, [1], observations=np.asarray([2]),
            votes=np.asarray([[2, 0, 0]], dtype=np.uint16),
            confidence_sum=np.asarray([[1.2, 0.0, 0.0]], dtype=np.float32))
        _write_map(
            b, keys, [2], observations=np.asarray([2]),
            votes=np.asarray([[0, 1, 1]], dtype=np.uint16),
            confidence_sum=np.asarray([[0.0, 0.4, 0.4]], dtype=np.float32))
        output = self.root / "legacy_merged"
        summary = merger.merge_maps([a, b], self.classes, output, min_views=2)
        self.assertEqual(summary["merge_mode"], "legacy_confidence_sum")
        self.assertTrue(summary["probability_merge_inputs_missing"])
        with np.load(output / merger.CANONICAL_NPZ_NAME, allow_pickle=False) as merged:
            self.assertNotIn("class_scores", merged.files)
            self.assertEqual(int(merged["label"][0]), 1)
            self.assertAlmostEqual(float(merged["confidence"][0]), 1.2 / 2.0, places=5)

    def test_merge_cli_accepts_legacy_and_generic_forms(self):
        parser = merger.build_parser()
        legacy = parser.parse_args(["a.npz", "b.npz", "classes.json", "out"])
        self.assertEqual(len(legacy.paths), 4)
        generic = parser.parse_args([
            "--classes", "classes.json", "--output", "out",
            "a.npz", "b.npz", "c.npz"])
        self.assertEqual(len(generic.paths), 3)


if __name__ == "__main__":
    unittest.main()