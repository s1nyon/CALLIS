#!/usr/bin/env python3
"""Unit tests for the Phase-2 semantic pipeline (no ROS master required)."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import infer_semantic_unet as infer
import live_semantic_segmentation as live
import prepare_semantic_dataset_v2 as prep
from uavid_model import UNet
from unet_inference import checkpoint_input_size, load_checkpoint


SEMANTIC_IDS = [1, 2, 3, 6, 5, 7, 8]
CLASS_COLORS = ["#3B82F6", "#E9A23B", "#16865D", "#A48365", "#A78BFA", "#EF6461", "#CBD5E1"]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_checkpoint(directory, out_channels=7, base_channels=4, dropout=0.0,
                      input_height=256, input_width=256):
    directory = Path(directory)
    model = UNet(in_channels=3, out_channels=out_channels, base_channels=base_channels,
                 dropout=dropout)
    document = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "class": "UNet", "in_channels": 3, "out_channels": out_channels,
            "base_channels": base_channels, "dropout": dropout,
            "input_height": input_height, "input_width": input_width,
        },
        "input_height": input_height, "input_width": input_width,
        "input_size": [input_height, input_width],
        "dropout": dropout,
        "model_version": "v2",
        "semantic_ids_by_channel": SEMANTIC_IDS if out_channels == 7 else [1],
        "preprocessing": (
            f"RGB float32 / 255; Pillow bilinear resize {input_width}x{input_height}; "
            "no channel normalization"),
    }
    path = directory / "model.pt"
    torch.save(document, path)
    return path, _sha256(path)


def _write_class_config(directory):
    classes = []
    for index, (semantic_id, color) in enumerate(zip(SEMANTIC_IDS, CLASS_COLORS)):
        classes.append({
            "id": semantic_id, "key": f"class_{semantic_id}",
            "name_en": f"Class {semantic_id}", "color": color,
            "train_index": index, "trainable": True,
        })
    path = Path(directory) / "classes.json"
    path.write_text(json.dumps({"schema_version": 1, "classes": classes}, indent=2))
    return path


class UNetCompatibilityTests(unittest.TestCase):
    def test_v0_256(self):
        model = UNet(in_channels=3, out_channels=1, base_channels=8)
        output = model(torch.zeros(1, 3, 256, 256))
        self.assertEqual(tuple(output.shape), (1, 1, 256, 256))

    def test_v1_256(self):
        model = UNet(in_channels=3, out_channels=7, base_channels=8)
        output = model(torch.zeros(1, 3, 256, 256))
        self.assertEqual(tuple(output.shape), (1, 7, 256, 256))

    def test_v2_rectangular_384x512(self):
        model = UNet(in_channels=3, out_channels=7, base_channels=8)
        output = model(torch.zeros(1, 3, 384, 512))
        self.assertEqual(tuple(output.shape), (1, 7, 384, 512))

    def test_dropout_keeps_state_dict_keys_identical(self):
        without = UNet(in_channels=3, out_channels=7, base_channels=8, dropout=0.0)
        with_dropout = UNet(in_channels=3, out_channels=7, base_channels=8, dropout=0.3)
        self.assertEqual(set(without.state_dict()), set(with_dropout.state_dict()))
        self.assertFalse(any("dropout" in key for key in with_dropout.state_dict()))
        self.assertIsNone(without.dropout)
        self.assertIsNotNone(with_dropout.dropout)
        with_dropout.train()
        self.assertEqual(tuple(with_dropout(torch.zeros(1, 3, 64, 64)).shape), (1, 7, 64, 64))

    def test_checkpoint_input_metadata_and_v1_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path, digest = _write_checkpoint(directory, input_height=384, input_width=512)
            model = load_checkpoint(path, digest)
            self.assertEqual((model.input_height, model.input_width), (384, 512))
            self.assertEqual(checkpoint_input_size(model.checkpoint_metadata), (384, 512))
            fallback = {"model_config": {"in_channels": 3, "out_channels": 7,
                                         "base_channels": 32}}
            self.assertEqual(checkpoint_input_size(fallback), (256, 256))
            self.assertEqual(checkpoint_input_size(
                {"preprocessing": "Pillow bilinear resize 512x384"}), (384, 512))


class ProbabilityExportTests(unittest.TestCase):
    def test_export_and_reload(self):
        rng = np.random.default_rng(7)
        probs = rng.random((7, 480, 640), dtype=np.float32)
        probs /= probs.sum(axis=0, keepdims=True)
        ids = np.asarray(SEMANTIC_IDS, dtype=np.uint8)[probs.argmax(axis=0)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.npz"
            payload = infer.save_probabilities(
                path, probs, ids, SEMANTIC_IDS, (384, 512), (480, 640))
            self.assertEqual(payload["probs_u8"].shape, (7, 480, 640))
            loaded = infer.load_probabilities(path)
            self.assertEqual(loaded["probs_u8"].dtype, np.uint8)
            self.assertEqual(loaded["probs_u8"].shape, (7, 480, 640))
            self.assertEqual(int(loaded["input_height"]), 384)
            self.assertEqual(int(loaded["original_width"]), 640)
            np.testing.assert_array_equal(loaded["class_ids_u8"], ids)
            restored = infer.restore_probabilities(loaded)
            self.assertLessEqual(float(np.max(np.abs(restored - probs))), 1.0 / 255.0 + 1e-6)
            np.testing.assert_array_equal(loaded["semantic_ids"], np.asarray(SEMANTIC_IDS))
            np.testing.assert_array_equal(loaded["semantic_ids_by_channel"],
                                          np.asarray(SEMANTIC_IDS))


class LiveEngineTests(unittest.TestCase):
    def test_engine_without_ros_on_synthetic_640x480(self):
        self.assertFalse(hasattr(live, "rospy"))
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            classes = _write_class_config(directory)
            checkpoint, digest = _write_checkpoint(directory, input_height=256,
                                                   input_width=256, dropout=0.1)
            config = directory / "runtime.json"
            config.write_text(json.dumps({
                "checkpoint": checkpoint.name,
                "sha256": digest,
                "input_height": 256,
                "input_width": 256,
                "dropout": 0.1,
                "semantic_ids_by_channel": SEMANTIC_IDS,
                "classes_config": classes.name,
            }))
            engine = live.SemanticSegmentationEngine(config, device="cpu", threads=2)
            rgb = np.zeros((480, 640, 3), dtype=np.uint8)
            rgb[..., 0] = np.linspace(0, 255, 640, dtype=np.uint8)[None, :]
            rgb[..., 1] = np.linspace(0, 255, 480, dtype=np.uint8)[:, None]
            rgb[100:200, 200:400] = (210, 120, 40)
            result = engine.segment(Image.fromarray(rgb, mode="RGB"))
            self.assertEqual(result["class_ids"].shape, (480, 640))
            self.assertEqual(result["class_ids"].dtype, np.uint8)
            self.assertEqual(result["confidence"].shape, (480, 640))
            self.assertEqual(result["confidence"].dtype, np.uint8)
            self.assertTrue(np.all(result["confidence"] <= 255))
            self.assertEqual(result["overlay"].shape, (480, 640, 3))
            self.assertEqual(result["road_mask"].shape, (480, 640))
            self.assertTrue(set(np.unique(result["road_mask"]).tolist()) <= {0, 1})
            self.assertTrue(set(np.unique(result["class_ids"]).tolist()) <= set(SEMANTIC_IDS))
            self.assertEqual(result["input_size"], (256, 256))
            self.assertGreater(result["latency_ms"], 0.0)
            # numpy input must follow the same ROS-free path
            result_np = engine.segment(rgb)
            self.assertEqual(result_np["original_size"], (480, 640))


class DatasetSplitTests(unittest.TestCase):
    def test_boundary_assignments(self):
        self.assertEqual(prep.assign_split("7m_100m", "7m", 38.0), "test_7m_far")
        self.assertEqual(prep.assign_split("7m_100m", "7m", 37.999), "buffer_1")
        self.assertEqual(prep.assign_split("7m_100m", "7m", 34.0), "buffer_1")
        self.assertEqual(prep.assign_split("7m_100m", "7m", 20.0), "validation")
        self.assertEqual(prep.assign_split("7m_100m", "7m", 23.999), "validation")
        self.assertEqual(prep.assign_split("7m_100m", "7m", 24.0), "buffer_2")
        self.assertEqual(prep.assign_split("7m_100m", "7m", 25.5), "train")
        self.assertEqual(prep.assign_split("7m_100m", "7m", 18.499), "train")
        self.assertEqual(prep.assign_split("10m_18m", "10m", -60.0),
                         "test_10m_cross_route")
        with self.assertRaises(ValueError):
            prep.assign_split("7m_62m", "7m", 38.0)
        self.assertEqual(prep.spatial_overlap("train", "validation"), 0.0)
        self.assertEqual(prep.spatial_overlap("train", "buffer_2"), 0.0)

    def test_synthetic_multiroute_leakage_check(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources"
            sources.mkdir()
            source_paths = {}
            layout = {
                "7m_20m": ("7m", [5.0, 6.0], 0.0),
                "10m_18m": ("10m", [-60.0, -61.0], -45.0),
                "7m_100m": ("7m", [10.0, 19.0, 22.0, 25.0, 30.0, 35.0, 40.0, 41.0], 0.0),
                "7m_62m": ("7m", [10.0, 22.0, 30.0], 0.0),
            }
            for run_id, (route_group, xs, y) in layout.items():
                source_dir = sources / run_id
                (source_dir / "masks").mkdir(parents=True)
                frames = []
                for index, x in enumerate(xs, start=1):
                    image_path = source_dir / f"{index:06d}.jpg"
                    mask_path = source_dir / "masks" / f"{index:06d}.png"
                    seed = sum(ord(char) for char in run_id) + 37 * index
                    color = ((seed * 53) % 256, (seed * 97) % 256, (seed * 31) % 256)
                    Image.new("RGB", (64, 48), color).save(image_path)
                    mask = np.full((48, 64), 255, dtype=np.uint8)
                    mask[:, :32] = 1
                    mask[:16, 32:] = 2
                    Image.fromarray(mask, mode="L").save(mask_path)
                    frames.append({
                        "index": index,
                        "rgb_stamp_ns": 1_000_000_000 + index,
                        "source_image": str(image_path),
                        "source_image_sha256": _sha256(image_path),
                        "mask": f"masks/{index:06d}.png",
                        "mask_sha256": _sha256(mask_path),
                        "class_pixels": {"1": 32 * 48, "2": 16 * 32},
                        "truth_bracket_ns": [1_000_000_000 + index] * 2,
                        "truth_gap_ms": 0.0,
                        "world_x_m": x,
                        "world_y_m": y,
                    })
                (source_dir / "manifest.json").write_text(json.dumps({
                    "schema_version": 1,
                    "camera_info": {"width": 64, "height": 48, "frame_id": "test"},
                    "frames": frames,
                }, indent=2))
                source_paths[run_id] = {"path": source_dir, "route_group": route_group}

            classes = _write_class_config(root)
            output = root / "output"
            split_doc, summary = prep.prepare_dataset(
                source_paths, classes, output, pose_cache_dir=None,
                verify_files=True, overwrite=False)
            self.assertTrue((output / "split_manifest_v2.json").is_file())
            self.assertTrue((output / "dataset_summary.json").is_file())
            self.assertEqual(len(split_doc["splits"]["train"]), 6)
            self.assertEqual(len(split_doc["splits"]["validation"]), 2)
            self.assertEqual(len(split_doc["splits"]["test"]), 2)
            self.assertEqual(len(split_doc["splits"]["test_10m_cross_route"]), 2)
            self.assertEqual(len(split_doc["splits"]["test_7m_far"]), 2)
            self.assertEqual(len(split_doc["excluded_buffer_indices"]["buffer_1"]), 1)
            self.assertEqual(len(split_doc["excluded_buffer_indices"]["buffer_2"]), 2)
            self.assertEqual(
                [(row["run_id"], row["index"]) for row in split_doc["splits"]["test"]],
                [(row["run_id"], row["index"])
                 for row in split_doc["splits"]["test_10m_cross_route"]])
            for name, rows in split_doc["splits"].items():
                for row in rows:
                    self.assertIn("world_x_m", row)
                    self.assertIn("world_y_m", row)
                    self.assertEqual(row["route_group"],
                                     "10m" if row["run_id"] == "10m_18m" else "7m")
            verification = summary["spatial_leakage_verification"]
            self.assertTrue(verification["passed"])
            self.assertTrue(verification["checks"]["pairwise_7m_x_interval_overlap_zero"])
            self.assertTrue(verification["checks"]["buffers_excluded_from_train_validation_test"])
            self.assertEqual(summary["split_counts"]["train"]["frame_count"], 6)
            self.assertEqual(summary["excluded_buffer_counts"]["buffer_1"]["frame_count"], 1)
            self.assertEqual(summary["excluded_buffer_counts"]["buffer_2"]["frame_count"], 2)

    def test_duplicate_hash_is_rejected(self):
        rows = [
            {"image_sha256": "a" * 64, "run_id": "7m_20m", "index": 1},
            {"image_sha256": "a" * 64, "run_id": "10m_18m", "index": 1},
        ]
        duplicates = prep._duplicate_hashes({"train": [rows[0]], "test": [rows[1]]})
        self.assertEqual(len(duplicates), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)