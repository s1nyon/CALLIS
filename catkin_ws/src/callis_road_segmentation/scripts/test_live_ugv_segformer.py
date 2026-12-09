#!/usr/bin/env python3
"""Unit tests for the ROS-free core of live_ugv_segformer.py.

The synthetic tests never load model weights.  The final integration test is
skipped automatically unless the official SegFormer-B0 Cityscapes snapshot is
already present in the local HuggingFace cache.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import live_ugv_segformer as live  # noqa: E402


class _RawImage:
    """Minimal duck-typed sensor_msgs/Image replacement."""

    def __init__(
        self,
        height: int,
        width: int,
        encoding: str,
        data: bytes,
        *,
        step: int | None = None,
        is_bigendian: int = 0,
    ) -> None:
        self.height = height
        self.width = width
        self.encoding = encoding
        self.data = data
        self.step = step if step is not None else width * (
            4 if encoding in ("rgba8", "bgra8") else 3 if encoding in ("rgb8", "bgr8") else 1
        )
        self.is_bigendian = is_bigendian


class BuildCityscapesLutTest(unittest.TestCase):
    def test_default_mapping(self) -> None:
        lut = live.build_cityscapes_lut()
        self.assertEqual(lut.shape, (19,))
        self.assertEqual(lut.dtype, np.uint8)

        self.assertEqual(int(lut[0]), 1)     # road
        self.assertEqual(int(lut[1]), 5)     # sidewalk
        self.assertEqual(int(lut[2]), 2)     # building
        self.assertEqual(int(lut[3]), 2)     # wall -> building
        self.assertEqual(int(lut[8]), 3)     # vegetation
        self.assertEqual(int(lut[9]), 6)     # terrain
        self.assertEqual(int(lut[10]), 255)  # sky -> ignore
        for cityscapes_id in range(13, 19):
            self.assertEqual(int(lut[cityscapes_id]), 7)  # vehicles

    def test_explicit_mapping_override(self) -> None:
        mapping = {
            "0": 1,
            "1": 5,
            "2": 2,
            "3": 2,
            "8": 3,
            "9": 6,
            "10": "sky",
            **{str(cid): 7 for cid in range(13, 19)},
        }
        lut = live.build_cityscapes_lut(mapping)
        self.assertEqual(int(lut[0]), 1)
        self.assertEqual(int(lut[10]), 255)
        self.assertEqual(int(lut[18]), 7)

    def test_sequence_mapping(self) -> None:
        mapping = [1, 5, 2, 2, 8, 8, 8, 8, 3, 6, 255, 8, 8, 7, 7, 7, 7, 7, 7]
        lut = live.build_cityscapes_lut(mapping)
        np.testing.assert_array_equal(lut, np.asarray(mapping, dtype=np.uint8))

    def test_bad_sequence_length_rejected(self) -> None:
        with self.assertRaises(ValueError):
            live.build_cityscapes_lut([1, 2, 3])


class ProbabilityAggregationTest(unittest.TestCase):
    def _engine(self) -> live.SegFormerSegmentationEngine:
        return live.SegFormerSegmentationEngine(
            model=None,
            processor=None,
            device="cpu",
            lut=live.build_cityscapes_lut(),
            palette=live.build_palette(),
        )

    def test_building_and_wall_are_summed_before_argmax(self) -> None:
        # Road has the single largest logit, but building + wall together have
        # the larger aggregate probability.  Argmax must return building (2).
        logits = torch.zeros(1, 19, 2, 2)
        logits[:, 0] = 5.0      # road
        logits[:, 2] = 4.7      # building
        logits[:, 3] = 4.7      # wall

        class_ids, confidence = self._engine()._logits_to_class_confidence(logits)
        self.assertEqual(class_ids.shape, (2, 2))
        self.assertEqual(confidence.shape, (2, 2))
        self.assertTrue(np.all(class_ids == 2))

        probs = torch.softmax(logits, dim=1)
        expected = float((probs[0, 2] + probs[0, 3]).mean().item())
        expected_u8 = int(round(expected * 255.0))
        self.assertTrue(np.all(confidence == expected_u8))

    def test_sky_wins_as_ignore_not_building_or_road(self) -> None:
        logits = torch.zeros(1, 19, 4, 4)
        logits[:, 10] = 12.0  # sky dominates everything
        class_ids, confidence = self._engine()._logits_to_class_confidence(logits)
        self.assertTrue(np.all(class_ids == live.IGNORE_ID))
        self.assertTrue(np.all(confidence > 0))

    def test_vehicle_classes_are_aggregated(self) -> None:
        logits = torch.zeros(1, 19, 1, 1)
        for cityscapes_id in range(13, 19):
            logits[:, cityscapes_id] = 3.0
        logits[:, 0] = 4.0  # road should lose to the summed vehicle mass
        class_ids, _ = self._engine()._logits_to_class_confidence(logits)
        self.assertEqual(int(class_ids[0, 0]), 7)

    def test_accepts_unbatched_numpy_logits(self) -> None:
        logits = np.zeros((19, 2, 2), dtype=np.float32)
        logits[9] = 10.0  # terrain
        class_ids, confidence = self._engine()._logits_to_class_confidence(logits)
        self.assertTrue(np.all(class_ids == 6))
        self.assertEqual(confidence.dtype, np.uint8)

    def test_invalid_logit_shape_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._engine()._logits_to_class_confidence(torch.zeros(1, 18, 2, 2))


class PaletteAndOverlayTest(unittest.TestCase):
    def test_palette_from_class_definitions(self) -> None:
        palette = live.build_palette(
            [
                {"id": 1, "name": "road", "color": [10, 20, 30]},
                {"id": 2, "name": "building", "color": "#0a141e"},
                {"id": 3, "name": "vegetation", "rgb": [0.1, 0.2, 0.3]},
            ]
        )
        self.assertEqual(palette.shape, (256, 3))
        self.assertEqual(palette[1].tolist(), [10, 20, 30])
        self.assertEqual(palette[2].tolist(), [10, 20, 30])
        # 0.1/0.2/0.3 are normalized floats -> rounded 8-bit values.
        self.assertEqual(palette[3].tolist(), [26, 51, 77])

    def test_palette_mapping_input(self) -> None:
        palette = live.build_palette({7: (1, 2, 3), "road": (4, 5, 6)})
        self.assertEqual(palette[7].tolist(), [1, 2, 3])
        self.assertEqual(palette[1].tolist(), [4, 5, 6])

    def test_overlay_is_half_blend_and_preserves_ignore(self) -> None:
        engine = live.SegFormerSegmentationEngine(
            model=None,
            processor=None,
            device="cpu",
            lut=live.build_cityscapes_lut(),
            palette=live.build_palette({1: (10, 20, 30)}),
        )
        rgb = np.asarray(
            [
                [[100, 150, 200], [7, 8, 9]],
                [[255, 0, 1], [40, 80, 120]],
            ],
            dtype=np.uint8,
        )
        class_ids = np.asarray([[1, 255], [2, 1]], dtype=np.uint8)

        overlay = engine.render_overlay(rgb, class_ids)
        self.assertEqual(overlay.dtype, np.uint8)
        self.assertEqual(overlay.shape, rgb.shape)
        self.assertEqual(overlay[0, 0].tolist(), [55, 85, 115])
        self.assertEqual(overlay[0, 1].tolist(), [7, 8, 9])  # ignore unchanged
        self.assertEqual(overlay[1, 1].tolist(), [25, 50, 75])

    def test_overlay_shape_validation(self) -> None:
        engine = live.SegFormerSegmentationEngine(
            model=None,
            processor=None,
            device="cpu",
            lut=live.build_cityscapes_lut(),
            palette=live.build_palette(),
        )
        with self.assertRaises(ValueError):
            engine.render_overlay(np.zeros((2, 2, 3), np.uint8), np.zeros((3, 3), np.uint8))


class RawImageDecodingTest(unittest.TestCase):
    def test_rgb8(self) -> None:
        pixels = np.asarray(
            [
                [[255, 0, 0], [0, 255, 0]],
                [[0, 0, 255], [10, 20, 30]],
            ],
            dtype=np.uint8,
        )
        message = _RawImage(2, 2, "rgb8", pixels.tobytes())
        decoded = live.decode_ros_image(message)
        np.testing.assert_array_equal(decoded, pixels)

    def test_bgr8_is_converted_to_rgb(self) -> None:
        bgr = np.asarray(
            [
                [[255, 0, 0], [0, 255, 0]],
                [[0, 0, 255], [30, 20, 10]],
            ],
            dtype=np.uint8,
        )
        expected_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        message = _RawImage(2, 2, "bgr8", bgr.tobytes())
        decoded = live.decode_ros_image(message)
        np.testing.assert_array_equal(decoded, expected_rgb)

    def test_rgb8_honours_row_step_padding(self) -> None:
        width, height = 2, 2
        step = width * 3 + 4
        raw_rows = []
        for row in range(height):
            row_data = bytearray(step)
            row_data[0:6] = bytes([row * 10, row * 10 + 1, row * 10 + 2,
                                   row * 10 + 3, row * 10 + 4, row * 10 + 5])
            raw_rows.append(bytes(row_data))
        message = _RawImage(height, width, "rgb8", b"".join(raw_rows), step=step)
        decoded = live.decode_ros_image(message)
        self.assertEqual(decoded.shape, (2, 2, 3))
        self.assertEqual(decoded[1, 0].tolist(), [10, 11, 12])
        self.assertEqual(decoded[1, 1].tolist(), [13, 14, 15])

    def test_unsupported_encoding_rejected(self) -> None:
        message = _RawImage(1, 1, "32FC1", b"\x00" * 4)
        with self.assertRaises(ValueError):
            live.decode_ros_image(message)

    def test_compressed_message_decode(self) -> None:
        bgr = np.asarray([[[0, 0, 255], [0, 255, 0]]], dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", bgr)
        self.assertTrue(ok)

        class _Compressed:
            format = "png"
            data = encoded.tobytes()

        decoded = live.decode_ros_image(_Compressed())
        expected = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(decoded, expected)


def _cached_checkpoint_available() -> bool:
    model_dir = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--nvidia--segformer-b0-finetuned-cityscapes-1024-1024"
    )
    if not model_dir.is_dir():
        return False
    snapshots = model_dir / "snapshots"
    if not snapshots.is_dir():
        return False
    for snapshot in snapshots.iterdir():
        if (snapshot / "config.json").is_file():
            return True
    return False


@unittest.skipUnless(
    _cached_checkpoint_available(),
    "cached nvidia/segformer-b0-finetuned-cityscapes-1024-1024 is not present",
)
class CachedCheckpointIntegrationTest(unittest.TestCase):
    def test_480x640_rgb_inference(self) -> None:
        height, width = 480, 640
        yy, xx = np.mgrid[0:height, 0:width]
        rgb = np.stack(
            [
                (xx * 255 // max(1, width - 1)),
                (yy * 255 // max(1, height - 1)),
                ((xx + yy) * 255 // max(1, width + height - 2)),
            ],
            axis=-1,
        ).astype(np.uint8)

        engine = live.SegFormerSegmentationEngine.from_checkpoint(
            model_id=live.DEFAULT_MODEL_ID,
            device="auto",
            threads=2,
            infer_height=384,
            infer_width=512,
            lut=live.build_cityscapes_lut(),
            palette=live.build_palette(),
        )
        result = engine.segment(rgb)

        self.assertEqual(set(result), {"class_ids", "confidence", "overlay", "latency_ms"})
        self.assertEqual(result["class_ids"].shape, (height, width))
        self.assertEqual(result["confidence"].shape, (height, width))
        self.assertEqual(result["overlay"].shape, (height, width, 3))
        self.assertEqual(result["class_ids"].dtype, np.uint8)
        self.assertEqual(result["confidence"].dtype, np.uint8)
        self.assertEqual(result["overlay"].dtype, np.uint8)
        self.assertGreaterEqual(result["latency_ms"], 0.0)

        valid_ids = {1, 2, 3, 5, 6, 7, 8, 255}
        found_ids = {int(value) for value in np.unique(result["class_ids"])}
        self.assertTrue(found_ids.issubset(valid_ids), f"Unexpected IDs: {found_ids - valid_ids}")

        ignore_mask = result["class_ids"] == live.IGNORE_ID
        if np.any(ignore_mask):
            np.testing.assert_array_equal(
                result["overlay"][ignore_mask], rgb[ignore_mask]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)