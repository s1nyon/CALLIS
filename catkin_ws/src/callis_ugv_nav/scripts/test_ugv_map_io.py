#!/usr/bin/env python3
"""Unit tests for callis_ugv_nav.map_io and callis_ugv_nav.ros_helpers."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_PKG_DIR = Path(__file__).resolve().parents[1]
_WS_SRC = _PKG_DIR.parent
for _p in (_PKG_DIR / "src", _WS_SRC / "callis_core" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from callis_core.geometry import pack_semantic_points_bytes  # noqa: E402
from callis_core.taxonomy import load_taxonomy  # noqa: E402
from callis_ugv_nav.map_io import (  # noqa: E402
    _export_outputs,
    load_static_map_npz,
    parse_goal_arg,
    unpack_semantic_pointcloud2,
)
from callis_ugv_nav.ros_helpers import (  # noqa: E402
    _occupancy_data,
    _parse_command_text,
    _parse_mission_text,
    _pose_xyyaw_from_msg,
    _summarize_localization_stats,
)


def _pf(name: str, offset: int, datatype: int) -> SimpleNamespace:
    return SimpleNamespace(name=name, offset=offset, datatype=datatype, count=1)


class TestUgvMapIoAndHelpers(unittest.TestCase):
    def test_parse_goal_arg(self) -> None:
        self.assertEqual(parse_goal_arg("42, 44.5"), (42.0, 44.5))
        self.assertEqual(parse_goal_arg("[1.5 -2.5]"), (1.5, -2.5))
        self.assertIsNone(parse_goal_arg(""))
        self.assertIsNone(parse_goal_arg("nan,1.0"))
        self.assertIsNone(parse_goal_arg("only_one"))

    def test_load_static_map_npz_filters_nonfinite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = os.path.join(tmp, "map.npz")
            pts = np.array(
                [[1.0, 2.0, 0.1], [np.nan, 0.0, 0.0], [3.0, 4.0, 0.2]],
                dtype=np.float32,
            )
            lbls = np.array([1, 2, 5], dtype=np.uint8)
            np.savez(npz_path, points=pts, labels=lbls)
            xyz, out_lbls = load_static_map_npz(npz_path)
            self.assertEqual(xyz.shape, (2, 3))
            np.testing.assert_array_equal(out_lbls, np.array([1, 5], dtype=np.uint8))

    def test_unpack_semantic_pointcloud2_canonical_16byte_label(self) -> None:
        xyz_in = np.array([[1.0, 2.0, 0.5], [3.0, -1.0, 0.0]], dtype=np.float32)
        lbl_in = np.array([1, 7], dtype=np.uint8)
        raw = pack_semantic_points_bytes(xyz_in, lbl_in)
        msg = SimpleNamespace(
            fields=[
                _pf("x", 0, 7),
                _pf("y", 4, 7),
                _pf("z", 8, 7),
                _pf("label", 12, 2),
            ],
            data=raw,
            width=2,
            height=1,
            point_step=16,
            row_step=32,
            is_bigendian=False,
        )
        xyz, labels = unpack_semantic_pointcloud2(msg)
        np.testing.assert_allclose(xyz, xyz_in, atol=1e-6)
        np.testing.assert_array_equal(labels, lbl_in)

    def test_unpack_semantic_pointcloud2_rgb_fallback_uses_core_taxonomy(self) -> None:
        tax = load_taxonomy()
        road_rgb = tax.color_rgb(1)
        bldg_rgb = tax.color_rgb(2)
        dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
        arr = np.zeros(2, dtype=dtype)
        arr["x"] = [0.0, 1.0]
        arr["y"] = [0.0, 2.0]
        arr["z"] = [0.0, 0.5]
        arr["rgb"] = [
            (road_rgb[0] << 16) | (road_rgb[1] << 8) | road_rgb[2],
            (bldg_rgb[0] << 16) | (bldg_rgb[1] << 8) | bldg_rgb[2],
        ]
        msg = SimpleNamespace(
            fields=[
                _pf("x", 0, 7),
                _pf("y", 4, 7),
                _pf("z", 8, 7),
                _pf("rgb", 12, 6),
            ],
            data=arr.tobytes(),
            width=2,
            height=1,
            point_step=16,
            row_step=32,
            is_bigendian=False,
        )
        _, labels = unpack_semantic_pointcloud2(msg)
        np.testing.assert_array_equal(labels, np.array([1, 2], dtype=np.uint8))

    def test_ros_helpers_parsers_and_export(self) -> None:
        pose_msg = SimpleNamespace(
            pose=SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=3.0, y=-4.0),
                    orientation=SimpleNamespace(
                        x=0.0, y=0.0, z=math.sin(0.25), w=math.cos(0.25)
                    ),
                )
            )
        )
        xyyaw = _pose_xyyaw_from_msg(pose_msg)
        self.assertIsNotNone(xyyaw)
        assert xyyaw is not None
        self.assertAlmostEqual(xyyaw[0], 3.0)
        self.assertAlmostEqual(xyyaw[1], -4.0)
        self.assertAlmostEqual(xyyaw[2], 0.5, places=6)

        self.assertEqual(_parse_mission_text('{"goal_xy": [10, 20]}'), "10.0,20.0")
        self.assertEqual(_parse_command_text('{"action": "stop"}'), "stop")
        stats = _summarize_localization_stats({"reg_attempts": 10, "reg_rejected": 2, "locked": True})
        self.assertAlmostEqual(stats["reg_reject_ratio"], 0.2)

        grid = SimpleNamespace(cost=np.array([[-1, 0], [50, 120]], dtype=np.int16))
        self.assertEqual(_occupancy_data(grid), [-1, 0, 50, 100])

        with tempfile.TemporaryDirectory() as tmp:
            coord = SimpleNamespace(get_status=lambda: {"state": "ARRIVED"})
            files = _export_outputs(
                tmp,
                coord,
                [["2026-12-10T00:00:00", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "ACTIVE", "move_base"]],
                [["2026-12-10T00:00:00", 1, 0, 0.0, 0.0, 0.0]],
                config_path="ugv_nav.yaml",
                static_map_path=None,
                started_wall=1.0,
                elapsed_s=2.0,
                pose_source="reg",
                rate_hz=10.0,
            )
            self.assertTrue(os.path.isfile(files["summary"]))
            summary = json.loads(Path(files["summary"]).read_text(encoding="utf-8"))
            self.assertEqual(summary["status"]["state"], "ARRIVED")


if __name__ == "__main__":
    unittest.main()
