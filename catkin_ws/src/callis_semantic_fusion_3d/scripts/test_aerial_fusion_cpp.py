#!/usr/bin/env python3
"""Unit & parity tests for the C++17 high-altitude sliding-window 3D semantic fusion core."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import unittest

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PKG_SRC = _SCRIPTS_DIR.parent / "src"
for p in (str(_SCRIPTS_DIR), str(_PKG_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from aerial_semantic_fusion import HighAltSlidingWindowFusion, TRAINABLE_IDS, _pack_voxel_keys  # noqa: E402
from callis_semantic_fusion_3d.cpp_aerial_fusion import (  # noqa: E402
    CppHighAltSlidingWindowFusion,
    find_aerial_fusion_library,
)


class _DummyPose:
    def __init__(self, pos_enu: np.ndarray, rot_eb: np.ndarray) -> None:
        self.pos_enu = np.asarray(pos_enu, dtype=np.float64)
        self.rot_eb = np.asarray(rot_eb, dtype=np.float64)


def _default_palette() -> dict:
    return {
        0: np.array([100, 116, 139], dtype=np.uint8),
        1: np.array([45, 165, 255], dtype=np.uint8),
        2: np.array([255, 185, 45], dtype=np.uint8),
        3: np.array([52, 211, 153], dtype=np.uint8),
        5: np.array([244, 114, 182], dtype=np.uint8),
        6: np.array([148, 163, 184], dtype=np.uint8),
        7: np.array([56, 189, 248], dtype=np.uint8),
        8: np.array([251, 113, 133], dtype=np.uint8),
    }


def _nadir_camera_R_base_cam() -> np.ndarray:
    # Base FLU -> Nadir camera optical (+Z down = -Z_base, +X right = -Y_base, +Y back = -X_base)
    return np.array(
        [
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )


def _index_by_voxel_key(result: dict, voxel_m: float) -> dict:
    xyz = result["xyz"]
    ijk = np.floor(xyz.astype(np.float64) / voxel_m).astype(np.int64)
    keys = _pack_voxel_keys(ijk[:, 0], ijk[:, 1], ijk[:, 2])
    out = {}
    for idx, k in enumerate(keys):
        out[int(k)] = idx
    return out


class TestAerialFusionCpp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        lib = find_aerial_fusion_library()
        if lib is None:
            raise unittest.SkipTest("libcallis_aerial_fusion_core.so not built")
        cls.lib_path = str(lib)

    def test_parity_with_python_reference(self) -> None:
        """C++17 core matches Python vectorized reference voxel-for-voxel."""
        rng = np.random.default_rng(20261202)
        voxel_m = 0.20

        py_eng = HighAltSlidingWindowFusion(voxel_m=voxel_m)
        cpp_eng = CppHighAltSlidingWindowFusion(voxel_m=voxel_m, lib_path=self.lib_path)

        # Build two-layer scene: ground plane around z=0 and roof overhang at z=12 (tests z-buffer occlusion)
        # spanning negative & positive chunks across (-45..+45, -45..+45).
        gx, gy = np.meshgrid(np.linspace(-38.0, 38.0, 60), np.linspace(-38.0, 38.0, 60))
        ground_pts = np.column_stack([gx.ravel(), gy.ravel(), rng.normal(0.0, 0.03, gx.size)])
        rx, ry = np.meshgrid(np.linspace(-8.03, 7.97, 81), np.linspace(-8.03, 7.97, 81))
        roof_pts = np.column_stack([rx.ravel(), ry.ravel(), np.full(rx.size, 12.03)])
        scan = np.vstack([ground_pts, roof_pts])

        # Insert twice to exercise centroid accumulation
        py_eng.insert_world_scan(scan, np.array([0.0, 0.0]))
        cpp_eng.insert_world_scan(scan, np.array([0.0, 0.0]))
        scan2 = scan + rng.normal(0.0, 0.01, scan.shape)
        py_eng.insert_world_scan(scan2, np.array([2.0, 0.0]))
        cpp_eng.insert_world_scan(scan2, np.array([2.0, 0.0]))

        R_base_cam = _nadir_camera_R_base_cam()
        t_base_cam = np.array([0.055, 0.0, -0.18], dtype=np.float64)
        W, H = 512, 512
        K = np.array([[360.0, 0.0, 256.0], [0.0, 360.0, 256.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        # Synthetic class image: roads (1), buildings (2), vegetation (3), non-trainable (0, 4, 255)
        cid_img = np.full((H, W), 3, dtype=np.uint8)
        cid_img[:, 220:292] = 1
        cid_img[210:302, 210:302] = 2
        cid_img[:30, :] = 0
        cid_img[-30:, :] = 4
        cid_img[:, :20] = 255

        conf_img = np.full((H, W), 0.85, dtype=np.float32)
        conf_img[30:60, :] = 0.20  # below min_confidence=0.35

        # Fuse 3 slightly shifted views
        for dx in (-4.0, 0.0, 4.0):
            pose = _DummyPose([dx, 0.0, 105.0], np.eye(3))
            u_py = py_eng.fuse_rgb_frame(pose, R_base_cam, t_base_cam, K, cid_img, conf_img)
            u_cpp = cpp_eng.fuse_rgb_frame(pose, R_base_cam, t_base_cam, K, cid_img, conf_img)
            # Minor rounding tie difference at exact *.5 pixel boundaries is at most a tiny fraction
            self.assertAlmostEqual(u_cpp, u_py, delta=max(5, int(0.005 * max(u_py, 1))))

        pal = _default_palette()
        res_py = py_eng.finalize(pal)
        res_cpp = cpp_eng.finalize(pal)

        self.assertEqual(res_cpp["xyz"].shape[0], res_py["xyz"].shape[0])
        idx_py = _index_by_voxel_key(res_py, voxel_m)
        idx_cpp = _index_by_voxel_key(res_cpp, voxel_m)
        self.assertEqual(set(idx_cpp.keys()), set(idx_py.keys()))

        matched_labels = 0
        max_xyz_diff = 0.0
        for k, ip in idx_py.items():
            ic = idx_cpp[k]
            diff = float(np.max(np.abs(res_cpp["xyz"][ic] - res_py["xyz"][ip])))
            max_xyz_diff = max(max_xyz_diff, diff)
            self.assertEqual(int(res_cpp["point_counts"][ic]), int(res_py["point_counts"][ip]))
            if int(res_cpp["labels"][ic]) == int(res_py["labels"][ip]):
                matched_labels += 1

        self.assertLess(max_xyz_diff, 1e-4)
        label_agreement = matched_labels / max(1, len(idx_py))
        self.assertGreater(label_agreement, 0.998)

        # Verify roof occluded underlying ground voxels: ground under roof center should remain Unknown (0)
        xyz_cpp = res_cpp["xyz"]
        under_roof_ground = (
            (np.abs(xyz_cpp[:, 0]) < 3.0)
            & (np.abs(xyz_cpp[:, 1]) < 3.0)
            & (xyz_cpp[:, 2] < 2.0)
        )
        self.assertTrue(np.any(under_roof_ground))
        self.assertTrue(np.all(res_cpp["labels"][under_roof_ground] == 0))

    def test_sliding_window_eviction_and_frozen_chunk_streaming(self) -> None:
        """Flying >400 m bounds active voxels and streams frozen chunks for Stage H3."""
        cpp_eng = CppHighAltSlidingWindowFusion(
            voxel_m=0.50,
            chunk_size_m=40.0,
            active_window_radius_m=120.0,
            lib_path=self.lib_path,
        )
        total_evicted = 0
        streamed_chunks = []
        for step in range(15):
            ux = step * 40.0
            xs = np.linspace(ux - 15.0, ux + 15.0, 20)
            ys = np.linspace(-15.0, 15.0, 20)
            gx, gy = np.meshgrid(xs, ys)
            pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
            ev = cpp_eng.insert_world_scan(pts, np.array([ux, 0.0]))
            total_evicted += ev
            if ev > 0:
                streamed_chunks.extend(cpp_eng.pop_frozen_chunks())

        st = cpp_eng.stats()
        self.assertGreater(total_evicted, 0)
        self.assertEqual(len(streamed_chunks), total_evicted)
        self.assertEqual(st["frozen_chunks"], 0)  # all popped for streaming
        self.assertLess(st["active_chunks"], 12)  # strictly bounded by sliding window
        for ch in streamed_chunks:
            self.assertGreater(ch["xyz"].shape[0], 0)
            self.assertEqual(ch["xyz"].shape[1], 3)
            self.assertEqual(ch["class_scores"].shape[1], len(TRAINABLE_IDS))

    def test_nan_and_edge_guards(self) -> None:
        cpp_eng = CppHighAltSlidingWindowFusion(lib_path=self.lib_path)
        bad_pts = np.array(
            [[np.nan, 0.0, 0.0], [0.0, np.inf, 0.0], [1.0, 2.0, 3.0]],
            dtype=np.float64,
        )
        cpp_eng.insert_world_scan(bad_pts, np.array([0.0, 0.0]))
        self.assertEqual(cpp_eng.stats()["active_voxels"], 1)

        # Pop on empty returns []
        self.assertEqual(cpp_eng.pop_frozen_chunks(), [])
        cpp_eng.reset()
        self.assertEqual(cpp_eng.stats()["active_voxels"], 0)

    def test_realtime_10hz_latency_stress(self) -> None:
        """Stress test: 500k active voxels + 1024x1024 RGB must run well below 100 ms."""
        rng = np.random.default_rng(7)
        cpp_eng = CppHighAltSlidingWindowFusion(voxel_m=0.20, lib_path=self.lib_path)

        # Populate ~500k unique voxels in active window
        pts = np.column_stack([
            rng.uniform(-90.0, 90.0, 600_000),
            rng.uniform(-90.0, 90.0, 600_000),
            rng.uniform(-1.0, 15.0, 600_000),
        ]).astype(np.float32)
        cpp_eng.insert_world_scan(pts, np.array([0.0, 0.0]))
        self.assertGreater(cpp_eng.stats()["active_voxels"], 400_000)

        R_wc = _nadir_camera_R_base_cam()
        t_wc = np.array([0.0, 0.0, 105.0], dtype=np.float64)
        K = np.array([[724.0, 0.0, 512.0], [0.0, 724.0, 512.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        cid_img = np.ones((1024, 1024), dtype=np.uint8)
        conf_img = np.full((1024, 1024), 0.9, dtype=np.float32)

        times_ms = []
        for _ in range(10):
            t0 = time.perf_counter()
            updated = cpp_eng.fuse_rgb_frame_wc(R_wc, t_wc, K, cid_img, conf_img)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertGreater(updated, 100_000)

        p95_ms = float(np.percentile(times_ms, 95))
        print(f"[StressTest] active_voxels={cpp_eng.stats()['active_voxels']} fuse P95={p95_ms:.2f} ms")
        self.assertLess(p95_ms, 50.0)


if __name__ == "__main__":
    unittest.main()
