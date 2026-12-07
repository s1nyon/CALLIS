#!/usr/bin/env python3
"""Numerical equivalence and performance benchmark tests for C++17 low-alt submap reassembly."""

from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import cpp_low_alt_submap  # noqa: E402
from keyframe_submap_store import KeyframeSubmapStore  # noqa: E402


def _make_palette() -> np.ndarray:
    pal = np.zeros((256, 3), dtype=np.uint8)
    pal[0] = (128, 128, 128)
    pal[1] = (40, 120, 240)
    pal[2] = (230, 190, 50)
    pal[3] = (50, 180, 70)
    pal[5] = (160, 90, 210)
    pal[6] = (170, 130, 80)
    pal[7] = (230, 60, 60)
    pal[8] = (100, 180, 200)
    return pal


def _sort_result_by_keys(res: dict) -> dict:
    keys = res["voxel_keys"]
    if len(keys) == 0:
        return res
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    out = dict(res)
    for k in ("xyz", "voxel_keys", "counts", "scores", "votes", "observations", "labels", "confidence", "colors"):
        out[k] = res[k][order]
    return out


class TestSubmapReassembleCpp(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(
            cpp_low_alt_submap.is_cpp_submap_available(),
            "libcallis_low_alt_submap_core.so must be compiled before running this test",
        )

    def _build_synthetic_store(self, n_chunks: int = 12, pts_per_chunk: int = 800):
        rng = np.random.default_rng(12345)
        class_ids = (1, 2, 3, 5, 6, 7, 8)
        store = KeyframeSubmapStore(
            voxel_m=0.08,
            class_ids=class_ids,
            t_lidar_camera=np.eye(4, dtype=np.float64),
            palette_256x3=_make_palette(),
            min_views=2,
            single_view_min_confidence=0.75,
            denoise_isolated=True,
            height_prior=True,
            filter_isolated_geometry=True,
            isolated_min_neighbors=2,
            isolated_coarse_scale=2,
            filter_underground_below_m=0.55,
            smooth_semantic_passes=1,
        )

        stamps = []
        positions = []
        quats = []
        chunks_snapshot = []
        for c in range(n_chunks):
            t_ns = int((c + 1) * 1_000_000_000)
            stamps.append(t_ns)
            positions.append([c * 1.5, 0.3 * np.sin(c * 0.4), 0.05 * c])
            yaw = 0.08 * c
            quats.append([0.0, 0.0, np.sin(0.5 * yaw), np.cos(0.5 * yaw)])

            # Ground road + building wall + floating road outlier + underground outlier + isolated speck
            n_ground = int(pts_per_chunk * 0.65)
            n_wall = int(pts_per_chunk * 0.30)
            n_outlier = pts_per_chunk - n_ground - n_wall

            gx = rng.uniform(-4.0, 4.0, size=n_ground)
            gy = rng.uniform(-3.0, 3.0, size=n_ground)
            gz = rng.normal(0.0, 0.05, size=n_ground)
            wx = rng.uniform(-3.0, 3.0, size=n_wall)
            wy = np.full(n_wall, 3.2) + rng.normal(0.0, 0.04, size=n_wall)
            wz = rng.uniform(0.2, 5.5, size=n_wall)
            ox = rng.uniform(-4.0, 4.0, size=n_outlier)
            oy = rng.uniform(-3.0, 3.0, size=n_outlier)
            oz = np.where(np.arange(n_outlier) % 2 == 0, -2.5, 4.2)

            xyz = np.vstack([
                np.column_stack([gx, gy, gz]),
                np.column_stack([wx, wy, wz]),
                np.column_stack([ox, oy, oz]),
            ]).astype(np.float64)
            counts = rng.integers(1, 5, size=len(xyz), dtype=np.uint32)
            scores = np.zeros((len(xyz), len(class_ids)), dtype=np.float32)
            votes = np.zeros((len(xyz), len(class_ids)), dtype=np.uint16)
            obs = np.zeros((len(xyz),), dtype=np.uint32)

            # Assign ground as road (col 0) with occasional noise, wall as building (col 1)
            for i in range(len(xyz)):
                if i < n_ground:
                    col = 0 if rng.random() > 0.05 else 3
                elif i < n_ground + n_wall:
                    col = 1 if rng.random() > 0.05 else 0
                else:
                    col = 0  # floating road -> should be suppressed by height prior
                v = int(rng.integers(0, 4))
                if v > 0:
                    votes[i, col] = v
                    scores[i, col] = float(v) * float(rng.uniform(0.55, 0.96))
                    obs[i] = v

            chunks_snapshot.append({
                "stamp_ns": t_ns,
                "xyz": xyz,
                "counts": counts,
                "scores": scores,
                "votes": votes,
                "observations": obs,
            })

        return (
            store,
            np.asarray(stamps, dtype=np.int64),
            np.asarray(positions, dtype=np.float64),
            np.asarray(quats, dtype=np.float64),
            chunks_snapshot,
        )

    def test_cpp_matches_python_numerically_all_filters_enabled(self) -> None:
        store, stamps, pos, quats, snaps = self._build_synthetic_store(n_chunks=10, pts_per_chunk=600)
        res_py = _sort_result_by_keys(
            store.reassemble(stamps, pos, quats, chunks_snapshot=snaps, backend="python")
        )
        res_cpp = _sort_result_by_keys(
            store.reassemble(stamps, pos, quats, chunks_snapshot=snaps, backend="cpp")
        )

        self.assertEqual(res_cpp["voxel_count"], res_py["voxel_count"])
        self.assertEqual(res_cpp["filtered_sparse_voxels"], res_py["filtered_sparse_voxels"])
        self.assertEqual(res_cpp["filtered_underground_voxels"], res_py["filtered_underground_voxels"])
        self.assertEqual(res_cpp["filtered_isolated_voxels"], res_py["filtered_isolated_voxels"])
        self.assertEqual(res_cpp["height_prior_suppressed"], res_py["height_prior_suppressed"])
        self.assertEqual(res_cpp["denoised_voxels"], res_py["denoised_voxels"])
        self.assertEqual(res_cpp["smoothed_voxels"], res_py["smoothed_voxels"])

        np.testing.assert_array_equal(res_cpp["voxel_keys"], res_py["voxel_keys"])
        np.testing.assert_allclose(res_cpp["xyz"], res_py["xyz"], atol=1e-9, rtol=1e-9)
        np.testing.assert_array_equal(res_cpp["counts"], res_py["counts"])
        np.testing.assert_allclose(res_cpp["scores"], res_py["scores"], atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(res_cpp["votes"], res_py["votes"])
        np.testing.assert_array_equal(res_cpp["observations"], res_py["observations"])
        np.testing.assert_array_equal(res_cpp["labels"], res_py["labels"])
        np.testing.assert_allclose(res_cpp["confidence"], res_py["confidence"], atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(res_cpp["colors"], res_py["colors"])

    def test_empty_chunks_handled_cleanly(self) -> None:
        out = cpp_low_alt_submap.reassemble_chunks_cpp(
            [], [], [], [], [], [],
            voxel_m=0.08,
            class_ids=(1, 2, 3, 5, 6, 7, 8),
            palette_256x3=_make_palette(),
            total_chunk_count=0,
        )
        self.assertEqual(out["voxel_count"], 0)
        self.assertEqual(out["filtered_underground_voxels"], 0)
        self.assertEqual(out["xyz"].shape, (0, 3))

    def test_large_scale_speedup_benchmark(self) -> None:
        # 500k raw voxels across 100 chunks: C++ must beat Python substantially
        store, stamps, pos, quats, snaps = self._build_synthetic_store(n_chunks=80, pts_per_chunk=6000)

        t0 = time.perf_counter()
        res_py = store.reassemble(stamps, pos, quats, chunks_snapshot=snaps, backend="python")
        py_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        res_cpp = store.reassemble(stamps, pos, quats, chunks_snapshot=snaps, backend="cpp")
        cpp_ms = (time.perf_counter() - t1) * 1000.0

        self.assertEqual(res_cpp["voxel_count"], res_py["voxel_count"])
        speedup = py_ms / max(cpp_ms, 1e-3)
        print(
            f"\n[benchmark] 480k raw -> {res_cpp['voxel_count']:,} merged voxels: "
            f"Python={py_ms:.1f} ms vs C++17={cpp_ms:.1f} ms ({speedup:.1f}x speedup)"
        )
        self.assertGreater(speedup, 4.0)


if __name__ == "__main__":
    unittest.main()
