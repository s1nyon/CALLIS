#!/usr/bin/env python3
"""Unit tests for Callis v2.0 OpenVocab-3D Region-Feature Table & Index."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))

from open_vocab_index import OpenVocab3DIndex  # noqa: E402


class TestOpenVocab3DIndex(unittest.TestCase):
    def test_region_feature_query_localization(self) -> None:
        rng = np.random.default_rng(7)
        # Synthetic 3D scene with 3 distinct semantic regions (dim=16)
        n_reg = 40
        dim = 16
        reg_xyz = np.column_stack(
            (np.linspace(0.0, 80.0, n_reg), np.zeros(n_reg), np.zeros(n_reg))
        ).astype(np.float32)
        reg_feats = rng.normal(0.0, 0.1, size=(n_reg, dim)).astype(np.float32)

        # Make region #25 at x=51m, z=35m strongly match target vector e_0 (e.g. "radio tower")
        reg_xyz[25] = np.array([51.0, -10.0, 35.0], dtype=np.float32)
        target_vec = np.zeros(dim, dtype=np.float32)
        target_vec[0] = 1.0
        reg_feats[25] = target_vec
        reg_feats /= np.maximum(np.linalg.norm(reg_feats, axis=1, keepdims=True), 1e-6)

        # Assign 10 fine voxels per region
        reg_idx = np.repeat(np.arange(n_reg, dtype=np.uint32), 10)
        xyz = reg_xyz[reg_idx] + rng.normal(0.0, 0.2, size=(n_reg * 10, 3)).astype(np.float32)
        rgb = np.full((n_reg * 10, 3), 120, dtype=np.uint8)
        labels = np.ones(n_reg * 10, dtype=np.uint8)
        obs = np.full(n_reg, 5, dtype=np.int32)

        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "open_vocab_map.npz"
            np.savez_compressed(
                npz_path,
                xyz=xyz,
                rgb=rgb,
                labels=labels,
                label=labels,
                region_index=reg_idx,
                region_xyz=reg_xyz,
                region_features_fp16=reg_feats.astype(np.float16),
                region_obs_counts=obs,
            )
            idx = OpenVocab3DIndex(npz_path)
            res = idx.query_embedding(target_vec, query_label="radio tower", top_pct=95.0)
            self.assertTrue(res["found"])
            self.assertAlmostEqual(res["peak_xyz_m"][0], 51.0, places=1)
            self.assertAlmostEqual(res["peak_xyz_m"][2], 35.0, places=1)
            self.assertGreater(res["peak_similarity"], 0.95)
            self.assertLess(res["query_ms"], 50.0)


if __name__ == "__main__":
    unittest.main()
