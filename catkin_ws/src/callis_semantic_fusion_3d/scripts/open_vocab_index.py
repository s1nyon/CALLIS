"""Callis v2.0 OpenVocab-3D Index & V2 Sandbox Bridge (zero ROS dependency).

Provides <10 ms open-vocabulary 3D retrieval over the dual-layer Region-Feature Table
(`open_vocab_map.npz`), directly callable by:
  - `callis_semantic_sandbox` / `callis_vlm` / `callis_active_recon` (V2 Qwen active recon)
  - `open_vocab_query_node.py` (live RViz interactive query node)
  - `query_open_vocab_3d.py` (offline holographic query renderer)
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class OpenVocab3DIndex:
    """In-memory index over an OpenVocab-3D map (`open_vocab_map.npz`)."""

    def __init__(self, map_npz_path: Path) -> None:
        self.map_npz_path = Path(map_npz_path)
        data = np.load(self.map_npz_path)
        self.xyz: np.ndarray = data["xyz"].astype(np.float32)
        self.rgb: np.ndarray = data["rgb"].astype(np.uint8)
        self.labels: np.ndarray = data["labels"].astype(np.uint8)
        self.region_index: np.ndarray = data["region_index"].astype(np.uint32)
        self.region_xyz: np.ndarray = data["region_xyz"].astype(np.float32)
        self.region_feats: np.ndarray = data["region_features_fp16"].astype(np.float32)
        self.region_obs: np.ndarray = data["region_obs_counts"].astype(np.int32)
        self.valid_reg: np.ndarray = self.region_obs > 0

    @property
    def voxel_count(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def region_count(self) -> int:
        return int(self.region_feats.shape[0])

    def query_embedding(
        self,
        text_vec: np.ndarray,
        query_label: str = "query",
        top_pct: float = 97.0,
        max_highlight_points: int = 80000,
    ) -> dict:
        """Score all 3D supervoxel regions against an L2-normalized text embedding (<10 ms)."""
        t0 = time.perf_counter()
        vec = np.asarray(text_vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm

        sims = self.region_feats @ vec  # (M,)
        sims_valid = sims[self.valid_reg]
        if sims_valid.size == 0:
            return {"query": query_label, "found": False, "query_ms": 0.0}

        thresh = float(np.percentile(sims_valid, top_pct))
        peak_idx = int(np.argmax(np.where(self.valid_reg, sims, -1e9)))
        peak_xyz = self.region_xyz[peak_idx]
        peak_sim = float(sims[peak_idx])

        top_reg_mask = self.valid_reg & (sims >= thresh)
        top_reg_pts = self.region_xyz[top_reg_mask]
        # Focus bounding box on the primary spatial cluster within 35 m of the 3D peak
        near_peak = np.linalg.norm(top_reg_pts[:, :2] - peak_xyz[None, :2], axis=1) <= 35.0
        cluster_pts = top_reg_pts[near_peak] if np.any(near_peak) else top_reg_pts
        bbox_min = np.min(cluster_pts, axis=0)
        bbox_max = np.max(cluster_pts, axis=0)

        vox_sim = sims[self.region_index]
        hit_mask = vox_sim >= thresh
        hit_xyz = self.xyz[hit_mask]
        if hit_xyz.shape[0] > max_highlight_points:
            stride = max(1, hit_xyz.shape[0] // max_highlight_points)
            hit_xyz = hit_xyz[::stride]

        query_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": query_label,
            "found": True,
            "query_ms": round(query_ms, 2),
            "peak_similarity": round(peak_sim, 4),
            "threshold_similarity": round(thresh, 4),
            "peak_xyz_m": [round(float(v), 2) for v in peak_xyz],
            "bbox_min_xyz_m": [round(float(v), 2) for v in bbox_min],
            "bbox_max_xyz_m": [round(float(v), 2) for v in bbox_max],
            "top_region_count": int(top_reg_pts.shape[0]),
            "cluster_region_count": int(cluster_pts.shape[0]),
            "highlight_xyz": hit_xyz,
        }

    def query_text(self, text: str, encoder, top_pct: float = 97.0) -> dict:
        """Encode arbitrary open-vocabulary text with ClearClipDenseEncoder and query 3D map."""
        t_vec = encoder.encode_text_queries([text], use_aerial_templates=True)[0].cpu().numpy()
        return self.query_embedding(t_vec, query_label=text, top_pct=top_pct)

    def build_v2_sandbox_targets(self, queries: Sequence[str], encoder, top_pct: float = 97.5) -> List[dict]:
        """Return compact V2 Qwen/sandbox-ready 3D target localization entries (without point arrays)."""
        t_embs = encoder.encode_text_queries(list(queries), use_aerial_templates=True).cpu().numpy()
        out = []
        for q_str, vec in zip(queries, t_embs):
            res = self.query_embedding(vec, query_label=q_str, top_pct=top_pct, max_highlight_points=1)
            res.pop("highlight_xyz", None)
            out.append(res)
        return out

    def sample_map_xyz_rgb(self, max_points: int = 350000) -> Tuple[np.ndarray, np.ndarray]:
        """Deterministic uniform subsample of (xyz, rgb) for smooth 60 FPS RViz display."""
        n = self.xyz.shape[0]
        if n <= max_points:
            return self.xyz, self.rgb
        idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
        return self.xyz[idx], self.rgb[idx]
