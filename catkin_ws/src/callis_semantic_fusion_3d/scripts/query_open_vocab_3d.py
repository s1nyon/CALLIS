#!/usr/bin/env python3
"""Open-Vocabulary Arbitrary Text Query Engine on Callis OpenVocab-3D Maps.

Given ANY free-form text query (e.g. "red gas station roof", "radio communication tower",
"paved asphalt road", "green trees", "parked car"), encodes the text via OpenCLIP and
scores the 3D Region-Feature Table in <5 ms, outputting:
  - Peak 3D world coordinates & top-scoring cluster bounding box (JSON)
  - A query-highlighted NPZ (`xyz`, `rgb`, `labels`, `label`) ready for holographic 3D rendering!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np
import torch

_WS_SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_WS_SRC / "callis_road_segmentation" / "scripts"))

from open_vocab_encoder import ClearClipDenseEncoder  # noqa: E402


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48] or "query"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-npz", required=True, type=Path, help="open_vocab_map.npz")
    parser.add_argument("--queries", nargs="+", required=True, help="One or more open-vocabulary text queries")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--model-name", default="ViT-B-16-quickgelu")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--top-pct", type=float, default=96.5, help="Percentile threshold for 3D target localization")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.map_npz)
    xyz = data["xyz"]
    region_index = data["region_index"]
    region_xyz = data["region_xyz"]
    region_feats = data["region_features_fp16"].astype(np.float32)  # (M, 512)
    region_obs = data["region_obs_counts"]
    valid_reg = region_obs > 0

    encoder = ClearClipDenseEncoder(model_name=args.model_name, pretrained=args.pretrained, device="auto")
    text_embs = encoder.encode_text_queries(args.queries, use_aerial_templates=True).cpu().numpy()  # (Q, 512)

    results = []
    for q_str, t_vec in zip(args.queries, text_embs):
        t0 = time.perf_counter()
        sims = region_feats @ t_vec  # (M,)
        sims_valid = sims[valid_reg]
        lo = float(np.percentile(sims_valid, 20))
        hi = float(np.percentile(sims_valid, 99.8))
        thresh = float(np.percentile(sims_valid, args.top_pct))

        # Locate peak 3D target cluster
        top_mask = valid_reg & (sims >= thresh)
        top_pts = region_xyz[top_mask]
        peak_idx = int(np.argmax(np.where(valid_reg, sims, -1e9)))
        peak_xyz = region_xyz[peak_idx].tolist()
        bbox_min = np.min(top_pts, axis=0).tolist() if top_pts.shape[0] > 0 else peak_xyz
        bbox_max = np.max(top_pts, axis=0).tolist() if top_pts.shape[0] > 0 else peak_xyz
        query_ms = (time.perf_counter() - t0) * 1000.0

        # Map normalized similarity onto all fine 0.20 m voxels for 3D holographic heatmap
        vox_sim = sims[region_index]
        vox_norm = np.clip((vox_sim - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        # Apply crisp inferno colormap, dimming low-similarity background
        u8 = (vox_norm * 255.0).astype(np.uint8)
        col = cv2.applyColorMap(u8.reshape(-1, 1), cv2.COLORMAP_INFERNO)[:, 0, ::-1]
        # Keep non-matching background dim dark-blue/slate so target glows vividly in holo!
        bg = vox_norm < 0.55
        col[bg] = (col[bg].astype(np.float32) * 0.25).astype(np.uint8)
        labels_vis = np.where(vox_sim >= thresh, np.uint8(7), np.uint8(0))

        slug = _slug(q_str)
        npz_out = args.out_dir / f"query_{slug}.npz"
        np.savez_compressed(npz_out, xyz=xyz, rgb=col, labels=labels_vis, label=labels_vis)

        entry = {
            "query": q_str,
            "query_ms": round(query_ms, 2),
            "peak_similarity": round(float(sims[peak_idx]), 4),
            "threshold_similarity": round(thresh, 4),
            "peak_xyz_m": [round(float(v), 2) for v in peak_xyz],
            "top_region_count": int(top_pts.shape[0]),
            "bbox_min_xyz_m": [round(float(v), 2) for v in bbox_min],
            "bbox_max_xyz_m": [round(float(v), 2) for v in bbox_max],
            "output_npz": str(npz_out),
        }
        results.append(entry)
        print(
            f'[OpenVocab-Query] "{q_str}" -> {query_ms:.2f} ms | peak={entry["peak_xyz_m"]} '
            f'(sim={entry["peak_similarity"]:.3f})',
            flush=True,
        )

    (args.out_dir / "open_vocab_queries.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
