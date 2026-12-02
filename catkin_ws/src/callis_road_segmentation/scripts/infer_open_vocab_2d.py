#!/usr/bin/env python3
"""Open-Vocabulary 2D Inference on High-Altitude 1024x1024 Nadir RGB Frames (Callis OpenVocab-3D).

Runs ClearCLIP dense ViT-B-16-quickgelu on RTX 4060 CUDA over recorded cruise RGB frames:
  - Pass 1: Extracts & saves raw L2-normalized 512-D fp16 open-vocabulary feature grids
    (`features/frame_XXXXX.npy`, [32, 32, 512]) for lossless 3D Region-Feature Table fusion.
  - Calibration: Computes flight-global per-class cosine baseline (p40) to remove CLIP's
    text-prompt offset bias without hallucinating absent classes on individual frames.
  - Pass 2: Applies edge-aware guided upsampling to 1024x1024 and writes zero-shot
    `class_ids/`, `confidence/`, `overlays/`, and `open_queries/` heatmaps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from open_vocab_encoder import (  # noqa: E402
    ClearClipDenseEncoder,
    DEFAULT_CALLIS_OPEN_PROMPTS,
    FastSamMaskPooler,
    edge_aware_upsample_logits,
)


def _parse_color(col) -> np.ndarray:
    if isinstance(col, str) and col.startswith("#") and len(col) == 7:
        return np.array([int(col[1:3], 16), int(col[3:5], 16), int(col[5:7], 16)], dtype=np.uint8)
    return np.asarray(col, dtype=np.uint8)


def _load_palette(classes_path: Path) -> np.ndarray:
    data = json.loads(classes_path.read_text(encoding="utf-8"))
    pal = np.zeros((256, 3), dtype=np.uint8)
    pal[0] = (100, 116, 139)
    for cls in data.get("classes", []):
        col = cls.get("color_rgb") or cls.get("rgb") or cls.get("color") or [128, 128, 128]
        pal[int(cls["id"])] = _parse_color(col)
    return pal


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-manifest", required=True, type=Path)
    parser.add_argument("--classes", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-name", default="ViT-B-16-quickgelu")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--tile-grid", type=int, default=2)
    parser.add_argument("--feat-grid", type=int, default=32)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.025)
    parser.add_argument("--use-fastsam", action="store_true", help="Enable FastSAM Mask-Pooling boundary sharpening")
    parser.add_argument("--fastsam-weights", default="artifacts/models/road_segmentation/FastSAM-s.pt")
    parser.add_argument("--save-overlay-every", type=int, default=15)
    args = parser.parse_args()

    src_manifest = json.loads(args.frames_manifest.read_text(encoding="utf-8"))
    frames = src_manifest["frames"][:: max(1, args.stride)]
    palette = _load_palette(args.classes)

    out_dir = args.output_dir
    for sub in ("class_ids", "confidence", "overlays", "features", "open_queries"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    print(
        f"[OpenVocab-2D] Loading ClearCLIP {args.model_name} ({args.pretrained}) "
        f"+ FastSAM={args.use_fastsam} for {len(frames)} frames...",
        flush=True,
    )
    encoder = ClearClipDenseEncoder(
        model_name=args.model_name,
        pretrained=args.pretrained,
        device="auto",
        tile_size=448,
    )
    mask_pooler = FastSamMaskPooler(weights_path=args.fastsam_weights) if args.use_fastsam else None
    cids, names, text_protos = encoder.encode_prompt_bank(DEFAULT_CALLIS_OPEN_PROMPTS)

    t0 = time.perf_counter()
    raw_sims: List[np.ndarray] = []
    feat_paths: List[Path] = []
    masks_cache: List[np.ndarray] = []

    # Pass 1: Extract dense 512-D open-vocabulary features (+ optional FastSAM masks)
    for idx, fr in enumerate(frames):
        rgb = np.asarray(Image.open(fr["image_path"]).convert("RGB"), dtype=np.uint8)
        feat_dense = encoder.encode_image_dense(
            rgb, tile_grid=args.tile_grid, out_grid_hw=(args.feat_grid, args.feat_grid)
        )
        feat_chw = feat_dense.cpu().numpy()
        masks = mask_pooler.extract_masks(rgb) if mask_pooler is not None else np.zeros((0, 1, 1), dtype=bool)
        if mask_pooler is not None and masks.shape[0] > 0:
            feat_chw = mask_pooler.pool_dense_features(feat_chw, masks, blend_alpha=0.80)
        masks_cache.append(masks)

        stem = f"frame_{idx:05d}"
        feat_path = out_dir / "features" / f"{stem}.npy"
        np.save(feat_path, np.transpose(feat_chw, (1, 2, 0)).astype(np.float16))
        feat_paths.append(feat_path)

        D, gh, gw = feat_chw.shape
        feat_t = torch.from_numpy(feat_chw).to(encoder.device, dtype=torch.float32)
        sim = torch.matmul(text_protos, feat_t.reshape(D, -1)).reshape(len(cids), gh, gw).cpu().numpy()
        raw_sims.append(sim)

    # Flight-global prompt baseline calibration (removes CLIP text-prior offset without per-frame bias)
    all_sims = np.stack(raw_sims, axis=0)  # (N, K, gh, gw)
    baselines = np.percentile(all_sims, 40.0, axis=(0, 2, 3))  # (K,)
    scales = np.maximum(np.std(all_sims, axis=(0, 2, 3)), 0.015)  # (K,)
    print(
        "[OpenVocab-2D] Global prompt baselines: "
        + ", ".join(f"{n}={b:.3f}(std={s:.3f})" for n, b, s in zip(names, baselines, scales)),
        flush=True,
    )

    # Pass 2: Edge-aware guided upsampling + FastSAM Mask-Pooling logit sharpening
    out_frames = []
    class_pixel_totals: Dict[int, int] = {int(c): 0 for c in cids}
    for idx, (fr, sim_raw, feat_path, masks) in enumerate(zip(frames, raw_sims, feat_paths, masks_cache)):
        img_path = Path(fr["image_path"])
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        H, W = rgb.shape[:2]

        sim_cal = (sim_raw - baselines[:, None, None]) / scales[:, None, None]
        sim_up = edge_aware_upsample_logits(rgb, sim_cal, (H, W))
        if mask_pooler is not None and masks.shape[0] > 0:
            sim_up = mask_pooler.pool_logits(sim_up, masks, blend_alpha=0.88)
        # Softmax on standardized logits (temp ~ 0.6)
        scaled = (sim_up - np.max(sim_up, axis=0, keepdims=True)) / 0.60
        exp_s = np.exp(scaled)
        probs = exp_s / np.maximum(np.sum(exp_s, axis=0, keepdims=True), 1e-8)

        best_ch = np.argmax(probs, axis=0)
        best_conf = np.max(probs, axis=0)
        cid_img = cids[best_ch]
        conf_u8 = np.clip(np.round(best_conf * 255.0), 0, 255).astype(np.uint8)

        stem = f"frame_{idx:05d}"
        cid_path = out_dir / "class_ids" / f"{stem}.png"
        conf_path = out_dir / "confidence" / f"{stem}.png"
        Image.fromarray(cid_img, mode="L").save(cid_path)
        Image.fromarray(conf_u8, mode="L").save(conf_path)

        for c in cids:
            class_pixel_totals[int(c)] += int(np.sum(cid_img == c))

        if args.save_overlay_every > 0 and (idx % args.save_overlay_every == 0):
            col_img = palette[cid_img]
            overlay = np.clip(0.55 * rgb.astype(np.float32) + 0.45 * col_img.astype(np.float32), 0, 255).astype(np.uint8)
            Image.fromarray(overlay, mode="RGB").save(out_dir / "overlays" / f"{stem}_overlay.png")

        out_frames.append(
            {
                "stamp_s": float(fr["stamp_s"]),
                "class_id_path": str(cid_path),
                "confidence_path": str(conf_path),
                "feature_path": str(feat_path),
                "image_path": str(img_path),
            }
        )

    elapsed = time.perf_counter() - t0
    fps = len(frames) / max(elapsed, 1e-6)
    total_px = sum(class_pixel_totals.values()) or 1
    class_pct = {str(k): round(100.0 * v / total_px, 2) for k, v in class_pixel_totals.items()}

    manifest = {
        "encoder": "ClearCLIP",
        "model_name": args.model_name,
        "pretrained": args.pretrained,
        "feature_dim": 512,
        "feature_grid": args.feat_grid,
        "tile_grid": args.tile_grid,
        "prompt_baselines": {n: round(float(b), 4) for n, b in zip(names, baselines)},
        "camera_info": src_manifest.get("camera_info", {}),
        "frame_count": len(out_frames),
        "inference_fps": round(fps, 2),
        "class_pixel_pct": class_pct,
        "frames": out_frames,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "manifest_container.json").write_text(
        json.dumps(manifest, indent=2).replace("/home/s1nyon/code/callis/", "/workspace/"),
        encoding="utf-8",
    )
    print(
        f"[OpenVocab-2D] Done {len(out_frames)} frames in {elapsed:.1f}s ({fps:.2f} FPS); class_pct={class_pct}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
