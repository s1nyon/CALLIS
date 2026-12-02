#!/usr/bin/env python3
"""GPU semantic inference for high-altitude 1024x1024 nadir RGB frames (Callis v2.0 Stage H2).

Supports full-frame and overlapping tiled multi-scale inference with Callis
Semantic U-Net v2 (RTX 4060 CUDA), outputting per-frame class_id PNGs,
confidence PNGs, probability NPZs, visual overlay PNGs, and a manifest JSON
for `callis_semantic_fusion_3d/scripts/aerial_semantic_fusion.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from unet_inference import load_checkpoint  # noqa: E402


def _load_palette(classes_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = json.loads(classes_path.read_text(encoding="utf-8"))
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[0] = (100, 116, 139)
    train_ids = []
    for cls in data.get("classes", []):
        cid = int(cls["id"])
        rgb = cls.get("color_rgb") or cls.get("rgb") or cls.get("color") or [128, 128, 128]
        palette[cid] = np.asarray(rgb, dtype=np.uint8)
        if cls.get("train_index") is not None:
            train_ids.append((int(cls["train_index"]), cid))
    train_ids.sort(key=lambda kv: kv[0])
    sem_ids = np.array([cid for _, cid in train_ids], dtype=np.uint8)
    return palette, sem_ids


def _tile_boxes(H: int, W: int, grid: int, overlap: float = 0.25) -> List[Tuple[int, int, int, int]]:
    if grid <= 1:
        return [(0, 0, H, W)]
    step_h = int(round(H / grid))
    step_w = int(round(W / grid))
    pad_h = int(round(step_h * overlap))
    pad_w = int(round(step_w * overlap))
    boxes = []
    for r in range(grid):
        for c in range(grid):
            y0 = max(0, r * step_h - pad_h)
            x0 = max(0, c * step_w - pad_w)
            y1 = min(H, (r + 1) * step_h + pad_h)
            x1 = min(W, (c + 1) * step_w + pad_w)
            boxes.append((y0, x0, y1, x1))
    return boxes


@torch.no_grad()
def _predict_probs_tiled(
    model: torch.nn.Module,
    rgb_u8: np.ndarray,
    device: torch.device,
    in_h: int,
    in_w: int,
    tile_grid: int = 1,
    multi_scale: bool = False,
) -> np.ndarray:
    """Return per-pixel softmax probabilities [C, H, W] float32."""
    H, W = rgb_u8.shape[:2]
    # Prepare list of (y0, x0, y1, x1, weight)
    crops = []
    if multi_scale and tile_grid > 1:
        crops.append((0, 0, H, W, 0.45))
        for y0, x0, y1, x1 in _tile_boxes(H, W, tile_grid, overlap=0.25):
            crops.append((y0, x0, y1, x1, 0.55))
    else:
        for y0, x0, y1, x1 in _tile_boxes(H, W, tile_grid, overlap=0.25):
            crops.append((y0, x0, y1, x1, 1.0))

    batch_tensors = []
    for y0, x0, y1, x1, _ in crops:
        crop = rgb_u8[y0:y1, x0:x1]
        pil = Image.fromarray(crop).resize((in_w, in_h), Image.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        batch_tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

    x = torch.stack(batch_tensors, dim=0).to(device, non_blocking=True)
    with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
        logits = model(x)
        probs_batch = torch.softmax(logits.float(), dim=1)

    C = int(probs_batch.shape[1])
    acc = np.zeros((C, H, W), dtype=np.float32)
    w_acc = np.zeros((H, W), dtype=np.float32)

    for idx, (y0, x0, y1, x1, w) in enumerate(crops):
        ch, cw = y1 - y0, x1 - x0
        p_up = F.interpolate(
            probs_batch[idx : idx + 1], size=(ch, cw), mode="bilinear", align_corners=False
        )[0].cpu().numpy()
        acc[:, y0:y1, x0:x1] += w * p_up
        w_acc[y0:y1, x0:x1] += w

    acc /= np.maximum(w_acc[None, :, :], 1e-6)
    return acc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-manifest", required=True, type=Path, help="Extracted RGB frames manifest JSON")
    parser.add_argument("--model-config", required=True, type=Path, help="Runtime model config JSON (semantic_unet_v2.json)")
    parser.add_argument("--classes", required=True, type=Path, help="semantic_classes_v1.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--tile-grid", type=int, default=2, help="1=full frame, 2=2x2 overlapping tiles, 3=3x3 tiles")
    parser.add_argument("--multi-scale", action="store_true", help="Blend full-frame + tiled predictions")
    parser.add_argument("--save-overlay-every", type=int, default=15)
    args = parser.parse_args()

    cfg = json.loads(args.model_config.read_text(encoding="utf-8"))
    ckpt_rel = cfg.get("checkpoint") or cfg.get("checkpoint_path")
    ckpt_path = (args.model_config.parent / ckpt_rel).resolve()
    sha = cfg.get("checkpoint_sha256") or cfg.get("sha256")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = load_checkpoint(ckpt_path, sha, device=device)
    model.eval()
    in_h = int(getattr(model, "input_height", 384))
    in_w = int(getattr(model, "input_width", 512))
    palette, sem_ids = _load_palette(args.classes)

    src_manifest = json.loads(args.frames_manifest.read_text(encoding="utf-8"))
    frames = src_manifest["frames"]

    out_dir = args.output_dir
    (out_dir / "class_ids").mkdir(parents=True, exist_ok=True)
    (out_dir / "confidence").mkdir(parents=True, exist_ok=True)
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)

    out_frames = []
    t_all = time.perf_counter()
    class_pixel_totals = {int(cid): 0 for cid in sem_ids}

    for idx, fr in enumerate(frames):
        img_path = Path(fr["image_path"])
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        probs = _predict_probs_tiled(
            model, rgb, device, in_h, in_w, tile_grid=args.tile_grid, multi_scale=args.multi_scale
        )
        best_ch = np.argmax(probs, axis=0)
        best_conf = np.max(probs, axis=0)
        class_id_img = sem_ids[best_ch]
        conf_u8 = np.clip(np.round(best_conf * 255.0), 0, 255).astype(np.uint8)

        stem = f"frame_{idx:05d}"
        cid_path = out_dir / "class_ids" / f"{stem}.png"
        conf_path = out_dir / "confidence" / f"{stem}.png"
        Image.fromarray(class_id_img, mode="L").save(cid_path)
        Image.fromarray(conf_u8, mode="L").save(conf_path)

        for cid in sem_ids:
            class_pixel_totals[int(cid)] += int(np.sum(class_id_img == cid))

        if args.save_overlay_every > 0 and (idx % args.save_overlay_every == 0):
            color_img = palette[class_id_img]
            overlay = np.clip(0.55 * rgb.astype(np.float32) + 0.45 * color_img.astype(np.float32), 0, 255).astype(np.uint8)
            Image.fromarray(overlay, mode="RGB").save(out_dir / "overlays" / f"{stem}_overlay.png")

        out_frames.append(
            {
                "stamp_s": float(fr["stamp_s"]),
                "class_id_path": str(cid_path),
                "confidence_path": str(conf_path),
                "image_path": str(img_path),
            }
        )

    elapsed = time.perf_counter() - t_all
    fps = len(frames) / max(elapsed, 1e-6)
    total_px = sum(class_pixel_totals.values()) or 1
    class_pct = {str(k): round(100.0 * v / total_px, 2) for k, v in class_pixel_totals.items()}

    manifest = {
        "model_config": str(args.model_config),
        "checkpoint": str(ckpt_path),
        "device": str(device),
        "tile_grid": args.tile_grid,
        "multi_scale": bool(args.multi_scale),
        "camera_info": src_manifest.get("camera_info", {}),
        "frame_count": len(out_frames),
        "inference_fps": round(fps, 2),
        "class_pixel_pct": class_pct,
        "frames": out_frames,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[H2-Seg] Done {len(out_frames)} frames in {elapsed:.1f}s ({fps:.1f} FPS) on {device}; "
        f"class_pct={class_pct}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
