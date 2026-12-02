#!/usr/bin/env python3
"""Host RTX 4060 Live Open-Vocabulary Inference Server.

Supports two backends on `127.0.0.1:18090`:
  - `convnext_fpn` (default, recommended): Single-forward-pass frozen OpenCLIP
    ConvNeXt-Base-W + trained lightweight FPN pixel decoder (~25 ms/frame, ~40 FPS,
    val mIoU 85.3%, 640-D CLIP open-vocabulary text alignment).
  - `clearclip` (legacy fallback): Zero-shot ClearCLIP ViT-B-16 + FastSAM-s (~260 ms/frame).

Endpoints:
  - GET  /health -> {"status": "ok", "backend": ..., "embed_dim": ...}
  - POST /infer  -> Body: JPEG/PNG bytes of RGB frame -> Response: JSON with base64 PNGs
                    (`class_id_png`, `conf_png`, `overlay_png`, `width`, `height`, `infer_ms`, `backend`)
  - POST /encode_text -> Body: {"query": "..."} -> Response: {"embedding": [...]}
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np
from PIL import Image
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


def _parse_color(col) -> np.ndarray:
    if isinstance(col, str) and col.startswith("#") and len(col) == 7:
        return np.array([int(col[1:3], 16), int(col[3:5], 16), int(col[5:7], 16)], dtype=np.uint8)
    return np.asarray(col, dtype=np.uint8)


def _load_palette(classes_path: Path) -> np.ndarray:
    data = json.loads(classes_path.read_text(encoding="utf-8"))
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[0] = (100, 116, 139)
    for cls in data.get("classes", []):
        col = cls.get("color_rgb") or cls.get("rgb") or cls.get("color") or [128, 128, 128]
        palette[int(cls["id"])] = _parse_color(col)
    return palette


def _encode_png_b64(arr: np.ndarray, mode: str) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class ConvNeXtOpenVocabEngine:
    """Real-time OpenVocabConvNeXtFPN engine (~25 ms/frame on RTX 4060)."""

    def __init__(
        self,
        classes_path: Path,
        checkpoint_path: Optional[Path],
        input_size: int = 512,
        out_size: int = 1024,
        overlay_size: int = 512,
    ) -> None:
        from open_vocab_convnext_fpn import (
            DEFAULT_CALLIS_OPEN_PROMPTS,
            OpenVocabAerialSegmenter,
        )

        self.lock = threading.Lock()
        self.backend_name = "convnext_fpn"
        self.out_size = int(out_size)
        self.overlay_size = int(overlay_size)
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else None

        self.segmenter = OpenVocabAerialSegmenter(
            model_name="convnext_base_w",
            pretrained="laion2b_s13b_b82k_augreg",
            fpn_dim=256,
            device="auto",
            input_size=int(input_size),
        )
        if checkpoint_path is not None and checkpoint_path.is_file():
            self.segmenter.load_decoder_checkpoint(checkpoint_path)
        self.segmenter.eval()

        self.embed_dim = int(self.segmenter.embed_dim)
        self.cids, self.names, self.text_protos = self.segmenter.encode_prompt_bank(
            DEFAULT_CALLIS_OPEN_PROMPTS
        )
        self.palette = _load_palette(classes_path)

        # Warmup one dummy frame so first live frame is fast
        dummy = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        self.segmenter.predict_rgb(
            dummy,
            self.text_protos,
            self.cids,
            out_hw=(self.out_size, self.out_size),
            feat_grid_hw=(32, 32),
        )

    def infer_image_bytes(self, img_bytes: bytes) -> dict:
        t0 = time.perf_counter()
        rgb = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"), dtype=np.uint8).copy()
        H, W = rgb.shape[:2]
        out_h = self.out_size if self.out_size > 0 else H
        out_w = self.out_size if self.out_size > 0 else W

        with self.lock:
            pred = self.segmenter.predict_rgb(
                rgb,
                self.text_protos,
                self.cids,
                out_hw=(out_h, out_w),
                feat_grid_hw=(32, 32),
            )

        cid_img = pred["class_id"]
        conf_u8 = np.clip(np.rint(pred["confidence"] * 255.0), 0.0, 255.0).astype(np.uint8)

        ov_sz = self.overlay_size
        rgb_s = cv2.resize(rgb, (ov_sz, ov_sz), interpolation=cv2.INTER_AREA)
        cid_s = cv2.resize(cid_img, (ov_sz, ov_sz), interpolation=cv2.INTER_NEAREST)
        col_img = self.palette[cid_s]
        overlay = np.clip(0.55 * rgb_s.astype(np.float32) + 0.45 * col_img.astype(np.float32), 0, 255).astype(np.uint8)

        return {
            "backend": self.backend_name,
            "width": out_w,
            "height": out_h,
            "orig_width": W,
            "orig_height": H,
            "class_id_png": _encode_png_b64(cid_img, "L"),
            "conf_png": _encode_png_b64(conf_u8, "L"),
            "overlay_png": _encode_png_b64(overlay, "RGB"),
            "model_ms": round(float(pred["infer_ms"]), 2),
            "infer_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def encode_text(self, query: str) -> list:
        with self.lock:
            vec = self.segmenter.encode_text_queries([query], use_aerial_templates=True)[0].cpu().numpy()
        return [float(v) for v in vec]


class ClearClipOpenVocabEngine:
    """Legacy zero-shot ClearCLIP ViT-B-16 + FastSAM-s engine."""

    def __init__(self, classes_path: Path, fastsam_weights: str, use_fastsam: bool = True) -> None:
        from open_vocab_encoder import (
            ClearClipDenseEncoder,
            DEFAULT_CALLIS_OPEN_PROMPTS,
            FastSamMaskPooler,
            edge_aware_upsample_logits,
        )

        self._edge_upsample = edge_aware_upsample_logits
        self.lock = threading.Lock()
        self.backend_name = "clearclip"
        self.checkpoint_path = fastsam_weights if use_fastsam else None
        self.encoder = ClearClipDenseEncoder(model_name="ViT-B-16-quickgelu", pretrained="openai", tile_size=448)
        self.pooler = FastSamMaskPooler(weights_path=fastsam_weights) if use_fastsam else None
        self.cids, self.names, self.text_protos = self.encoder.encode_prompt_bank(DEFAULT_CALLIS_OPEN_PROMPTS)
        self.embed_dim = int(self.text_protos.shape[-1])
        self.baselines = np.array([0.229, 0.193, 0.277, 0.215, 0.262, 0.220, 0.216], dtype=np.float32)
        self.scales = np.array([0.030, 0.037, 0.039, 0.027, 0.021, 0.023, 0.020], dtype=np.float32)
        self.palette = _load_palette(classes_path)

    def infer_image_bytes(self, img_bytes: bytes) -> dict:
        t0 = time.perf_counter()
        rgb = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"), dtype=np.uint8)
        H, W = rgb.shape[:2]

        with self.lock:
            feat_dense = self.encoder.encode_image_dense(rgb, tile_grid=2, out_grid_hw=(32, 32))
            feat_chw = feat_dense.cpu().numpy()
            masks = self.pooler.extract_masks(rgb, mask_hw=(256, 256)) if self.pooler is not None else np.zeros((0, 1, 1), dtype=bool)
            if self.pooler is not None and masks.shape[0] > 0:
                feat_chw = self.pooler.pool_dense_features(feat_chw, masks, blend_alpha=0.80)

            D, gh, gw = feat_chw.shape
            feat_t = torch.from_numpy(feat_chw).to(self.encoder.device, dtype=torch.float32)
            sim_raw = torch.matmul(self.text_protos, feat_t.reshape(D, -1)).reshape(len(self.cids), gh, gw).cpu().numpy()

        sim_cal = (sim_raw - self.baselines[:, None, None]) / self.scales[:, None, None]
        oh, ow = 512, 512
        sim_up = self._edge_upsample(rgb, sim_cal, (oh, ow))
        if self.pooler is not None and masks.shape[0] > 0:
            sim_up = self.pooler.pool_logits(sim_up, masks, blend_alpha=0.88)

        scaled = (sim_up - np.max(sim_up, axis=0, keepdims=True)) / 0.60
        exp_s = np.exp(scaled)
        probs = exp_s / np.maximum(np.sum(exp_s, axis=0, keepdims=True), 1e-8)

        best_ch = np.argmax(probs, axis=0)
        best_conf = np.max(probs, axis=0)
        cid_img = self.cids[best_ch].astype(np.uint8)
        conf_u8 = np.clip(np.round(best_conf * 255.0), 0, 255).astype(np.uint8)

        rgb_s = cv2.resize(rgb, (ow, oh), interpolation=cv2.INTER_AREA)
        col_img = self.palette[cid_img]
        overlay = np.clip(0.55 * rgb_s.astype(np.float32) + 0.45 * col_img.astype(np.float32), 0, 255).astype(np.uint8)

        return {
            "backend": self.backend_name,
            "width": ow,
            "height": oh,
            "orig_width": W,
            "orig_height": H,
            "class_id_png": _encode_png_b64(cid_img, "L"),
            "conf_png": _encode_png_b64(conf_u8, "L"),
            "overlay_png": _encode_png_b64(overlay, "RGB"),
            "infer_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def encode_text(self, query: str) -> list:
        with self.lock:
            vec = self.encoder.encode_text_queries([query], use_aerial_templates=True)[0].cpu().numpy()
        return [float(v) for v in vec]


def main() -> int:
    repo_root = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument(
        "--backend",
        choices=("convnext_fpn", "clearclip"),
        default="convnext_fpn",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=repo_root / "artifacts/models/road_segmentation/callis_open_vocab_convnext_fpn_105m.pt",
    )
    parser.add_argument(
        "--classes",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config" / "semantic_classes_v1.json",
    )
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--out-size", type=int, default=1024)
    parser.add_argument("--overlay-size", type=int, default=512)
    parser.add_argument(
        "--fastsam-weights",
        default=str(repo_root / "artifacts/models/road_segmentation/FastSAM-s.pt"),
    )
    parser.add_argument("--no-fastsam", action="store_true")
    args = parser.parse_args()

    if args.backend == "convnext_fpn":
        ckpt = args.checkpoint if args.checkpoint and args.checkpoint.is_file() else None
        engine = ConvNeXtOpenVocabEngine(
            args.classes,
            ckpt,
            input_size=args.input_size,
            out_size=args.out_size,
            overlay_size=args.overlay_size,
        )
    else:
        engine = ClearClipOpenVocabEngine(
            args.classes, args.fastsam_weights, use_fastsam=not args.no_fastsam
        )

    print(
        f"[OpenVocab-GPU-Server] Ready on http://{args.host}:{args.port} "
        f"(backend={engine.backend_name}, embed_dim={engine.embed_dim}, ckpt={engine.checkpoint_path})",
        flush=True,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *a):
            pass

        def do_GET(self):
            if self.path == "/health":
                body = json.dumps(
                    {
                        "status": "ok",
                        "backend": engine.backend_name,
                        "embed_dim": engine.embed_dim,
                        "checkpoint": engine.checkpoint_path,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            if self.path == "/infer":
                out = engine.infer_image_bytes(raw)
                body = json.dumps(out).encode("utf-8")
            elif self.path == "/encode_text":
                req = json.loads(raw.decode("utf-8"))
                out = {"embedding": engine.encode_text(req["query"]), "embed_dim": engine.embed_dim}
                body = json.dumps(out).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
