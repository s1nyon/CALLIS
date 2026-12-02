#!/usr/bin/env python3
"""Run the Semantic U-Net and emit IDs, confidence, color, overlay and Road mask.

Checkpoint metadata controls preprocessing: v1 checkpoints fall back to
256x256, while v2 checkpoints store ``input_height`` / ``input_width`` and
``dropout``.  ``--save-probs`` additionally writes compact full-resolution
``probs/<stem>.npz`` files for downstream fusion.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from unet_inference import (
    checkpoint_dropout, checkpoint_input_size, rgb_tensor, sha256,
)
from uavid_model import UNet


def color_for_ids(ids, classes):
    image = np.zeros((*ids.shape, 3), dtype=np.uint8)
    for item in classes:
        color = tuple(int(item["color"][i:i + 2], 16) for i in (1, 3, 5))
        image[ids == int(item["id"])] = color
    return image


def make_overlay(rgb, ids, classes):
    output = rgb.astype(np.float32).copy()
    for item in classes:
        cid = int(item["id"])
        if cid in (0, 255):
            continue
        color = np.asarray(tuple(int(item["color"][i:i + 2], 16) for i in (1, 3, 5)),
                           dtype=np.float32)
        select = ids == cid
        output[select] = 0.54 * output[select] + 0.46 * color
    return np.clip(output, 0, 255).astype(np.uint8)


def probability_payload(probabilities, class_ids, semantic_ids, input_size,
                        original_size):
    """Build the compact npz payload for one frame.

    ``probabilities`` is ``[C, H, W]`` float in [0, 1]; ``class_ids`` is the
    raw argmax map.  Probabilities are stored at the original RGB resolution
    so fusion never has to rescale class probabilities.
    """
    probs = np.asarray(probabilities, dtype=np.float32)
    ids = np.asarray(class_ids, dtype=np.uint8)
    if probs.ndim != 3:
        raise ValueError(f"probabilities must be [C,H,W], got {probs.shape}")
    if ids.shape != probs.shape[1:]:
        raise ValueError(f"class_ids {ids.shape} does not match {probs.shape[1:]}")
    probs_u8 = np.round(np.clip(probs, 0.0, 1.0) * 255.0).astype(np.uint8)
    confidence = np.round(np.clip(probs.max(axis=0), 0.0, 1.0) * 255.0).astype(np.uint8)
    return {
        "probs_u8": probs_u8,
        "class_ids_u8": ids,
        "confidence_u8": confidence,
        "semantic_ids": np.asarray(semantic_ids, dtype=np.uint8),
        "semantic_ids_by_channel": np.asarray(semantic_ids, dtype=np.uint8),
        "input_height": np.asarray(int(input_size[0]), dtype=np.int32),
        "input_width": np.asarray(int(input_size[1]), dtype=np.int32),
        "original_height": np.asarray(int(original_size[0]), dtype=np.int32),
        "original_width": np.asarray(int(original_size[1]), dtype=np.int32),
        "probs_format_version": np.asarray(1, dtype=np.int32),
    }


def save_probabilities(path, probabilities, class_ids, semantic_ids, input_size,
                       original_size):
    payload = probability_payload(probabilities, class_ids, semantic_ids,
                                  input_size, original_size)
    np.savez_compressed(path, **payload)
    return payload


# Friendly alias for callers that describe the operation as an export.
export_probabilities = save_probabilities


def load_probabilities(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def restore_probabilities(payload):
    """Decode an npz payload back to float probabilities ``[C,H,W]``."""
    probs_u8 = np.asarray(payload["probs_u8"], dtype=np.uint8)
    return probs_u8.astype(np.float32) / 255.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", default="Callis Semantic U-Net v1")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cpu",
                        help="offline inference device; the v0/live model is not affected")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="images per forward pass (GPU throughput)")
    parser.add_argument("--save-probs", action="store_true",
                        help="write full-resolution uint8 probability npz per frame")
    parser.add_argument("--unknown-threshold", type=float, default=0.0,
                        help="Set predictions below this confidence to stable ID 0; 0 disables abstention")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    if not 0.0 <= args.unknown_threshold <= 1.0:
        parser.error("--unknown-threshold must be in [0,1]")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if sha256(args.checkpoint) != args.sha256:
        raise ValueError("Checkpoint SHA-256 mismatch")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        device = torch.device(args.device)
    split_path = args.split_manifest.resolve()
    split = json.loads(split_path.read_text())
    classes_cfg = json.loads(args.classes.read_text())
    classes = classes_cfg["classes"]
    active = sorted((item for item in classes if item.get("trainable")),
                    key=lambda item: int(item["train_index"]))
    semantic_ids = [int(item["id"]) for item in active]

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("semantic_ids_by_channel") != semantic_ids:
        raise ValueError("Checkpoint output-channel semantic map differs from class config")
    input_height, input_width = checkpoint_input_size(checkpoint)
    dropout = checkpoint_dropout(checkpoint)
    model = UNet(in_channels=3, out_channels=len(active), base_channels=32,
                 dropout=dropout)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    out_dirs = {name: args.output / name for name in
                ("semantic_ids", "confidence", "colors", "overlays", "road_masks")}
    if args.save_probs:
        out_dirs["probs"] = args.output / "probs"
    for directory in out_dirs.values():
        directory.mkdir(parents=True)
    rows = []
    latencies = []
    test_rows = split["splits"]["test"]
    camera_info = split.get("camera_info_by_run", {}).get(
        test_rows[0]["run_id"], {}) if test_rows else {}

    for batch_start in range(0, len(test_rows), args.batch_size):
        batch_rows = test_rows[batch_start:batch_start + args.batch_size]
        images, tensors = [], []
        for row in batch_rows:
            with Image.open(row["image"]) as source:
                image = source.convert("RGB")
            images.append((image, np.asarray(image)))
            tensors.append(rgb_tensor(image, (input_height, input_width)))
        start = time.perf_counter()
        with torch.inference_mode():
            logits = model(torch.stack(tensors).to(device))
        batch_ms = (time.perf_counter() - start) * 1000.0
        for offset, (row, (image, rgb)) in enumerate(zip(batch_rows, images)):
            logits_frame = F.interpolate(
                logits[offset:offset + 1], size=(image.height, image.width),
                mode="bilinear", align_corners=False)
            probabilities = logits_frame.softmax(dim=1)[0]
            confidence, channel = probabilities.max(dim=0)
            channel_np = channel.cpu().numpy().astype(np.uint8)
            confidence_np = confidence.cpu().numpy()
            ids_raw = np.asarray(semantic_ids, dtype=np.uint8)[channel_np]
            ids = ids_raw.copy()
            if args.unknown_threshold > 0:
                ids[confidence_np < args.unknown_threshold] = 0
            conf8 = np.round(np.clip(confidence_np, 0, 1) * 255).astype(np.uint8)
            stem = f"{int(row['index']):06d}"
            semantic_path = out_dirs["semantic_ids"] / f"{stem}.png"
            confidence_path = out_dirs["confidence"] / f"{stem}.png"
            colors_path = out_dirs["colors"] / f"{stem}.png"
            overlay_path = out_dirs["overlays"] / f"{stem}.jpg"
            road_path = out_dirs["road_masks"] / f"{stem}.png"
            Image.fromarray(ids, mode="L").save(semantic_path)
            Image.fromarray(conf8, mode="L").save(confidence_path)
            Image.fromarray(color_for_ids(ids, classes), mode="RGB").save(colors_path)
            Image.fromarray(make_overlay(rgb, ids, classes), mode="RGB").save(
                overlay_path, quality=94)
            Image.fromarray((ids == 1).astype(np.uint8), mode="L").save(road_path)
            entry = {
                "index": row["index"], "run_id": row["run_id"],
                "rgb_stamp_ns": row["rgb_stamp_ns"],
                "inference_ms": batch_ms / len(batch_rows),
                "frame_id": camera_info.get("frame_id", "uav/rgb_optical_frame"),
                "camera_info": camera_info,
                "source_rgb": row["image"], "source_rgb_sha256": row["image_sha256"],
                "source_ground_truth": row.get("mask"),
                "semantic_ids": str(semantic_path.relative_to(args.output)),
                "confidence_8bit_0_255": str(confidence_path.relative_to(args.output)),
                "colors": str(colors_path.relative_to(args.output)),
                "overlay": str(overlay_path.relative_to(args.output)),
                "road_mask_0_1": str(road_path.relative_to(args.output)),
            }
            if args.save_probs:
                probs_path = out_dirs["probs"] / f"{stem}.npz"
                save_probabilities(
                    probs_path, probabilities.cpu().numpy(), ids_raw, semantic_ids,
                    (input_height, input_width), (image.height, image.width))
                entry["probs_npz"] = str(probs_path.relative_to(args.output))
                entry["probs_shape"] = [len(semantic_ids), image.height, image.width]
            rows.append(entry)
            latencies.append(batch_ms / len(batch_rows))

    manifest = {
        "schema_version": 1, "model": args.model_name,
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": args.sha256,
        "semantic_ids_by_output_channel": semantic_ids,
        "semantic_ids_by_channel": semantic_ids,
        "class_config": str(args.classes.resolve()),
        "class_config_sha256": sha256(args.classes),
        "split_manifest_sha256": sha256(split_path),
        "device": str(device), "threads": args.threads,
        "torch_version": torch.__version__,
        "batch_size": args.batch_size,
        "input_height": input_height, "input_width": input_width,
        "input_size": [input_height, input_width],
        "dropout": dropout,
        "model_version": checkpoint.get("model_version", "v1"),
        "input_preprocessing": (
            f"RGB, Pillow bilinear resize {input_width}x{input_height}, float32 / 255"),
        "output_resize": "bilinear logits to original image dimensions, softmax then argmax",
        "confidence_encoding": "maximum per-pixel softmax probability linearly quantized to uint8 [0,255]",
        "unknown_threshold": args.unknown_threshold,
        "road_mask": "semantic ID 1 -> pixel 1; every other ID -> pixel 0",
        "save_probs": bool(args.save_probs),
        "probs_encoding": (
            "np.savez_compressed: probs_u8 [C,H_out,W_out] uint8 round(p*255), "
            "class_ids_u8, confidence_u8, semantic_ids, semantic_ids_by_channel, "
            "input/original dimensions"),
        "probs_resolution": "original RGB resolution per frame",
        "latency_ms_p50": float(np.percentile(latencies, 50)) if latencies else None,
        "latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else None,
        "frames": rows,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: manifest[key] for key in
                      ("latency_ms_p50", "latency_ms_p95", "input_size",
                       "save_probs", "frames")}, indent=2))


if __name__ == "__main__":
    main()