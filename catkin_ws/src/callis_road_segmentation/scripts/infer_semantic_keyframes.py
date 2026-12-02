#!/usr/bin/env python3
"""Run the frozen Callis U-Net v0 checkpoint on extracted route keyframes."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from unet_inference import (load_checkpoint, predict_tensor, restore_mask, rgb_tensor, sha256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args()
    if not args.input_dir.is_dir() or not args.checkpoint.is_file() or args.output_dir.exists():
        parser.error("input directory and checkpoint must exist; output directory must be new")
    if args.torch_threads < 1:
        parser.error("--torch-threads must be at least one")
    source = json.loads((args.input_dir / "frames.json").read_text())
    if sha256(args.checkpoint) != args.checkpoint_sha256:
        parser.error("checkpoint SHA-256 does not match the supplied expected digest")
    torch.set_num_threads(args.torch_threads)
    model = load_checkpoint(args.checkpoint, args.checkpoint_sha256)
    args.output_dir.mkdir(parents=True)
    masks = []
    for frame in source["frames"]:
        rgb_path = args.input_dir / frame["image"]
        with Image.open(rgb_path) as image:
            rgb = image.convert("RGB")
        prediction = predict_tensor(model, rgb_tensor(rgb))
        restored = restore_mask(prediction, rgb.size)
        mask_path = f"mask_{frame['rgb_stamp_ns']:020d}.png"
        restored.save(args.output_dir / mask_path)
        binary = prediction.astype(bool)
        masks.append({
            **frame, "mask": mask_path,
            "mask_width": rgb.width, "mask_height": rgb.height,
            "road_class_value": 1, "non_road_class_value": 0,
            "road_fraction": float(binary.mean()),
        })
    manifest = {
        "schema_version": 1, "source_frames_manifest": str(args.input_dir / "frames.json"),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": args.checkpoint_sha256,
        "model_code_sha256": "e56a34b77828acc239c5072e55335a9517db4c4c03b175fa6fd2ea1c1cbe03c6",
        "input_size": [256, 256], "resize": "PIL bilinear to 256x256; nearest-neighbour restore",
        "threshold": 0.5, "class_mapping": {"0": "non_road", "1": "road"},
        "torch_version": torch.__version__, "torch_threads": args.torch_threads,
        "frames": masks,
    }
    (args.output_dir / "masks.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Predicted {len(masks)} masks; model source SHA-256 verified", flush=True)


if __name__ == "__main__":
    main()
