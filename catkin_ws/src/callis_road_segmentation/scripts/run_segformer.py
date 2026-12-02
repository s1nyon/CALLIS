#!/usr/bin/env python3
"""Run a local, revision-pinned SegFormer checkpoint on the review frames."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import transformers


def infer_keyframes(input_dir, output, predict, args):
    source_path = input_dir / "frames.json"
    frames = json.loads(source_path.read_text(encoding="utf-8"))["frames"]
    if not frames:
        raise ValueError("keyframe manifest contains no RGB frames")
    if output.exists():
        raise FileExistsError(f"keyframe output must be a new directory: {output}")
    output.mkdir(parents=True)
    masks = []
    latencies = []
    for frame in frames:
        with Image.open(input_dir / frame["image"]) as image:
            rgb = image.convert("RGB")
        started = time.perf_counter()
        raw = predict(rgb)
        inference_ms = (time.perf_counter() - started) * 1000.0
        latencies.append(inference_ms)
        binary = raw == args.road_id
        mask_name = f"mask_{frame['rgb_stamp_ns']:020d}.png"
        Image.fromarray(binary.astype(np.uint8)).save(output / mask_name)
        raw_name = None
        if args.save_raw_classes:
            raw_name = f"cityscapes_{frame['rgb_stamp_ns']:020d}.png"
            Image.fromarray(raw.astype(np.uint8)).save(output / raw_name)
        masks.append({
            **frame, "mask": mask_name, "mask_width": rgb.width, "mask_height": rgb.height,
            "road_class_value": 1, "non_road_class_value": 0, "road_fraction": float(binary.mean()),
            "raw_cityscapes_mask": raw_name, "inference_ms": inference_ms,
        })
    manifest = {
        "schema_version": 1, "source_frames_manifest": str(source_path),
        "model": "SegFormer Cityscapes", "checkpoint": str(args.checkpoint),
        "checkpoint_revision": args.revision, "checkpoint_sha256": args.sha256,
        "prediction_rule": f"argmax after bilinear logits resize; road class ID {args.road_id}",
        "raw_cityscapes_classes_saved": bool(args.save_raw_classes),
        "inference_ms_p50": float(np.percentile(latencies, 50)),
        "inference_ms_p95": float(np.percentile(latencies, 95)),
        "class_mapping": {"0": "non_road", "1": "road"},
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "torch_threads": args.threads, "frames": masks,
    }
    (output / "masks.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Predicted {len(masks)} route masks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--review', type=Path, help='benchmark review frame directory')
    inputs.add_argument('--keyframes', type=Path, help='route frame directory produced by extract_semantic_keyframes.py')
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--road-id', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--threads', default=8, type=int)
    parser.add_argument('--check-cityscapes', type=Path,
                        help='Original experiment segformer directory, used only for baseline replay')
    parser.add_argument('--save-raw-classes', action='store_true',
                        help='For keyframes, save the full Cityscapes class-ID mask as well as the Road mask')
    args = parser.parse_args()
    if args.keyframes is not None and args.check_cityscapes is not None:
        parser.error('--check-cityscapes requires --review')
    weight = args.checkpoint / 'pytorch_model.bin'
    weight_hash = hashlib.sha256(weight.read_bytes()).hexdigest()
    if weight_hash != args.sha256:
        raise ValueError(f'SHA-256 mismatch for {weight}')
    processor = transformers.SegformerImageProcessor.from_pretrained(
        args.checkpoint, local_files_only=True
    )
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    config = transformers.SegformerConfig.from_pretrained(args.checkpoint, local_files_only=True)
    model = transformers.SegformerForSemanticSegmentation(config)
    model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True))
    model.eval()
    if config.id2label.get(args.road_id, '').lower() != 'road':
        raise ValueError(f'Road ID mismatch: {config.id2label}')

    @torch.inference_mode()
    def predict(image):
        batch = processor(images=image, return_tensors='pt')
        logits = model(**batch).logits
        resized = F.interpolate(logits, size=(image.height, image.width), mode='bilinear',
                                align_corners=False)
        return resized.argmax(dim=1)[0].to(torch.uint8).numpy()

    if args.keyframes is not None:
        infer_keyframes(args.keyframes, args.output, predict, args)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    rows = json.loads((args.review/'manifest.json').read_text())['frames']
    images = [(row['frame'], Image.open(args.review/row['rgb']).convert('RGB')) for row in rows]
    samples = []
    changed_class = {}
    changed_road = {}
    for _ in range(4):
        predict(images[0][1])
    for repeat in range(3):
        for name, image in images:
            start = time.perf_counter()
            raw = predict(image)
            samples.append({'frame':name, 'round':repeat+1,
                            'ms':(time.perf_counter()-start)*1000})
            if repeat != 0:
                continue
            binary = (raw == args.road_id).astype(np.uint8)
            Image.fromarray(binary).save(args.output/f'{name}.png')
            if args.check_cityscapes is not None:
                group, number = name.split('_')
                old = np.array(Image.open(args.check_cityscapes/group/'masks'/f'{number}.png'))
                changed_class[name] = int((raw != old).sum())
                changed_road[name] = int(((raw == args.road_id) != (old == args.road_id)).sum())
    times = [item['ms'] for item in samples]
    metadata = dict(revision=args.revision, sha256=weight_hash, road_id=args.road_id,
                    device='cpu', threads=args.threads, torch=torch.__version__,
                    transformers=transformers.__version__, processor=processor.to_dict(),
                    warmup_frames=4, timing='batch=1. In-memory RGB to restored mask, includes '
                    'preprocess, model, resize and argmax. Excludes image decode and file saving.',
                    p50_ms=float(np.percentile(times, 50)), p95_ms=float(np.percentile(times, 95)),
                    samples=samples, changed_class_pixels=changed_class, changed_road_pixels=changed_road)
    (args.output/'inference.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print({k:metadata[k] for k in ('p50_ms','p95_ms','changed_class_pixels','changed_road_pixels')})


if __name__ == '__main__':
    main()
