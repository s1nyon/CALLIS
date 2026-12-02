#!/usr/bin/env python3
"""Run the tagged DeepGlobe to UAVid release on the Callis review frames."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch


WEIGHTS_SHA256 = '32fd1735b805f27bf31048f14a276ff3c3d5cba78b7ca2f63c6d49ea6dea1468'
MODEL_CODE_SHA256 = 'e56a34b77828acc239c5072e55335a9517db4c4c03b175fa6fd2ea1c1cbe03c6'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--model-code', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    for path, expected in ((args.checkpoint, WEIGHTS_SHA256), (args.model_code, MODEL_CODE_SHA256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch for {path}')
    spec = importlib.util.spec_from_file_location('uavid_release_model', args.model_code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model = module.UNet(in_channels=3, out_channels=1, base_channels=32)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    frames = json.loads((args.review/'manifest.json').read_text())['frames']
    images = [(row['frame'], Image.open(args.review/row['rgb']).convert('RGB')) for row in frames]

    @torch.inference_mode()
    def predict(rgb):
        array = np.asarray(rgb.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
        tensor = torch.from_numpy((array/255).transpose(2,0,1).copy()).unsqueeze(0)
        mask = (model(tensor).sigmoid()[0,0] >= 0.5).to(torch.uint8).numpy()
        return Image.fromarray(mask).resize(rgb.size, Image.Resampling.NEAREST)

    args.output.mkdir(parents=True, exist_ok=True)
    for _ in range(4):
        predict(images[0][1])
    samples = []
    for repeat in range(3):
        for name, rgb in images:
            start = time.perf_counter()
            mask = predict(rgb)
            samples.append(dict(frame=name, round=repeat+1, ms=(time.perf_counter()-start)*1000))
            if repeat == 0:
                mask.save(args.output/f'{name}.png')
    durations = [item['ms'] for item in samples]
    metadata = dict(revision='v1.0-uavid', sha256=WEIGHTS_SHA256,
                    model_code_sha256=MODEL_CODE_SHA256, device='cpu', threads=args.threads,
                    torch=torch.__version__, input_width=256, input_height=256, threshold=0.5,
                    preprocessing='PIL bilinear resize and RGB float32 / 255, then NCHW',
                    output_resize='Threshold sigmoid at 0.5, then nearest-neighbor to source RGB size',
                    warmup_frames=4, timing='batch=1. In-memory RGB to restored mask, includes '
                    'preprocess, model, threshold and resizing. Excludes image decode and file saving.',
                    p50_ms=float(np.percentile(durations,50)), p95_ms=float(np.percentile(durations,95)),
                    samples=samples)
    (args.output/'inference.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print({key:metadata[key] for key in ('p50_ms','p95_ms')})


if __name__ == '__main__':
    main()
