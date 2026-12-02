#!/usr/bin/env python3
"""Run a pinned SegFormer checkpoint on exported 12 m and 18 m RGB keyframes."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import PIL
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import transformers
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import hf_hub_download
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
MODEL_REVISION = "21b3847fae21ddee674abd31129307b6a1235bd9"
ROAD_ID = 0
ROAD_COLOR = np.array([20, 220, 80], dtype=np.uint8)
OVERLAY_ALPHA = 0.46
MAX_POSITION_DELTA_M = 1.25
MAX_HEADING_DELTA_DEG = 20.0


def load_run(export_dir, label):
    export_dir = Path(export_dir).resolve()
    manifest_path = export_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    frames = []
    for item in manifest["keyframes"]:
        matrix = item["T_callis_camera_truth"]
        # Optical-camera local -Y is the UAV body-forward axis for this fixed
        # camera mounting. Its horizontal projection gives the body heading.
        forward_x, forward_y = -matrix[0][1], -matrix[1][1]
        yaw = math.atan2(forward_y, forward_x)
        frames.append({
            "id": int(item["id"]),
            "image_path": (export_dir / item["image"]).resolve(),
            "stamp_ns": int(item["stamp_ns"]),
            "position": [float(matrix[i][3]) for i in range(3)],
            "yaw_rad": yaw,
            "distance_along_route_m": item.get("distance_along_route_m"),
            "sampling_zone": item.get("sampling_zone"),
            "leg_id": item.get("leg_id"),
            "leg_note": item.get("leg_note"),
            "width": int(item["camera_info"]["width"]),
            "height": int(item["camera_info"]["height"]),
            "optical_frame_id": item["optical_frame_id"],
        })
    return {"label": label, "export_dir": export_dir, "manifest": manifest,
            "manifest_path": manifest_path, "frames": frames}


def predict_runs(runs, output_dir, device):
    processor = SegformerImageProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    weight_path = Path(hf_hub_download(MODEL_ID, "pytorch_model.bin", revision=MODEL_REVISION))
    weight_digest = hashlib.sha256()
    with weight_path.open("rb") as weights:
        for chunk in iter(lambda: weights.read(2**20), b""):
            weight_digest.update(chunk)
    id2label = {int(key): value for key, value in model.config.id2label.items()}
    matches = [key for key, name in id2label.items() if name.strip().lower() == "road"]
    if matches != [ROAD_ID]:
        raise RuntimeError(f"Expected road class id {ROAD_ID}, checkpoint has {matches}")
    size_values = (list(processor.size.values()) if isinstance(processor.size, dict)
                   else [processor.size])
    if set(size_values) != {512} or not processor.do_resize or not processor.do_normalize:
        raise RuntimeError(f"Unexpected processor configuration: {processor.to_dict()}")
    processor_config = processor.to_dict()
    cpu_threads = min(8, os.cpu_count() or 1)
    torch.set_num_threads(cpu_threads)
    model.to(device).eval()

    metadata = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_revision_last_modified_utc": "2022-08-08T13:43:30Z",
        "checkpoint_source": f"https://huggingface.co/{MODEL_ID}/tree/{MODEL_REVISION}",
        "checkpoint_file": {"name": "pytorch_model.bin", "sha256": weight_digest.hexdigest(),
                            "size_bytes": weight_path.stat().st_size},
        "checkpoint_license": "other (model card points to NVlabs/SegFormer LICENSE)",
        "training_dataset": "Cityscapes",
        "training_resolution_from_model_card": "1024x1024",
        "architecture": model.config.architectures,
        "transformers_model_config_version": model.config.transformers_version,
        "labels": id2label,
        "road_class_id": ROAD_ID,
        "device": str(device),
        "cpu_thread_limit": cpu_threads,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "preprocessor": {
            "implementation": type(processor).__name__,
            "do_resize": processor.do_resize,
            "size": processor.size,
            "resample": int(processor.resample),
            "resample_name": "BILINEAR" if int(processor.resample) == 2 else str(processor.resample),
            "do_rescale": processor.do_rescale,
            "rescale_factor": processor.rescale_factor,
            "do_normalize": processor.do_normalize,
            "image_mean": list(processor.image_mean),
            "image_std": list(processor.image_std),
            "reduce_labels": processor_config.get(
                "do_reduce_labels", processor_config.get("reduce_labels", False)),
            "input_color": "RGB",
            "aspect_ratio_behavior": "fixed 512x512 resize, so 640x480 source frames are resized to square",
            "input_batch_shape": "recorded per frame in road_coverage.csv",
            "output_resize": "bilinear logits upsample to original RGB size, align_corners=False, then argmax",
        },
        "mask_encoding": "8-bit grayscale PNG; pixel value is Cityscapes class ID",
        "overlay": {"road_rgb": ROAD_COLOR.tolist(), "alpha": OVERLAY_ALPHA},
        "inputs": {},
    }

    coverage_rows = []
    for run in runs:
        run_dir = output_dir / run["label"]
        mask_dir, overlay_dir = run_dir / "masks", run_dir / "overlays"
        mask_dir.mkdir(parents=True, exist_ok=True)
        overlay_dir.mkdir(parents=True, exist_ok=True)
        source_sha256 = run["manifest"].get("source_bag_sha256")
        metadata["inputs"][run["label"]] = {
            "export_dir": str(run["export_dir"]),
            "source_bag_sha256": source_sha256,
            "manifest_sha256": __import__("hashlib").sha256(run["manifest_path"].read_bytes()).hexdigest(),
            "frame_count": len(run["frames"]),
        }
        for frame in run["frames"]:
            image = Image.open(frame["image_path"]).convert("RGB")
            batch = processor(images=image, return_tensors="pt")
            pixel_values = batch["pixel_values"].to(device)
            with torch.inference_mode():
                logits = model(pixel_values=pixel_values).logits
                full_res = F.interpolate(logits, size=(image.height, image.width),
                                         mode="bilinear", align_corners=False)
                mask = full_res.argmax(dim=1)[0].to("cpu", dtype=torch.uint8).numpy()
            if mask.shape != (image.height, image.width):
                raise RuntimeError(f"Wrong mask size for {frame['image_path']}: {mask.shape}")
            frame_stem = frame["image_path"].stem
            mask_name = f"{frame_stem}.png"
            Image.fromarray(mask, mode="L").save(mask_dir / mask_name)
            original = np.asarray(image, dtype=np.uint8)
            road = mask == ROAD_ID
            overlay_array = original.copy()
            overlay_array[road] = np.rint(
                original[road] * (1 - OVERLAY_ALPHA) + ROAD_COLOR * OVERLAY_ALPHA
            ).astype(np.uint8)
            overlay_path = overlay_dir / f"{frame_stem}.jpg"
            Image.fromarray(overlay_array, mode="RGB").save(overlay_path, quality=95)
            coverage_rows.append({
                "run": run["label"], "frame_id": frame["id"],
                "stamp_ns": frame["stamp_ns"], "source_rgb": str(frame["image_path"]),
                "mask": str(mask_dir / mask_name), "overlay": str(overlay_path),
                "width": image.width, "height": image.height,
                "processor_input_height": int(pixel_values.shape[-2]),
                "processor_input_width": int(pixel_values.shape[-1]),
                "road_pixels": int(road.sum()),
                "road_fraction": float(road.mean()),
                "classes_present": ";".join(str(i) for i in np.unique(mask).tolist()),
            })
    metadata["software"] = {"python": __import__("sys").version.split()[0],
                             "numpy": np.__version__, "pillow": PIL.__version__,
                             "torchvision": torchvision.__version__}
    (output_dir / "model_info.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (output_dir / "road_coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage_rows[0]))
        writer.writeheader()
        writer.writerows(coverage_rows)
    return coverage_rows


def circular_delta_deg(a, b):
    return abs((math.degrees(a - b) + 180.0) % 360.0 - 180.0)


def pair_frames(run12, run18):
    candidates = []
    for a in run12["frames"]:
        for b in run18["frames"]:
            distance = math.hypot(a["position"][0] - b["position"][0],
                                  a["position"][1] - b["position"][1])
            yaw_delta = circular_delta_deg(a["yaw_rad"], b["yaw_rad"])
            if distance <= MAX_POSITION_DELTA_M and yaw_delta <= MAX_HEADING_DELTA_DEG:
                score = (distance / MAX_POSITION_DELTA_M) ** 2 + (yaw_delta / MAX_HEADING_DELTA_DEG) ** 2
                candidates.append((score, distance, yaw_delta, a, b))
    candidates.sort(key=lambda item: item[:3])
    used12, used18, pairs = set(), set(), []
    for _, distance, yaw_delta, a, b in candidates:
        if a["id"] in used12 or b["id"] in used18:
            continue
        used12.add(a["id"])
        used18.add(b["id"])
        pairs.append({"id": len(pairs) + 1, "frame12": a, "frame18": b,
                      "position_delta_m": distance, "heading_delta_deg": yaw_delta})
    pairs.sort(key=lambda pair: pair["frame12"]["id"])
    for index, pair in enumerate(pairs, 1):
        pair["id"] = index
    return pairs


def tile_image(path, width, height):
    image = Image.open(path).convert("RGB")
    image.thumbnail((width, height), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (width, height), "white")
    tile.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
    return tile


def render_pairs(pairs, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_images_dir = output_dir / "pair_images"
    pair_images_dir.mkdir(parents=True, exist_ok=True)
    fields = ["pair_id", "frame12_id", "frame18_id", "frame12_rgb", "frame18_rgb",
              "position_delta_m", "heading_delta_deg", "frame12_position_x_m",
              "frame12_position_y_m", "frame18_position_x_m", "frame18_position_y_m",
              "frame12_heading_deg", "frame18_heading_deg"]
    rows = []
    for pair in pairs:
        a, b = pair["frame12"], pair["frame18"]
        row = {
            "pair_id": pair["id"], "frame12_id": a["id"], "frame18_id": b["id"],
            "frame12_rgb": str(a["image_path"]), "frame18_rgb": str(b["image_path"]),
            "position_delta_m": f"{pair['position_delta_m']:.4f}",
            "heading_delta_deg": f"{pair['heading_delta_deg']:.4f}",
            "frame12_position_x_m": f"{a['position'][0]:.4f}",
            "frame12_position_y_m": f"{a['position'][1]:.4f}",
            "frame18_position_x_m": f"{b['position'][0]:.4f}",
            "frame18_position_y_m": f"{b['position'][1]:.4f}",
            "frame12_heading_deg": f"{math.degrees(a['yaw_rad']):.3f}",
            "frame18_heading_deg": f"{math.degrees(b['yaw_rad']):.3f}",
        }
        rows.append(row)
        panels = [
            ("12 m RGB", a["image_path"]),
            ("12 m road overlay", output_dir / "12m" / "overlays" / f"{a['id']:02d}.jpg"),
            ("18 m RGB", b["image_path"]),
            ("18 m road overlay", output_dir / "18m" / "overlays" / f"{b['id']:02d}.jpg"),
        ]
        full_width, full_height, label_h = 640, 480, 35
        full = Image.new("RGB", (full_width * 4, full_height + label_h + 82), "white")
        draw = ImageDraw.Draw(full)
        font = ImageFont.load_default()
        caption = (f"Pair {pair['id']:02d}: 12m #{a['id']:02d} / 18m #{b['id']:02d} | "
                   f"Δxy={pair['position_delta_m']:.2f} m, Δyaw={pair['heading_delta_deg']:.1f}°")
        draw.text((8, 4), caption, fill="black", font=font)
        for panel_index, (title, path) in enumerate(panels):
            x = panel_index * full_width
            draw.text((x + 8, 24), title, fill="black", font=font)
            full.paste(tile_image(path, full_width, full_height), (x, label_h))
        full_name = f"{pair['id']:02d}_12m-{a['id']:02d}_18m-{b['id']:02d}.jpg"
        full.save(pair_images_dir / full_name, quality=92)
        row["pair_image"] = str(pair_images_dir / full_name)
    with (output_dir / "pairs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + ["pair_image"])
        writer.writeheader()
        writer.writerows(rows)

    if not pairs:
        raise RuntimeError("No 12 m / 18 m frame pairs passed the position and heading thresholds")
    show_count = min(8, len(pairs))
    if show_count == 1:
        selected = [pairs[0]]
    else:
        indices = sorted(set(round(i * (len(pairs) - 1) / (show_count - 1)) for i in range(show_count)))
        selected = [pairs[i] for i in indices]
    thumb_w, thumb_h, title_h, row_h = 320, 240, 24, 82
    sheet = Image.new("RGB", (thumb_w * 4, len(selected) * (thumb_h + row_h)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for row_index, pair in enumerate(selected):
        y = row_index * (thumb_h + row_h)
        a, b = pair["frame12"], pair["frame18"]
        summary = (f"Pair {pair['id']:02d}: 12m #{a['id']:02d} vs 18m #{b['id']:02d}  "
                   f"Δxy {pair['position_delta_m']:.2f} m / Δyaw {pair['heading_delta_deg']:.1f}°")
        draw.text((4, y + 2), summary, fill="black", font=font)
        y += title_h
        panels = [
            ("12 m RGB", a["image_path"]),
            ("12 m road overlay", output_dir / "12m" / "overlays" / f"{a['id']:02d}.jpg"),
            ("18 m RGB", b["image_path"]),
            ("18 m road overlay", output_dir / "18m" / "overlays" / f"{b['id']:02d}.jpg"),
        ]
        for panel_index, (title, path) in enumerate(panels):
            x = panel_index * thumb_w
            draw.text((x + 4, y), title, fill="black", font=font)
            sheet.paste(tile_image(path, thumb_w, thumb_h), (x, y + 18))
    sheet.save(output_dir / "comparison_pairs.png")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--12m-export", required=True, type=Path)
    parser.add_argument("--18m-export", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run12 = load_run(args.__dict__["12m_export"], "12m")
    run18 = load_run(args.__dict__["18m_export"], "18m")
    if len({(frame["width"], frame["height"]) for run in (run12, run18) for frame in run["frames"]}) != 1:
        raise RuntimeError("Input frame dimensions differ across runs")
    if len({frame["optical_frame_id"] for run in (run12, run18) for frame in run["frames"]}) != 1:
        raise RuntimeError("Optical camera frames differ across runs")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = predict_runs([run12, run18], output_dir, device)
    pairs = pair_frames(run12, run18)
    selected = render_pairs(pairs, output_dir)
    print(json.dumps({
        "output": str(output_dir), "device": str(device),
        "frames_inferred": len(rows), "pairs": len(pairs),
        "max_position_delta_m": MAX_POSITION_DELTA_M,
        "max_heading_delta_deg": MAX_HEADING_DELTA_DEG,
        "pair_position_delta_m_mean": float(np.mean([p["position_delta_m"] for p in pairs])),
        "pair_position_delta_m_max": float(max(p["position_delta_m"] for p in pairs)),
        "pair_heading_delta_deg_mean": float(np.mean([p["heading_delta_deg"] for p in pairs])),
        "pair_heading_delta_deg_max": float(max(p["heading_delta_deg"] for p in pairs)),
        "sheet_pairs": [p["id"] for p in selected],
    }, indent=2))


if __name__ == "__main__":
    main()
