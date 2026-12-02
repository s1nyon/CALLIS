#!/usr/bin/env python3
"""Re-label visible Callis ocean pixels as Other using reviewed RGB color cues.

The animated Gazebo ocean DAE cannot be placed reliably by the generic static
mesh renderer and may occlude the heightmap. For the reviewed 10 m test route,
the water material is dark teal and forms connected components near the lower
image edge. This correction labels only those connected RGB components; all
other visible surfaces remain sourced from the occlusion-aware SDF renderer.
"""
import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_color(value):
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def visible_ocean_mask(rgb, min_component_area=300, min_bottom_y=350):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    raw = cv2.inRange(hsv, np.array([88, 100, 25], np.uint8),
                      np.array([112, 255, 120], np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    accepted = np.zeros(raw.shape, dtype=bool)
    components = []
    for component_id in range(1, count):
        x, y, width, height, area = [int(v) for v in stats[component_id]]
        if area >= min_component_area and y + height >= min_bottom_y:
            accepted |= labels == component_id
            components.append({"bbox_xywh": [x, y, width, height], "pixels": area})
    return accepted, components


def render_ids(labels, classes, ignore_id):
    color = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for item in classes:
        cid = int(item["id"])
        color[labels == cid] = parse_color(item["color"])
    color[labels == int(ignore_id)] = (0, 0, 0)
    return color


def overlay(rgb, labels, classes):
    out = rgb.astype(np.float32).copy()
    for item in classes:
        cid = int(item["id"])
        if cid in (0, 255):
            continue
        color = np.asarray(parse_color(item["color"]), dtype=np.float32)
        select = labels == cid
        out[select] = 0.54 * out[select] + 0.46 * color
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Output directory from build_semantic_ground_truth.py")
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-component-area", type=int, default=300)
    parser.add_argument("--min-bottom-y", type=int, default=350)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    source_manifest_path = args.source / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    config = json.loads(args.classes.read_text())
    classes = config["classes"]
    other_id = next(int(item["id"]) for item in classes if item["key"] == "other")
    ignore_id = int(config["ignore_id"])
    (args.output / "masks").mkdir(parents=True)
    (args.output / "colors").mkdir()
    (args.output / "overlays").mkdir()
    rows = []
    totals = defaultdict(int)
    for source_row in source_manifest["frames"]:
        rgb_path = Path(source_row["source_image"])
        mask_path = args.source / source_row["mask"]
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        labels = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8).copy()
        ocean, components = visible_ocean_mask(
            rgb, args.min_component_area, args.min_bottom_y)
        changed = ocean & (labels != ignore_id)
        labels[changed] = other_id
        stem = Path(source_row["mask"]).stem
        out_mask = args.output / "masks" / f"{stem}.png"
        out_color = args.output / "colors" / f"{stem}.png"
        out_overlay = args.output / "overlays" / f"{stem}.jpg"
        Image.fromarray(labels, mode="L").save(out_mask)
        Image.fromarray(render_ids(labels, classes, ignore_id), mode="RGB").save(out_color)
        Image.fromarray(overlay(rgb, labels, classes), mode="RGB").save(out_overlay, quality=94)
        values, counts = np.unique(labels, return_counts=True)
        class_pixels = {str(int(v)): int(n) for v, n in zip(values, counts)}
        for cid, n in class_pixels.items():
            totals[int(cid)] += n
        rows.append({
            **source_row,
            "mask": f"masks/{stem}.png",
            "mask_sha256": sha256(out_mask),
            "color_id_render": f"colors/{stem}.png",
            "overlay": f"overlays/{stem}.jpg",
            "class_pixels": class_pixels,
            "visible_ocean_correction": {
                "rule": "HSV H=[88,112], S>=100, V=[25,120]; connected components area>=min_component_area and bottom_y>=min_bottom_y",
                "components": components,
                "pixels_relabelled_as_other": int(changed.sum()),
            },
        })
    total = sum(totals.values())
    result = {
        **source_manifest,
        "schema_version": 2,
        "source_renderer_manifest": str(source_manifest_path.resolve()),
        "source_renderer_manifest_sha256": sha256(source_manifest_path),
        "label_correction": {
            "source": "recorded RGB image plus visually reviewed Callis ocean material color and lower-image connected-component constraint",
            "assigned_semantic_id": other_id,
            "assigned_class": "Other",
            "limits": "Specific to the known 10m route ocean appearance; do not apply to arbitrary cameras or unrelated blue objects.",
            "hsv_opencv": {"lower": [88, 100, 25], "upper": [112, 255, 120]},
            "min_component_area": args.min_component_area,
            "min_bottom_y": args.min_bottom_y,
        },
        "frames": rows,
    }
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    stats = {
        "frames": len(rows),
        "class_pixel_totals": {str(k): v for k, v in sorted(totals.items())},
        "class_pixel_fractions": {str(k): v / total for k, v in sorted(totals.items())},
        "visible_ocean_pixels_relabelled_as_other": sum(
            r["visible_ocean_correction"]["pixels_relabelled_as_other"] for r in rows),
    }
    (args.output / "class_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({"output": str(args.output.resolve()), **stats}, indent=2))


if __name__ == "__main__":
    main()
