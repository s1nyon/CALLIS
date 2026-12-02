#!/usr/bin/env python3
"""Compare v0 Road, SegFormer-B0 and Semantic U-Net v1 on a held-out run."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from unet_inference import load_checkpoint, predict_tensor, restore_mask, rgb_tensor, sha256


def save_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--unet-predictions", type=Path, required=True)
    parser.add_argument("--scratch-predictions", type=Path,
                        help="optional from-scratch U-Net control predictions")
    parser.add_argument("--segformer-predictions", type=Path, required=True,
                        help="run_segformer.py output created with --save-raw-classes")
    parser.add_argument("--v0-checkpoint", type=Path, required=True)
    parser.add_argument("--v0-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    for name in ("v0_road_masks", "segformer_callis_ids"):
        (args.output / name).mkdir()
    split_path = args.split_manifest.resolve()
    split = json.loads(split_path.read_text())
    class_cfg = json.loads(args.classes.read_text())
    classes = class_cfg["classes"]
    active = sorted((c for c in classes if c.get("trainable")), key=lambda c: int(c["train_index"]))
    semantic_ids = [int(c["id"]) for c in active]
    name_by_id = {int(c["id"]): c["name_en"] for c in classes}
    trainable_ids = semantic_ids
    ignore_id = int(class_cfg["ignore_id"])
    seg_manifest = json.loads((args.segformer_predictions / "masks.json").read_text())
    seg_rows = {int(r["rgb_stamp_ns"]): r for r in seg_manifest["frames"]}
    city_mapping = class_cfg["segformer_cityscapes_mapping"]
    seg_city_to_semantic = {}
    for key, values in city_mapping.items():
        if key == "ignore":
            continue
        entry = next(c for c in classes if c["key"] == key)
        for value in values:
            value = int(value)
            if value in seg_city_to_semantic:
                raise ValueError(f"Conflicting Cityscapes class map for ID {value}")
            seg_city_to_semantic[value] = int(entry["id"])
    v0 = load_checkpoint(args.v0_checkpoint, args.v0_sha256)
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    v0.eval()
    test = split["splits"]["test"]
    matrix_keys = ["unet_v1", "segformer"] + (["scratch_control"] if args.scratch_predictions else [])
    matrices = {key: np.zeros((len(semantic_ids), len(semantic_ids) + 1), dtype=np.int64)
                for key in matrix_keys}
    latencies = {"unet_v0": [], "segformer": [], "unet_v1": []}
    if args.scratch_predictions:
        scratch_manifest = json.loads((args.scratch_predictions / "manifest.json").read_text())
        scratch_rows = {int(r["index"]): r for r in scratch_manifest["frames"]}
        latencies["scratch_control"] = []
    per_frame = []
    road_keys = ["unet_v0", "segformer", "unet_v1"] + (["scratch_control"] if args.scratch_predictions else [])
    road_counts = {key: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for key in road_keys}
    class_to_channel = {semantic_id: i for i, semantic_id in enumerate(semantic_ids)}
    v1_manifest = json.loads((args.unet_predictions / "manifest.json").read_text())
    v1_rows = {int(r["index"]): r for r in v1_manifest["frames"]}
    for row in test:
        image = Image.open(row["image"]).convert("RGB")
        truth = np.asarray(Image.open(row["mask"]).convert("L"), dtype=np.uint8)
        if truth.shape != (image.height, image.width):
            raise ValueError(f"GT dimensions do not match RGB at frame {row['index']}")
        v1_path = args.unet_predictions / "semantic_ids" / f"{int(row['index']):06d}.png"
        v1_ids = np.asarray(Image.open(v1_path).convert("L"), dtype=np.uint8)
        seg_row = seg_rows.get(int(row["rgb_stamp_ns"]))
        if seg_row is None or not seg_row.get("raw_cityscapes_mask"):
            raise ValueError(f"Missing raw SegFormer classes for frame {row['index']}")
        sf_city = np.asarray(Image.open(args.segformer_predictions / seg_row["raw_cityscapes_mask"]).convert("L"), dtype=np.uint8)
        sf_ids = np.full(sf_city.shape, ignore_id, dtype=np.uint8)
        for city_id, semantic_id in seg_city_to_semantic.items():
            sf_ids[sf_city == city_id] = semantic_id
        Image.fromarray(sf_ids, mode="L").save(args.output / "segformer_callis_ids" / f"{int(row['index']):06d}.png")

        start = time.perf_counter()
        image_tensor = rgb_tensor(image)
        v0_binary = np.asarray(restore_mask(predict_tensor(v0, image_tensor), image.size))
        latencies["unet_v0"].append((time.perf_counter() - start) * 1000.0)
        Image.fromarray(v0_binary.astype(np.uint8), mode="L").save(args.output / "v0_road_masks" / f"{int(row['index']):06d}.png")
        latencies["segformer"].append(float(seg_row["inference_ms"]))
        latencies["unet_v1"].append(float(v1_rows[int(row["index"])]["inference_ms"]))
        if args.scratch_predictions:
            scratch_row = scratch_rows.get(int(row["index"]))
            if scratch_row is None:
                raise ValueError(f"Missing scratch prediction at frame {row['index']}")
            scratch_ids = np.asarray(Image.open(args.scratch_predictions / "semantic_ids" /
                                                  f"{int(row['index']):06d}.png").convert("L"), dtype=np.uint8)
            if scratch_ids.shape != truth.shape:
                raise ValueError(f"scratch prediction dimensions do not match GT at frame {row['index']}")
            latencies["scratch_control"].append(float(scratch_row["inference_ms"]))

        class_predictions = {"unet_v1": v1_ids, "segformer": sf_ids}
        if args.scratch_predictions:
            class_predictions["scratch_control"] = scratch_ids
        for key, pred in class_predictions.items():
            if pred.shape != truth.shape:
                raise ValueError(f"{key} dimensions do not match GT at frame {row['index']}")
            valid = truth != ignore_id
            t = truth[valid]
            p = pred[valid]
            t_channel = np.full(t.shape, -1, dtype=np.int64)
            p_channel = np.full(p.shape, len(semantic_ids), dtype=np.int64)
            for semantic_id, channel in class_to_channel.items():
                t_channel[t == semantic_id] = channel
                p_channel[p == semantic_id] = channel
            valid_pair = t_channel >= 0
            matrices[key] += np.bincount(
                (len(semantic_ids) + 1) * t_channel[valid_pair] + p_channel[valid_pair],
                minlength=len(semantic_ids) * (len(semantic_ids) + 1),
            ).reshape(len(semantic_ids), len(semantic_ids) + 1)
        valid = truth != ignore_id
        true_road = truth == 1
        predictions = {"unet_v0": v0_binary == 1, "unet_v1": v1_ids == 1, "segformer": sf_ids == 1}
        if args.scratch_predictions:
            predictions["scratch_control"] = scratch_ids == 1
        row_metrics = {"index": row["index"], "rgb_stamp_ns": row["rgb_stamp_ns"]}
        for key, pred in predictions.items():
            tp = int(np.logical_and(valid, np.logical_and(true_road, pred)).sum())
            fp = int(np.logical_and(valid, np.logical_and(~true_road, pred)).sum())
            fn = int(np.logical_and(valid, np.logical_and(true_road, ~pred)).sum())
            tn = int(np.logical_and(valid, np.logical_and(~true_road, ~pred)).sum())
            for field, value in zip(("tp", "fp", "fn", "tn"), (tp, fp, fn, tn)):
                road_counts[key][field] += value
            row_metrics[f"{key}_road_iou"] = tp / (tp + fp + fn) if tp + fp + fn else ""
        per_frame.append(row_metrics)

    models = {}
    for key in matrix_keys:
        per_class = {}
        matrix = matrices[key]
        diagonal = np.diag(matrix).astype(float)
        gt_support = matrix.sum(axis=1).astype(np.int64)
        pred_support = matrix[:, :len(semantic_ids)].sum(axis=0).astype(np.int64)
        tested_channels = []
        for i, semantic_id in enumerate(semantic_ids):
            tp = int(diagonal[i]); support = int(gt_support[i]); pred_n = int(pred_support[i]); union = support + pred_n - tp
            if support == 0:
                per_class[str(semantic_id)] = {"name": name_by_id[semantic_id], "support": 0,
                    "predicted_pixels": pred_n, "tp": tp, "fp": pred_n, "fn": 0,
                    "iou": None, "precision": None, "recall": None, "f1": None,
                    "status": "not_tested_gt_support_zero"}
            else:
                precision = tp / pred_n if pred_n else 0.0; recall = tp / support
                per_class[str(semantic_id)] = {"name": name_by_id[semantic_id], "support": support,
                    "predicted_pixels": pred_n, "tp": tp, "fp": pred_n - tp, "fn": support - tp,
                    "iou": tp / union if union else None, "precision": precision, "recall": recall,
                    "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                    "status": "evaluated"}
                tested_channels.append(i)
        miou = float(np.mean([diagonal[i] / (gt_support[i] + pred_support[i] - diagonal[i]) for i in tested_channels]))
        mpa = float(np.mean([diagonal[i] / gt_support[i] for i in tested_channels]))
        models[key] = {"mean_iou_supported_classes": miou, "mean_pixel_accuracy": mpa,
                       "class_metrics": per_class, "confusion_matrix_ids_order": semantic_ids,
                       "confusion_matrix_prediction_columns": semantic_ids + ["unmapped_or_unknown_prediction"],
                       "confusion_matrix": matrix.tolist()}
    for key, values in road_counts.items():
        tp, fp, fn = values["tp"], values["fp"], values["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / (tp + fn) if tp + fn else 0.0
        models.setdefault(key, {})["road_metrics"] = {
            "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": values["tn"],
        }
    for key, values in latencies.items():
        models.setdefault(key, {})["latency_ms"] = {
            "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)),
            "device": "cpu", "gpu_memory_mib": 0,
            "measurement": "single frame model inference; see each model's preprocessing and timing details",
        }
    output = {
        "test_run": "line_10m independent flight sequence", "test_frames": len(test),
        "ignored_ground_truth_pixels": int(sum(np.count_nonzero(np.asarray(Image.open(r["mask"]).convert("L")) == ignore_id) for r in test)),
        "semantic_ids_order": semantic_ids, "class_names": name_by_id,
        "segformer_cityscapes_to_callis_mapping": {str(k): v for k, v in sorted(seg_city_to_semantic.items())},
        "models": models,
        "notes": ["Unknown (ID 0), Grass (ID 4), and ignore (ID 255) are not trained output channels.",
                  "Vehicle has zero GT pixels in the independent 10m route; metrics are N/A and predictions are reported as false positives.",
                  "V0 is evaluated only for Road, as required."],
    }
    (args.output / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    save_csv(args.output / "per_frame_road_iou.csv", per_frame)
    print(json.dumps({key: {"road": value.get("road_metrics"), "mIoU": value.get("mean_iou_supported_classes"), "latency": value.get("latency_ms")} for key, value in models.items()}, indent=2))


if __name__ == "__main__":
    main()
