#!/usr/bin/env python3
"""Train and run the Callis v0 nadir-road U-Net using the reviewed frames."""

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from unet_inference import (
    INPUT_SIZE, LEGACY_MODEL_CODE_SHA256, MODEL_CODE, MODEL_CODE_SHA256,
    load_model_class, predict_tensor, restore_mask, rgb_tensor, sha256,
)


REPO = Path(__file__).resolve().parents[4]
RUN_DIR = REPO / "artifacts/sitl/callis_nadir_unet_v0_20261123_145147"
EXPERIMENT = REPO / "artifacts/sitl/callis_small_city_rgb_survey_20261123_011921"
REVIEW = EXPERIMENT / "road_label_review"
ORIGINAL_MODEL_CODE = Path("/tmp/callis-uavid-release/deepglobe-road-segmentation-1.0-uavid/src/model.py")
INITIAL_WEIGHTS = Path(os.environ.get(
    "CALLIS_UAVID_INITIAL_WEIGHTS", "/tmp/callis-uavid-release/best_model_uavid_finetuned_iou7168.pth"
))
INITIAL_WEIGHTS_SHA256 = "32fd1735b805f27bf31048f14a276ff3c3d5cba78b7ca2f63c6d49ea6dea1468"
SEED = 42
THREADS = 8
BATCH_SIZE = 4
LEARNING_RATE = 1e-4


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_records(review=REVIEW):
    manifest_path = review / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["frames"]
    if len(records) != 12:
        raise ValueError(f"Expected 12 reviewed frames, found {len(records)}")
    samples = []
    for row in records:
        rgb_path, mask_path = review / row["rgb"], review / row["mask"]
        if sha256(rgb_path) != row["rgb_sha256"] or sha256(mask_path) != row["mask_sha256"]:
            raise ValueError(f"Manifest hash mismatch for {row['frame']}")
        with Image.open(rgb_path) as image:
            rgb = image.convert("RGB")
            if rgb.size != (640, 480):
                raise ValueError(f"Unexpected RGB size for {row['frame']}: {rgb.size}")
            tensor = rgb_tensor(rgb)
            original_size = rgb.size
        with Image.open(mask_path) as image:
            labels = np.asarray(image)
        if labels.shape != (480, 640):
            raise ValueError(f"Unexpected mask size for {row['frame']}: {labels.shape}")
        values = set(np.unique(labels).tolist())
        if not values.issubset({0, 1, 255}) or not values:
            raise ValueError(f"Invalid labels for {row['frame']}: {sorted(values)}")
        resized_labels = np.asarray(
            Image.fromarray(labels.astype(np.uint8)).resize(INPUT_SIZE, Image.Resampling.NEAREST)
        )
        valid = resized_labels != 255
        target = resized_labels == 1
        samples.append({
            "frame": row["frame"],
            "image": tensor,
            "target": torch.from_numpy(target.astype(np.float32)[None, ...].copy()),
            "valid": torch.from_numpy(valid.astype(np.float32)[None, ...].copy()),
            "original_size": original_size,
            "original_labels": labels,
            "rgb_path": str(rgb_path),
        })
    return manifest, samples


def masked_bce_dice(logits, targets, valid):
    valid_pixels = valid.sum()
    if valid_pixels.item() == 0:
        # Explicitly return a finite differentiable zero for an all-ignore batch.
        zero = logits.sum() * 0.0
        return zero, zero.detach(), zero.detach()
    bce_map = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    bce = (bce_map * valid).sum() / valid_pixels
    probs = logits.sigmoid() * valid
    masked_targets = targets * valid
    dice = 1.0 - (2.0 * (probs * masked_targets).sum() + 1.0) / (
        probs.sum() + masked_targets.sum() + 1.0
    )
    return 0.5 * (bce + dice), bce.detach(), dice.detach()


def make_model(from_pretrained=True):
    UNet = load_model_class()
    model = UNet(in_channels=3, out_channels=1, base_channels=32)
    if from_pretrained:
        if sha256(INITIAL_WEIGHTS) != INITIAL_WEIGHTS_SHA256:
            raise ValueError(f"Initial checkpoint SHA-256 mismatch: {INITIAL_WEIGHTS}")
        checkpoint = torch.load(INITIAL_WEIGHTS, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model


def batches(samples, indices, batch_size):
    for start in range(0, len(indices), batch_size):
        selected = [samples[i] for i in indices[start:start + batch_size]]
        yield (
            [sample["frame"] for sample in selected],
            torch.stack([sample["image"] for sample in selected]),
            torch.stack([sample["target"] for sample in selected]),
            torch.stack([sample["valid"] for sample in selected]),
        )


def train_epochs(model, samples, epochs, optimizer, phase, log_path, start_epoch=1):
    rows = []
    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        indices = list(range(len(samples)))
        random.shuffle(indices)
        losses, bces, dices, skipped = [], [], [], 0
        for _, images, targets, valid in batches(samples, indices, BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss, bce, dice = masked_bce_dice(logits, targets, valid)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at {phase} epoch {epoch}")
            if valid.sum().item() == 0:
                skipped += 1
                continue
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            bces.append(float(bce))
            dices.append(float(dice))
        if not losses:
            raise RuntimeError(f"No valid batches in {phase} epoch {epoch}")
        rows.append({
            "phase": phase,
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "masked_bce": float(np.mean(bces)),
            "masked_soft_dice_loss": float(np.mean(dices)),
            "batches": len(losses),
            "all_ignore_batches": skipped,
        })
        print(f"{phase} epoch {epoch}: loss={rows[-1]['loss']:.6f} "
              f"bce={rows[-1]['masked_bce']:.6f} dice={rows[-1]['masked_soft_dice_loss']:.6f}",
              flush=True)
    write_csv(log_path, rows)
    return rows


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_prediction(binary_256, original_size, output):
    restored = restore_mask(binary_256, original_size)
    values = set(np.unique(np.asarray(restored)).tolist())
    if not values.issubset({0, 1}):
        raise ValueError(f"Prediction is not binary 0/1: {sorted(values)}")
    restored.save(output)
    return np.asarray(restored)


def smoke(args):
    set_seeds()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    manifest, all_samples = load_records()
    frames = {"18m_010", "25m_010", "18m_038", "25m_038"}
    samples = [sample for sample in all_samples if sample["frame"] in frames]
    if len(samples) != 4:
        raise ValueError("Smoke set must contain the four requested junction views")
    model = make_model()
    initial_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    smoke_dir = RUN_DIR / "smoke"
    start = time.perf_counter()
    losses = train_epochs(model, samples, 10, optimizer, "smoke", smoke_dir / "loss.csv")
    updates = sum(not torch.equal(initial_state[key], value) for key, value in model.state_dict().items())
    if updates == 0:
        raise RuntimeError("Smoke test did not update any model parameters")
    output_dir = smoke_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    overlap = 0
    nonempty = 0
    for sample in samples:
        prediction = save_prediction(
            predict_tensor(model, sample["image"]), sample["original_size"],
            output_dir / f"{sample['frame']}.png",
        )
        truth = sample["original_labels"]
        overlap += int(((prediction == 1) & (truth == 1) & (truth != 255)).sum())
        nonempty += int((prediction == 1).sum() > 0)
    if overlap == 0:
        # Allow a total of 20 smoke epochs if thresholded road predictions did not hit labels.
        more = train_epochs(model, samples, 10, optimizer, "smoke_extension", smoke_dir / "extension_loss.csv", 11)
        losses.extend(more)
        overlap = nonempty = 0
        for sample in samples:
            prediction = save_prediction(
                predict_tensor(model, sample["image"]), sample["original_size"],
                output_dir / f"{sample['frame']}.png",
            )
            truth = sample["original_labels"]
            overlap += int(((prediction == 1) & (truth == 1) & (truth != 255)).sum())
            nonempty += int((prediction == 1).sum() > 0)
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": {"class": "UNet", "in_channels": 3, "out_channels": 1, "base_channels": 32},
        "epoch": len(losses),
        "phase": "smoke_only",
        "initial_weight_sha256": INITIAL_WEIGHTS_SHA256,
    }, smoke_dir / "smoke_checkpoint.pt")
    result = {
        "frames": [sample["frame"] for sample in samples],
        "epochs": len(losses),
        "all_losses_finite": all(np.isfinite(row["loss"]) for row in losses),
        "updated_state_entries": int(updates),
        "nonempty_predictions": nonempty,
        "true_positive_road_pixels": overlap,
        "elapsed_seconds": time.perf_counter() - start,
        "final_loss": losses[-1]["loss"],
        "manifest_sha256": sha256(REVIEW / "manifest.json"),
    }
    (smoke_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["all_losses_finite"] or nonempty == 0 or overlap == 0:
        raise RuntimeError(f"Smoke acceptance failed: {result}")
    print(json.dumps(result, indent=2), flush=True)


def train(args):
    set_seeds()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    manifest, samples = load_records()
    model = make_model(from_pretrained=True)  # Fresh original weights, never the smoke checkpoint.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    start = time.perf_counter()
    rows = train_epochs(model, samples, 50, optimizer, "main", RUN_DIR / "epoch_loss.csv")
    elapsed = time.perf_counter() - start
    config = {
        "run": "Callis nadir-road U-Net v0",
        "seed": SEED,
        "device": "cpu",
        "torch_threads": THREADS,
        "torch_interop_threads": 1,
        "batch_size": BATCH_SIZE,
        "epochs": 50,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "loss": "equal-weight masked BCEWithLogitsLoss + masked soft Dice; sigmoid probabilities; smoothing=1; ignore labels=255",
        "preprocessing": {
            "rgb": "Pillow RGB, bilinear resize to 256x256, float32 CHW / 255",
            "mask": "validate values in {0,1,255}; Pillow nearest resize to 256x256; valid=mask!=255; target=mask==1",
            "prediction": "model.eval + torch.inference_mode; sigmoid threshold 0.5; nearest resize to source size; 8-bit pixels 0/1",
        },
        "model": {"class": "UNet", "in_channels": 3, "out_channels": 1, "base_channels": 32, "parameters": sum(p.numel() for p in model.parameters())},
        "train_frames": [sample["frame"] for sample in samples],
        "manifest_sha256": sha256(REVIEW / "manifest.json"),
        "initial_weight_path": str(INITIAL_WEIGHTS),
        "initial_weight_sha256": INITIAL_WEIGHTS_SHA256,
        "model_source_path": str(MODEL_CODE),
        "original_model_source_path": str(ORIGINAL_MODEL_CODE),
        "model_source_sha256": MODEL_CODE_SHA256,
        "elapsed_training_seconds": elapsed,
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pillow": Image.__version__ if hasattr(Image, "__version__") else __import__("PIL").__version__,
    }
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": config["model"],
        "preprocessing": config["preprocessing"],
        "epoch": 50,
        "initial_weight_sha256": INITIAL_WEIGHTS_SHA256,
        "model_source_sha256": MODEL_CODE_SHA256,
        "manifest_sha256": config["manifest_sha256"],
        "seed": SEED,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "loss": config["loss"],
    }
    torch.save(checkpoint, RUN_DIR / "callis_nadir_unet_v0_epoch50.pt")
    torch.save({"optimizer_state_dict": optimizer.state_dict(), "epoch": 50}, RUN_DIR / "optimizer_epoch50.pt")
    (RUN_DIR / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (RUN_DIR / "training_result.json").write_text(json.dumps({
        "elapsed_training_seconds": elapsed,
        "epochs_completed": len(rows),
        "first_epoch_loss": rows[0]["loss"],
        "last_epoch_loss": rows[-1]["loss"],
        "checkpoint": str(RUN_DIR / "callis_nadir_unet_v0_epoch50.pt"),
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(json.loads((RUN_DIR / "training_result.json").read_text()), indent=2), flush=True)


def predict(args):
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    # v0 checkpoints predate the Phase-2 dropout-compatible source file; the
    # state_dict is identical, so accept both the legacy and current hash.
    if checkpoint.get("model_source_sha256") not in (MODEL_CODE_SHA256, LEGACY_MODEL_CODE_SHA256):
        raise ValueError("Checkpoint model source hash does not match the expected U-Net")
    if checkpoint.get("initial_weight_sha256") != INITIAL_WEIGHTS_SHA256:
        raise ValueError("Checkpoint initial weight hash is missing or unexpected")
    UNet = load_model_class()
    model_config = checkpoint["model_config"]
    model = UNet(
        in_channels=model_config["in_channels"],
        out_channels=model_config["out_channels"],
        base_channels=model_config["base_channels"],
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    manifest, samples = load_records(args.review)
    args.output.mkdir(parents=True, exist_ok=True)
    durations = []
    for sample in samples[:1]:
        predict_tensor(model, sample["image"])
    for sample in samples:
        start = time.perf_counter()
        binary = predict_tensor(model, sample["image"])
        durations.append((time.perf_counter() - start) * 1000.0)
        restored = save_prediction(binary, sample["original_size"], args.output / f"{sample['frame']}.png")
        if restored.shape != sample["original_labels"].shape:
            raise ValueError(f"Output size mismatch for {sample['frame']}")
    metadata = {
        "model": "Callis U-Net v0",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "model_source_sha256": MODEL_CODE_SHA256,
        "device": "cpu",
        "threads": THREADS,
        "torch": torch.__version__,
        "frames": len(samples),
        "input_size": list(INPUT_SIZE),
        "threshold": 0.5,
        "preprocessing": checkpoint["preprocessing"]["rgb"],
        "output_resize": checkpoint["preprocessing"]["prediction"],
        "mask_values": [0, 1],
        "p50_ms": float(np.percentile(durations, 50)),
        "p95_ms": float(np.percentile(durations, 95)),
        "frame_names": [sample["frame"] for sample in samples],
        "manifest_sha256": sha256(args.review / "manifest.json"),
    }
    (args.output / "inference.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke_parser = subparsers.add_parser("smoke", help="10-epoch 4-image smoke run; extend to 20 if needed")
    smoke_parser.set_defaults(func=smoke)
    train_parser = subparsers.add_parser("train", help="fresh 50-epoch training on all 12 frames")
    train_parser.set_defaults(func=train)
    predict_parser = subparsers.add_parser("predict", help="reload a checkpoint and write 12 binary masks")
    predict_parser.add_argument("--checkpoint", type=Path, default=RUN_DIR / "callis_nadir_unet_v0_epoch50.pt")
    predict_parser.add_argument("--review", type=Path, default=REVIEW)
    predict_parser.add_argument("--output", type=Path, default=RUN_DIR / "predictions")
    predict_parser.set_defaults(func=predict)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
