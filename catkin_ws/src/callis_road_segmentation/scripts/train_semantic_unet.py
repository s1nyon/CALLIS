#!/usr/bin/env python3
"""Train the multi-class Callis Semantic U-Net (v1-compatible, v2 capable).

Backward-compatible with the v1 CLI (``--initial-checkpoint`` +
``--initial-sha256`` / ``--from-scratch``) while adding rectangular inputs,
dropout, AMP, GPU device selection, v2 augmentation and v1 warm-start.
"""
import argparse
import csv
import json
import random
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
import torch
import torch.nn.functional as F

from unet_inference import MODEL_CODE_SHA256, sha256
from uavid_model import UNet


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_V1_CHECKPOINT = (
    REPO_ROOT / "artifacts/models/road_segmentation/callis_semantic_unet_v1_20261126_144800.pt")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


def resolve_device(value):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(value)


def kaiming_init(model):
    """Explicit Kaiming init for clean v2 training (no v0/v1 warm start)."""
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            torch.nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, torch.nn.BatchNorm2d):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)


def _autocast(device, enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def _grad_scaler(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def label_lut(semantic_to_train_index):
    lut = np.full(256, 255, dtype=np.uint8)
    for semantic_id, train_index in semantic_to_train_index.items():
        lut[int(semantic_id)] = int(train_index)
    return lut


def load_samples(rows, semantic_to_train_index, input_size, known_semantic_ids,
                 verify_hash=True):
    height, width = int(input_size[0]), int(input_size[1])
    lut = label_lut(semantic_to_train_index)
    samples = []
    for row in rows:
        image_path, mask_path = Path(row["image"]), Path(row["mask"])
        if verify_hash and (sha256(image_path) != row["image_sha256"] or
                            sha256(mask_path) != row["mask_sha256"]):
            raise ValueError(f"SHA-256 mismatch: {image_path} or {mask_path}")
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
        with Image.open(mask_path) as image:
            labels = np.asarray(image.convert("L"), dtype=np.uint8)
        if rgb.size != (640, 480) or labels.shape != (480, 640):
            raise ValueError(f"Unexpected frame dimensions: {image_path} {rgb.size} {labels.shape}")
        unknown = set(np.unique(labels).tolist()) - set(known_semantic_ids) - {255}
        if unknown:
            raise ValueError(f"Unsupported semantic IDs {sorted(unknown)} in {mask_path}")
        train_labels = lut[labels]
        resized = np.asarray(
            Image.fromarray(train_labels, mode="L").resize((width, height), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
        resized_rgb = np.asarray(
            rgb.resize((width, height), Image.Resampling.BILINEAR), dtype=np.uint8)
        samples.append({
            "index": row["index"], "run_id": row["run_id"], "rgb_stamp_ns": row["rgb_stamp_ns"],
            "image_path": image_path, "mask_path": mask_path,
            "image_u8": np.transpose(resized_rgb, (2, 0, 1)).copy(),
            "target": resized.copy(),
            "lut": lut,
        })
    return samples


def _resize_pair(image, target, size):
    resized_image = image.resize(size, Image.Resampling.BILINEAR)
    resized_target = np.asarray(
        Image.fromarray(target, mode="L").resize(size, Image.Resampling.NEAREST),
        dtype=np.uint8,
    )
    return resized_image, resized_target


def _crop_or_pad_width(image, target, width):
    current = image.width
    if current == width:
        return image, target
    if current > width:
        left = random.randint(0, current - width)
        return image.crop((left, 0, left + width, image.height)), target[:, left:left + width].copy()
    offset = random.randint(0, width - current)
    canvas = Image.new("RGB", (width, image.height), (0, 0, 0))
    canvas.paste(image, (offset, 0))
    padded = np.full((target.shape[0], width), 255, dtype=np.uint8)
    padded[:, offset:offset + current] = target
    return canvas, padded


def _crop_or_pad_height(image, target, height):
    current = image.height
    if current == height:
        return image, target
    if current > height:
        top = random.randint(0, current - height)
        return image.crop((0, top, image.width, top + height)), target[top:top + height, :].copy()
    offset = random.randint(0, height - current)
    canvas = Image.new("RGB", (image.width, height), (0, 0, 0))
    canvas.paste(image, (0, offset))
    padded = np.full((height, target.shape[1]), 255, dtype=np.uint8)
    padded[offset:offset + current, :] = target
    return canvas, padded


def augment_v2(image, target, input_size):
    """Random scale/rotation/crop-pad/flip/color augmentation for 7m -> 10m."""
    height, width = int(input_size[0]), int(input_size[1])
    scale = random.uniform(0.75, 1.25)
    scaled_size = (max(1, int(round(image.width * scale))),
                   max(1, int(round(image.height * scale))))
    image, target = _resize_pair(image, target, scaled_size)
    angle = random.uniform(-8.0, 8.0)
    image = image.rotate(angle, resample=Image.Resampling.BILINEAR,
                         expand=False, fillcolor=(0, 0, 0))
    target = np.asarray(
        Image.fromarray(target, mode="L").rotate(
            angle, resample=Image.Resampling.NEAREST, expand=False, fillcolor=255),
        dtype=np.uint8,
    )
    image, target = _crop_or_pad_width(image, target, width)
    image, target = _crop_or_pad_height(image, target, height)
    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        target = target[:, ::-1].copy()
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.82, 1.18))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.82, 1.18))
    image = ImageEnhance.Color(image).enhance(random.uniform(0.82, 1.18))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return (torch.from_numpy(pixels.transpose(2, 0, 1).copy()),
            torch.from_numpy(target.astype(np.int64).copy()))


def augment_legacy(image, target, input_size):
    height, width = int(input_size[0]), int(input_size[1])
    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        target = target[:, ::-1].copy()
    if random.random() < 0.8:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.88, 1.12))
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.88, 1.12))
    image, target = _resize_pair(image, target, (width, height))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return (torch.from_numpy(pixels.transpose(2, 0, 1).copy()),
            torch.from_numpy(target.astype(np.int64).copy()))


def read_training_pair(sample):
    with Image.open(sample["image_path"]) as source:
        image = source.convert("RGB")
    with Image.open(sample["mask_path"]) as source:
        raw_label = np.asarray(source.convert("L"), dtype=np.uint8)
    return image, sample["lut"][raw_label]


def training_batch(samples, input_size, augment_v2_enabled):
    images, targets = [], []
    for sample in samples:
        image, target = read_training_pair(sample)
        if augment_v2_enabled:
            image_tensor, target_tensor = augment_v2(image, target, input_size)
        else:
            image_tensor, target_tensor = augment_legacy(image, target, input_size)
        images.append(image_tensor)
        targets.append(target_tensor)
    return torch.stack(images), torch.stack(targets)


def batch_tensors(samples, device):
    images = torch.from_numpy(np.stack([sample["image_u8"] for sample in samples])).float()
    images = images.div_(255.0).to(device)
    targets = torch.from_numpy(
        np.stack([sample["target"].astype(np.int64) for sample in samples])).to(device)
    return images, targets


def confusion_matrix(model, samples, class_count, device, batch_size=2,
                     criterion=None, amp=False):
    model.eval()
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    losses = []
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            images, targets = batch_tensors(batch, device)
            with _autocast(device, amp and device.type == "cuda"):
                logits = model(images)
                if criterion is not None:
                    losses.append(float(criterion(logits, targets)))
            predicted = logits.argmax(dim=1).cpu().numpy().reshape(-1)
            truth = targets.cpu().numpy().reshape(-1)
            valid = truth != 255
            confusion += np.bincount(
                class_count * truth[valid] + predicted[valid],
                minlength=class_count * class_count,
            ).reshape(class_count, class_count)
    return confusion, float(np.mean(losses)) if losses else None


def metrics_from_confusion(matrix, class_names=None):
    diagonal = np.diag(matrix).astype(np.float64)
    gt = matrix.sum(axis=1).astype(np.float64)
    pred = matrix.sum(axis=0).astype(np.float64)
    union = gt + pred - diagonal
    iou = np.divide(diagonal, union, out=np.full_like(diagonal, np.nan), where=union > 0)
    precision = np.divide(diagonal, pred, out=np.full_like(diagonal, np.nan), where=pred > 0)
    recall = np.divide(diagonal, gt, out=np.full_like(diagonal, np.nan), where=gt > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.full_like(diagonal, np.nan), where=(precision + recall) > 0)
    mean_accuracy = np.nanmean(recall) if np.any(~np.isnan(recall)) else float("nan")
    mean_iou = np.nanmean(iou) if np.any(~np.isnan(iou)) else float("nan")
    supported = gt > 0
    supported_miou = float(np.mean(iou[supported])) if np.any(supported) else float("nan")
    if class_names is None or len(class_names) != len(iou):
        class_names = [str(index) for index in range(len(iou))]
    per_class = {}
    for index, name in enumerate(class_names):
        per_class[name] = {
            "channel": index,
            "iou": None if np.isnan(iou[index]) else float(iou[index]),
            "precision": None if np.isnan(precision[index]) else float(precision[index]),
            "recall": None if np.isnan(recall[index]) else float(recall[index]),
            "f1": None if np.isnan(f1[index]) else float(f1[index]),
            "support_pixels": int(gt[index]),
        }
    return {
        "iou": iou.tolist(), "precision": precision.tolist(), "recall": recall.tolist(),
        "f1": f1.tolist(), "support": gt.astype(np.int64).tolist(),
        "mean_iou": float(mean_iou), "mean_pixel_accuracy": float(mean_accuracy),
        "supported_miou": supported_miou,
        "supported_class_count": int(np.count_nonzero(supported)),
        "per_class": per_class,
    }


def class_weights(samples, class_count, clip_max):
    counts = np.zeros(class_count, dtype=np.int64)
    for sample in samples:
        target = sample["target"]
        valid = target != 255
        counts += np.bincount(target[valid], minlength=class_count)
    if np.any(counts == 0):
        raise ValueError(f"Empty training channel(s): {counts.tolist()}")
    median = float(np.median(counts))
    weights = np.sqrt(median / counts.astype(np.float64))
    weights = np.clip(weights, 0.5, clip_max)
    weights /= weights.mean()
    return counts, weights.astype(np.float32)


def dice_loss(logits, targets, class_count):
    valid = targets != 255
    if not torch.any(valid):
        return logits.sum() * 0.0
    safe_targets = targets.masked_fill(~valid, 0)
    one_hot = F.one_hot(safe_targets, num_classes=class_count).permute(0, 3, 1, 2).float()
    valid_f = valid.unsqueeze(1).float()
    probs = logits.softmax(dim=1) * valid_f
    one_hot = one_hot * valid_f
    intersection = (probs * one_hot).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    present = one_hot.sum(dim=(0, 2, 3)) > 0
    score = (2.0 * intersection + 1.0) / (denom + 1.0)
    return 1.0 - score[present].mean()


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _preprocessing_text(height, width):
    return f"RGB float32 / 255; Pillow bilinear resize {width}x{height}; no channel normalization"


def _checkpoint_document(args, model, active, semantic_ids, initialization,
                         initial_checkpoint_sha256, split_path, epoch, best_score):
    return {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "class": "UNet", "in_channels": 3,
            "out_channels": len(active), "base_channels": 32,
            "dropout": float(args.dropout),
            "input_height": int(args.input_height),
            "input_width": int(args.input_width),
        },
        "input_height": int(args.input_height),
        "input_width": int(args.input_width),
        "input_size": [int(args.input_height), int(args.input_width)],
        "dropout": float(args.dropout),
        "model_version": "v2",
        "semantic_ids_by_channel": semantic_ids,
        "class_config_sha256": sha256(args.classes),
        "initial_checkpoint_sha256": initial_checkpoint_sha256,
        "initialization": initialization,
        "split_manifest_sha256": sha256(split_path),
        "model_source_sha256": MODEL_CODE_SHA256,
        "seed": args.seed,
        "epoch": epoch,
        "validation_mean_iou": best_score,
        "scheduler": args.scheduler,
        "dice_weight": args.dice_weight,
        "weight_clip_max": args.weight_clip_max,
        "augment_v2": bool(args.augment_v2),
        "preprocessing": _preprocessing_text(args.input_height, args.input_width),
    }


def _load_initial_state(args, model):
    """Return ``(compatible_state, metadata, initial_checkpoint_sha256)``."""
    if args.from_scratch:
        return None, {
            "strategy": "random_kaiming",
            "loaded_state_entries": [],
            "randomly_initialized": "all model parameters",
        }, None
    source = None
    strategy = None
    expected_sha = None
    if args.initial_checkpoint:
        source = args.initial_checkpoint
        strategy = "v0_transfer"
        expected_sha = args.initial_sha256
        if sha256(source) != expected_sha:
            raise ValueError("Initial checkpoint SHA-256 mismatch")
    elif args.init_from_v1:
        source = DEFAULT_V1_CHECKPOINT if args.init_from_v1 == "__default__" else Path(args.init_from_v1)
        if not source.is_file():
            raise FileNotFoundError(f"v1 warm-start checkpoint not found: {source}")
        strategy = "v1_warm_start"
        expected_sha = sha256(source)
    if source is None:
        return None, {
            "strategy": "random_kaiming",
            "loaded_state_entries": [],
            "randomly_initialized": "all model parameters",
        }, None

    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    model_state = model.state_dict()
    compatible = {key: value for key, value in state.items()
                  if key in model_state and model_state[key].shape == value.shape}
    missing = sorted(set(model_state) - set(compatible))
    unexpected = sorted(set(state) - set(compatible))
    non_head_missing = [key for key in missing if not key.startswith("head.")]
    if non_head_missing:
        raise ValueError(f"initial checkpoint is missing non-head parameters: {non_head_missing}")
    result = model.load_state_dict(compatible, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"unexpected checkpoint keys: {result.unexpected_keys}")
    metadata = {
        "strategy": strategy,
        "source_checkpoint": str(source.resolve()),
        "source_sha256": expected_sha,
        "loaded_state_entries": sorted(compatible),
        "unexpected_state_entries": unexpected,
        "randomly_initialized": missing,
        "source_epoch": checkpoint.get("epoch"),
    }
    return compatible, metadata, expected_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--initial-sha256")
    parser.add_argument("--init-from-v1", nargs="?", const="__default__", default=None,
                        metavar="CHECKPOINT",
                        help="warm-start from a v1 checkpoint; omit the value to use the "
                             "published v1 checkpoint")
    parser.add_argument("--from-scratch", action="store_true",
                        help="random Kaiming initialization for a transfer-learning control")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-name", default="semantic_unet_v1_best.pt")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp", action="store_true", help="mixed precision on CUDA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4,
                        help="reference learning rate; group defaults scale from it")
    parser.add_argument("--backbone-lr", type=float, default=None,
                        help="default: 0.06 * --lr (3e-5 at the default 5e-4)")
    parser.add_argument("--head-lr", type=float, default=None,
                        help="default: 0.6 * --lr (3e-4 at the default 5e-4)")
    parser.add_argument("--input-height", type=int, default=256)
    parser.add_argument("--input-width", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--scheduler", choices=("plateau", "cosine"), default="plateau")
    parser.add_argument("--dice-weight", type=float, default=0.25)
    parser.add_argument("--weight-clip-max", type=float, default=3.0)
    parser.add_argument("--augment-v2", action="store_true",
                        help="scale 0.75-1.25, +-8 deg rotation, flip, crop/pad, color jitter")
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"refusing to write into non-empty output directory {args.output_dir}")
    if args.input_height <= 0 or args.input_width <= 0:
        parser.error("input dimensions must be positive")
    if args.input_height % 16 or args.input_width % 16:
        parser.error("input dimensions must be divisible by 16 for the four-level U-Net")
    if not 0.0 <= args.dropout <= 1.0:
        parser.error("--dropout must be in [0,1]")
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("batch size, epochs and patience must be positive")
    if args.dice_weight < 0.0:
        parser.error("--dice-weight must be non-negative")
    if args.weight_clip_max < 0.5:
        parser.error("--weight-clip-max must be >= 0.5")
    if args.from_scratch and (args.initial_checkpoint or args.init_from_v1):
        parser.error("--from-scratch cannot be combined with an initial checkpoint")
    if args.initial_checkpoint and args.init_from_v1:
        parser.error("choose either --initial-checkpoint or --init-from-v1")
    if args.initial_checkpoint and not args.initial_sha256:
        parser.error("--initial-checkpoint requires --initial-sha256")
    if args.initial_sha256 and not args.initial_checkpoint:
        parser.error("--initial-sha256 requires --initial-checkpoint")
    if Path(args.checkpoint_name).name != args.checkpoint_name:
        parser.error("--checkpoint-name must be a plain file name")

    backbone_lr = args.backbone_lr if args.backbone_lr is not None else args.lr * 0.06
    head_lr = args.head_lr if args.head_lr is not None else args.lr * 0.6
    if backbone_lr <= 0 or head_lr <= 0:
        parser.error("learning rates must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("checkpoints", "logs"):
        (args.output_dir / subdir).mkdir(exist_ok=True)

    config = json.loads(args.classes.read_text())
    active = sorted((item for item in config["classes"] if item.get("trainable")),
                    key=lambda item: int(item["train_index"]))
    semantic_ids = [int(item["id"]) for item in active]
    semantic_to_train = {int(item["id"]): int(item["train_index"]) for item in active}
    if semantic_to_train != {class_id: index for index, class_id in enumerate(semantic_ids)}:
        raise ValueError("Train indices must be contiguous in semantic class order")
    known_ids = {int(item["id"]) for item in config["classes"]}
    class_names = [item.get("name_en", item.get("key", str(item["id"]))) for item in active]
    input_size = (args.input_height, args.input_width)

    split_path = args.split_manifest.resolve()
    split_doc = json.loads(split_path.read_text())
    if "train" not in split_doc["splits"] or "validation" not in split_doc["splits"]:
        raise ValueError("split manifest must contain train and validation")
    if "test" not in split_doc["splits"]:
        raise ValueError("split manifest must contain a primary test split")
    train = load_samples(split_doc["splits"]["train"], semantic_to_train, input_size, known_ids)
    validation = load_samples(split_doc["splits"]["validation"], semantic_to_train,
                              input_size, known_ids)
    test = load_samples(split_doc["splits"]["test"], semantic_to_train, input_size, known_ids)
    test_far = None
    if split_doc["splits"].get("test_7m_far"):
        test_far = load_samples(split_doc["splits"]["test_7m_far"], semantic_to_train,
                                input_size, known_ids)
    counts, weights = class_weights(train, len(active), args.weight_clip_max)

    device = resolve_device(args.device)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    seed_everything(args.seed)
    amp_enabled = bool(args.amp and device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = UNet(in_channels=3, out_channels=len(active), base_channels=32,
                 dropout=args.dropout).to(device)
    kaiming_init(model)
    _, initialization, initial_checkpoint_sha256 = _load_initial_state(args, model)
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    backbone_params = [p for name, p in model.named_parameters() if not name.startswith("head.")]
    head_params = [p for name, p in model.named_parameters() if name.startswith("head.")]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": backbone_lr, "name": "backbone"},
        {"params": head_params, "lr": head_lr, "name": "new_multiclass_head"},
    ], weight_decay=1e-4)
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
    scaler = _grad_scaler(amp_enabled)
    weight_tensor = torch.from_numpy(weights).to(device)
    ce = torch.nn.CrossEntropyLoss(weight=weight_tensor, ignore_index=255)
    best_score = -1.0
    best_epoch = 0
    stale = 0
    rows = []
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train)))
        random.shuffle(order)
        epoch_losses, epoch_ce, epoch_dice = [], [], []
        for offset in range(0, len(order), args.batch_size):
            selected = [train[i] for i in order[offset:offset + args.batch_size]]
            images, targets = training_batch(selected, input_size, args.augment_v2)
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp_enabled):
                logits = model(images)
                ce_loss = ce(logits, targets)
                d_loss = dice_loss(logits, targets, len(active))
                loss = ce_loss + args.dice_weight * d_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            epoch_losses.append(float(loss.detach()))
            epoch_ce.append(float(ce_loss.detach()))
            epoch_dice.append(float(d_loss.detach()))

        val_matrix, val_loss = confusion_matrix(
            model, validation, len(active), device, args.batch_size, ce, amp_enabled)
        val_metrics = metrics_from_confusion(val_matrix, class_names)
        if args.scheduler == "plateau":
            scheduler.step(val_metrics["mean_iou"])
        else:
            scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)),
            "train_cross_entropy": float(np.mean(epoch_ce)),
            "train_dice_loss": float(np.mean(epoch_dice)),
            "validation_loss": val_loss,
            "validation_mean_iou": val_metrics["mean_iou"],
            "validation_supported_miou": val_metrics["supported_miou"],
            "validation_mean_pixel_accuracy": val_metrics["mean_pixel_accuracy"],
            "backbone_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"],
            "max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        if val_metrics["mean_iou"] > best_score + 1e-5:
            best_score = val_metrics["mean_iou"]
            best_epoch = epoch
            stale = 0
            best_path = args.output_dir / "checkpoints" / args.checkpoint_name
            torch.save(_checkpoint_document(
                args, model, active, semantic_ids, initialization,
                initial_checkpoint_sha256, split_path, epoch, best_score), best_path)
        else:
            stale += 1
        if stale >= args.patience:
            print(f"early stopping after epoch {epoch}; best epoch {best_epoch}", flush=True)
            break

    elapsed = time.perf_counter() - start_time
    save_csv(args.output_dir / "logs" / "epoch_metrics.csv", rows)
    best_path = args.output_dir / "checkpoints" / args.checkpoint_name
    if not best_path.is_file():
        raise RuntimeError("training did not produce a best checkpoint")
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"], strict=True)
    model.to(device)

    validation_eval = confusion_matrix(
        model, validation, len(active), device, args.batch_size, ce, amp_enabled)
    test_eval = confusion_matrix(
        model, test, len(active), device, args.batch_size, ce, amp_enabled)
    validation_metrics = metrics_from_confusion(validation_eval[0], class_names)
    test_metrics = metrics_from_confusion(test_eval[0], class_names)
    far_metrics = None
    if test_far is not None:
        far_eval = confusion_matrix(
            model, test_far, len(active), device, args.batch_size, ce, amp_enabled)
        far_metrics = {
            "frame_count": len(test_far),
            "loss": far_eval[1],
            "confusion_matrix": far_eval[0].tolist(),
            "metrics": metrics_from_confusion(far_eval[0], class_names),
        }

    gpu_memory_mib = (torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                      if device.type == "cuda" else 0.0)
    summary = {
        "device": str(device), "cuda_available": bool(torch.cuda.is_available()),
        "amp": amp_enabled, "torch_version": torch.__version__, "threads": args.threads,
        "seed": args.seed, "epochs_completed": len(rows), "best_epoch": best_epoch,
        "best_validation_mean_iou": best_score,
        "best_validation_metrics": validation_metrics,
        "best_validation_confusion_matrix": validation_eval[0].tolist(),
        "input_height": args.input_height, "input_width": args.input_width,
        "input_size": list(input_size), "dropout": args.dropout, "model_version": "v2",
        "scheduler": args.scheduler, "dice_weight": args.dice_weight,
        "weight_clip_max": args.weight_clip_max, "augment_v2": bool(args.augment_v2),
        "train_class_pixel_counts": counts.tolist(),
        "class_weights": weights.tolist(), "elapsed_training_seconds": elapsed,
        "max_rss_mib": max(row["max_rss_mib"] for row in rows),
        "gpu_memory_mib": gpu_memory_mib,
        "test_frame_count": len(test),
        "test": {
            "frame_count": len(test),
            "loss": test_eval[1],
            "confusion_matrix": test_eval[0].tolist(),
            "metrics": test_metrics,
            "supported_miou": test_metrics["supported_miou"],
            "per_class_iou": {name: value["iou"]
                              for name, value in test_metrics["per_class"].items()},
        },
        "test_supported_miou": test_metrics["supported_miou"],
        "test_per_class_iou": {name: value["iou"]
                               for name, value in test_metrics["per_class"].items()},
        "test_7m_far": far_metrics,
        "test_7m_far_supported_miou": (
            far_metrics["metrics"]["supported_miou"] if far_metrics else None),
        "initial_checkpoint": initialization.get("source_checkpoint"),
        "initial_checkpoint_sha256": initial_checkpoint_sha256,
        "initialization_strategy": initialization["strategy"],
        "transferred_state_entry_count": len(initialization.get("loaded_state_entries", [])),
        "transferred_parameters": initialization.get("loaded_state_entries", []),
        "reinitialized_parameters": initialization.get("randomly_initialized", []),
        "transferred_parameter_elements": int(sum(
            parameter.numel() for name, parameter in model.named_parameters()
            if name in set(initialization.get("loaded_state_entries", [])))),
        "reinitialized_parameter_elements": int(sum(
            parameter.numel() for name, parameter in model.named_parameters()
            if name not in set(initialization.get("loaded_state_entries", [])))),
        "total_model_parameter_elements": int(sum(p.numel() for p in model.parameters())),
        "model_source_sha256": MODEL_CODE_SHA256,
        "split_manifest": str(split_path), "split_manifest_sha256": sha256(split_path),
        "checkpoint": str(best_path.resolve()), "checkpoint_sha256": sha256(best_path),
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "train_config.json").write_text(json.dumps({
        "initialization_strategy": initialization["strategy"],
        "initial_checkpoint": summary["initial_checkpoint"],
        "initial_checkpoint_sha256": initial_checkpoint_sha256,
        "epochs_max": args.epochs, "early_stopping_patience": args.patience,
        "batch_size": args.batch_size, "seed": args.seed, "threads": args.threads,
        "device": str(device), "amp": amp_enabled,
        "optimizer": "AdamW", "reference_learning_rate": args.lr,
        "backbone_learning_rate": backbone_lr, "new_head_learning_rate": head_lr,
        "weight_decay": 1e-4,
        "scheduler": ("ReduceLROnPlateau(mode=max,factor=0.5,patience=3,min_lr=1e-6)"
                      if args.scheduler == "plateau" else
                      f"CosineAnnealingLR(T_max={max(1, args.epochs)},eta_min=1e-6)"),
        "loss": (f"weighted CrossEntropy(ignore_id=255) + {args.dice_weight} * "
                 "multiclass soft Dice"),
        "augmentation": ("v2: scale 0.75-1.25, rotation +-8 deg, crop/pad, hflip p=0.5, "
                         "brightness/contrast/color jitter 0.82-1.18"
                         if args.augment_v2 else
                         "legacy: hflip p=0.5; brightness/contrast [0.88,1.12] p=0.8"),
        "input_size": [args.input_height, args.input_width],
        "input_height": args.input_height, "input_width": args.input_width,
        "dropout": args.dropout, "scheduler_name": args.scheduler,
        "semantic_ids_by_channel": semantic_ids,
        "trainable_classes": [{"id": int(item["id"]), "key": item["key"],
                               "train_index": int(item["train_index"])} for item in active],
        "model": {"class": "UNet", "in_channels": 3, "out_channels": len(active),
                  "base_channels": 32, "dropout": args.dropout},
        "train_frames": len(train), "validation_frames": len(validation),
        "test_frames": len(test), "test_7m_far_frames": len(test_far) if test_far else 0,
        "split_manifest_sha256": sha256(split_path), "classes_sha256": sha256(args.classes),
        "checkpoint_name": args.checkpoint_name,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()