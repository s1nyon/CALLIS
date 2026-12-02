#!/usr/bin/env python3
"""Train the lightweight OpenVocabFPNDecoder on 105 m high-altitude GT masks.

The OpenCLIP ConvNeXt-Base-W trunk of ``OpenVocabAerialSegmenter`` is kept fully
frozen and in eval mode; only ``model.decoder`` receives gradients.  The native
stride-32 CLIP embedding is preserved through the decoder's residual anchor and
an explicit cosine-preservation loss so that the open-vocabulary text alignment
survives fine-tuning.

Data split is spatial, not random: frames are sorted by ``uav_xyz[0]`` (X along
the city block) and the top ``val_fraction`` contiguous X region is held out, so
neighbouring frames can never leak between train and validation.

Example
-------
python3 train_open_vocab_convnext.py \
    --manifest /data/high_alt/manifest.json \
    --out-checkpoint artifacts/models/open_vocab_convnext_decoder.pt \
    --out-dir artifacts/runs/open_vocab_convnext
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from open_vocab_convnext_fpn import (  # noqa: E402
    CLIP_MEAN,
    CLIP_STD,
    DEFAULT_CALLIS_OPEN_PROMPTS,
    TRAINABLE_IDS,
    OpenVocabAerialSegmenter,
    compute_open_vocab_loss,
)

NUM_CLASSES = len(TRAINABLE_IDS)
IGNORE_INDEX = -1
NUM_WORKERS = 2
PREVIEW_COUNT = 4

# RGB visualization palette, aligned with TRAINABLE_IDS
# (Road, Building, Vegetation, Sidewalk, Terrain, Vehicle, Other).
CLASS_PALETTE = np.asarray(
    [
        (120, 120, 120),  # 1 Road
        (239, 83, 80),    # 2 Building
        (102, 187, 106),  # 3 Vegetation
        (255, 213, 79),   # 5 Sidewalk
        (161, 136, 127),  # 6 Terrain
        (66, 165, 245),   # 7 Vehicle
        (171, 71, 188),   # 8 Other
    ],
    dtype=np.uint8,
)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch so runs are reproducible."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def build_mask_lut() -> np.ndarray:
    """Map raw uint8 mask ids to 0..6 channels, everything else to -1."""
    lut = np.full(256, IGNORE_INDEX, dtype=np.int16)
    for channel, class_id in enumerate(TRAINABLE_IDS):
        lut[int(class_id)] = channel
    return lut


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = np.asarray(
            ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8
        )
    return np.ascontiguousarray(rgb)


def _read_mask(path: Path) -> np.ndarray:
    """Load a label mask without palette remapping, return uint8 ``(H, W)``."""
    with Image.open(path) as image:
        arr = np.asarray(image)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (TypeError, AttributeError):  # older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _resolve_manifest_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_manifest(manifest_path: Path) -> List[dict]:
    """Read manifest.json and normalize every frame entry."""
    manifest_path = Path(manifest_path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_frames = payload.get("frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError(f"Manifest {manifest_path} contains no 'frames' list")

    base = manifest_path.parent
    frames: List[dict] = []
    for position, raw in enumerate(raw_frames):
        if not isinstance(raw, dict):
            raise ValueError(f"Frame {position} in manifest is not an object")
        for key in ("image_path", "mask_path", "uav_xyz"):
            if key not in raw:
                raise ValueError(f"Frame {position} is missing '{key}'")
        xyz = raw["uav_xyz"]
        if len(xyz) != 3:
            raise ValueError(f"Frame {position} has malformed uav_xyz={xyz!r}")
        frames.append(
            {
                "index": int(raw.get("index", position)),
                "stamp_s": raw.get("stamp_s"),
                "image_path": _resolve_manifest_path(raw["image_path"], base),
                "mask_path": _resolve_manifest_path(raw["mask_path"], base),
                "uav_xyz": [float(v) for v in xyz],
            }
        )
    return frames


def split_frames_spatially(
    frames: Sequence[dict], val_fraction: float
) -> Tuple[List[dict], List[dict], float]:
    """Hold out the top contiguous X region; never split frames of equal X."""
    ordered = sorted(frames, key=lambda f: f["uav_xyz"][0])
    total = len(ordered)
    if total < 2:
        raise ValueError("Need at least two frames for a spatial train/val split")

    n_val = int(round(total * float(val_fraction)))
    n_val = min(max(n_val, 1), total - 1)
    boundary = total - n_val
    # Equal X values straddling the cut would leak spatially adjacent frames.
    while (
        boundary > 1
        and ordered[boundary - 1]["uav_xyz"][0] >= ordered[boundary]["uav_xyz"][0]
    ):
        boundary -= 1
    boundary = max(1, boundary)

    split_x = float(ordered[boundary]["uav_xyz"][0])
    train_frames = ordered[:boundary]
    val_frames = ordered[boundary:]
    return train_frames, val_frames, split_x


def compute_class_weights(counts: np.ndarray) -> np.ndarray:
    """Inverse-log-frequency weights, normalized and clipped to [0.5, 4.0]."""
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    total = float(counts.sum())
    if counts.size != NUM_CLASSES or total <= 0.0:
        return np.ones(NUM_CLASSES, dtype=np.float32)
    frequency = counts / total
    inverse_log = 1.0 / np.log(1.02 + frequency)
    weights = inverse_log / inverse_log.mean()
    return np.clip(weights, 0.5, 4.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def _apply_color_jitter(rng: random.Random, rgb: np.ndarray) -> np.ndarray:
    """Mild brightness / contrast / saturation jitter on float ``(H, W, 3)``."""
    brightness = rng.uniform(0.85, 1.15)
    contrast = rng.uniform(0.85, 1.15)
    saturation = rng.uniform(0.85, 1.15)

    out = rgb * brightness
    mean = out.mean(axis=(0, 1), keepdims=True)
    out = (out - mean) * contrast + mean
    gray = out @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    out = gray[..., None] + (out - gray[..., None]) * saturation
    return np.clip(out, 0.0, 1.0)


class AerialFrameDataset(Dataset):
    """RGB + remapped mask pairs with strong aerial augmentation for training."""

    def __init__(
        self,
        frames: Sequence[dict],
        input_size: int,
        train: bool,
        lut: np.ndarray,
        seed: int = 42,
    ) -> None:
        self.frames = list(frames)
        self.input_size = int(input_size)
        self.train = bool(train)
        self.lut = lut
        self.seed = int(seed)
        self._rng: Optional[random.Random] = None
        self._worker_id = -1

    def __len__(self) -> int:
        return len(self.frames)

    def _get_rng(self) -> random.Random:
        info = torch.utils.data.get_worker_info()
        worker_id = info.id if info is not None else 0
        if self._rng is None or self._worker_id != worker_id:
            self._worker_id = worker_id
            self._rng = random.Random(self.seed * 1009 + worker_id * 7919)
        return self._rng

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        frame = self.frames[index]
        rgb = _read_rgb(frame["image_path"])
        raw_mask = _read_mask(frame["mask_path"])
        if rgb.shape[:2] != raw_mask.shape[:2]:
            raise ValueError(
                f"Image/mask size mismatch for frame {frame['index']}: "
                f"{rgb.shape[:2]} vs {raw_mask.shape[:2]}"
            )

        size = self.input_size
        if self.train:
            rng = self._get_rng()
            if rng.random() < 0.5:
                rgb = rgb[:, ::-1]
                raw_mask = raw_mask[:, ::-1]
            if rng.random() < 0.5:
                rgb = rgb[::-1]
                raw_mask = raw_mask[::-1]
            rotations = rng.randrange(4)
            if rotations:
                rgb = np.rot90(rgb, rotations)
                raw_mask = np.rot90(raw_mask, rotations)

            # Random multi-altitude scale crop relative to full frame (simulates 75-105 m AGL
            # while keeping full-frame 105 m scale well represented).
            height, width = rgb.shape[:2]
            full_side = min(height, width)
            if rng.random() < 0.65:
                scale = rng.uniform(0.72, 1.0)
                crop = max(32, min(int(round(full_side * scale)), height, width))
                top = rng.randrange(0, height - crop + 1)
                left = rng.randrange(0, width - crop + 1)
                rgb = rgb[top : top + crop, left : left + crop]
                raw_mask = raw_mask[top : top + crop, left : left + crop]

            rgb = np.asarray(
                Image.fromarray(np.ascontiguousarray(rgb)).resize(
                    (size, size), Image.BILINEAR
                ),
                dtype=np.uint8,
            )
            raw_mask = np.asarray(
                Image.fromarray(np.ascontiguousarray(raw_mask)).resize(
                    (size, size), Image.NEAREST
                ),
                dtype=np.uint8,
            )
            rgb_float = _apply_color_jitter(
                rng, rgb.astype(np.float32) / 255.0
            )
            rgb_u8 = (rgb_float * 255.0 + 0.5).astype(np.uint8)
        else:
            rgb_u8 = np.asarray(
                Image.fromarray(np.ascontiguousarray(rgb)).resize(
                    (size, size), Image.BILINEAR
                ),
                dtype=np.uint8,
            )
            raw_mask = np.asarray(
                Image.fromarray(np.ascontiguousarray(raw_mask)).resize(
                    (size, size), Image.NEAREST
                ),
                dtype=np.uint8,
            )
            rgb_float = rgb_u8.astype(np.float32) / 255.0

        target = self.lut[raw_mask].astype(np.int64)

        image = torch.from_numpy(
            np.ascontiguousarray(rgb_float.transpose(2, 0, 1))
        ).float()
        mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(CLIP_STD, dtype=torch.float32).view(3, 1, 1)
        image = (image - mean) / std

        return {
            "image": image,
            "target": torch.from_numpy(target),
            "rgb_u8": torch.from_numpy(
                np.ascontiguousarray(rgb_u8.transpose(2, 0, 1))
            ),
            "index": torch.tensor(index, dtype=torch.long),
        }


class MaskStatisticsDataset(Dataset):
    """Per-frame remapped class histograms used for class weighting."""

    def __init__(self, frames: Sequence[dict], lut: np.ndarray) -> None:
        self.frames = list(frames)
        self.lut = lut

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> torch.Tensor:
        mask = _read_mask(self.frames[index]["mask_path"])
        channels = self.lut[mask]
        counts = np.bincount(
            channels[channels >= 0].ravel(), minlength=NUM_CLASSES
        )
        return torch.from_numpy(counts.astype(np.int64))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def confusion_to_metrics(confusion: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Return per-class IoU, mIoU over GT-present classes, and pixel accuracy."""
    confusion = np.asarray(confusion, dtype=np.int64)
    intersection = np.diag(confusion).astype(np.float64)
    gt_counts = confusion.sum(axis=1).astype(np.float64)
    pred_counts = confusion.sum(axis=0).astype(np.float64)
    union = gt_counts + pred_counts - intersection
    iou = np.where(
        union > 0.0, intersection / np.maximum(union, 1e-12), np.nan
    )
    present = gt_counts > 0.0
    miou = float(np.mean(iou[present])) if bool(present.any()) else 0.0
    total = float(gt_counts.sum())
    pixel_acc = float(intersection.sum() / total) if total > 0.0 else 0.0
    return iou, miou, pixel_acc


def evaluate(
    model: OpenVocabAerialSegmenter,
    loader: DataLoader,
    text_protos: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    input_size: int,
) -> dict:
    """Full-resolution validation: confusion matrix, mIoU, and CLIP cosine."""
    model.eval()
    confusion = torch.zeros(
        NUM_CLASSES * NUM_CLASSES, dtype=torch.int64, device=device
    )
    cosine_sum = 0.0
    cosine_count = 0

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            with _autocast(device, use_amp):
                logits, f_dense, f_clip = model.forward_logits(
                    images, text_protos, out_hw=(input_size, input_size)
                )
            predictions = logits.argmax(dim=1)
            valid = targets != IGNORE_INDEX
            if bool(valid.any()):
                flat = targets[valid] * NUM_CLASSES + predictions[valid]
                confusion += torch.bincount(
                    flat, minlength=NUM_CLASSES * NUM_CLASSES
                )

            pooled = F.normalize(
                F.adaptive_avg_pool2d(
                    f_dense.float(), f_clip.shape[-2:]
                ),
                dim=1,
            )
            anchor = F.normalize(f_clip.float(), dim=1)
            cosine = float((pooled * anchor).sum(dim=1).mean().item())
            cosine_sum += cosine * images.shape[0]
            cosine_count += int(images.shape[0])

    matrix = (
        confusion.reshape(NUM_CLASSES, NUM_CLASSES).cpu().numpy().astype(np.int64)
    )
    per_class_iou, miou, pixel_acc = confusion_to_metrics(matrix)
    clip_cosine = cosine_sum / cosine_count if cosine_count else 0.0
    return {
        "confusion": matrix,
        "per_class_iou": per_class_iou,
        "miou": miou,
        "pixel_acc": pixel_acc,
        "clip_cosine": clip_cosine,
    }


# ---------------------------------------------------------------------------
# Preview rendering
# ---------------------------------------------------------------------------


def _colorize(channel_map: np.ndarray) -> np.ndarray:
    canvas = np.zeros((*channel_map.shape, 3), dtype=np.uint8)
    valid = channel_map >= 0
    canvas[valid] = CLASS_PALETTE[channel_map[valid]]
    return canvas


def save_val_previews(
    model: OpenVocabAerialSegmenter,
    dataset: AerialFrameDataset,
    text_protos: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    input_size: int,
    out_dir: Path,
) -> List[Path]:
    """Write ``PREVIEW_COUNT`` side-by-side ``RGB | GT | Pred`` PNGs."""
    if len(dataset) == 0:
        return []
    preview_dir = Path(out_dir) / "val_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    count = min(PREVIEW_COUNT, len(dataset))
    positions = np.unique(
        np.linspace(0, len(dataset) - 1, num=count).round().astype(int)
    )
    separator = np.full((input_size, 4, 3), 255, dtype=np.uint8)

    model.eval()
    saved: List[Path] = []
    with torch.inference_mode():
        for order, position in enumerate(positions):
            sample = dataset[int(position)]
            image = sample["image"].unsqueeze(0).to(device)
            with _autocast(device, use_amp):
                logits, _, _ = model.forward_logits(
                    image, text_protos, out_hw=(input_size, input_size)
                )
            prediction = logits.argmax(dim=1)[0].cpu().numpy().astype(np.int16)
            target = sample["target"].numpy().astype(np.int16)
            rgb = sample["rgb_u8"].permute(1, 2, 0).numpy().astype(np.uint8)

            panel = np.concatenate(
                [rgb, separator, _colorize(target), separator, _colorize(prediction)],
                axis=1,
            )
            path = preview_dir / f"val_preview_{order:02d}_frame{int(position):04d}.png"
            Image.fromarray(panel).save(path)
            saved.append(path)
    return saved


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train only the OpenVocabFPNDecoder of OpenVocabAerialSegmenter on "
            "105 m high-altitude GT masks with a frozen OpenCLIP ConvNeXt trunk."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--distill-weight", type=float, default=0.30)
    parser.add_argument("--dice-weight", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.input_size < 128 or args.input_size % 32 != 0:
        parser.error("--input-size must be >= 128 and divisible by 32")
    if not 0.0 < args.val_fraction < 1.0:
        parser.error("--val-fraction must lie strictly inside (0, 1)")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    seed_everything(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    input_size = int(args.input_size)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_checkpoint.parent.mkdir(parents=True, exist_ok=True)

    # ---- data ------------------------------------------------------------
    frames = load_manifest(args.manifest)
    missing = [
        str(path)
        for frame in frames
        for path in (frame["image_path"], frame["mask_path"])
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Manifest references missing files, e.g.: " + ", ".join(missing[:5])
        )

    train_frames, val_frames, split_x = split_frames_spatially(
        frames, args.val_fraction
    )
    print(
        "[split] spatial holdout on uav_xyz[0] (X along the city block), no "
        "random frame leakage"
    )
    print(
        f"[split] X boundary = {split_x:.3f} m "
        f"(train X < {split_x:.3f} <= val X)"
    )
    print(
        f"[split] train X range = [{train_frames[0]['uav_xyz'][0]:.3f}, "
        f"{train_frames[-1]['uav_xyz'][0]:.3f}] m"
    )
    print(
        f"[split] val X range   = [{val_frames[0]['uav_xyz'][0]:.3f}, "
        f"{val_frames[-1]['uav_xyz'][0]:.3f}] m"
    )
    print(
        f"[split] train frames = {len(train_frames)} | "
        f"val frames = {len(val_frames)} | total = {len(frames)}"
    )

    lut = build_mask_lut()

    # Inverse-log-frequency class weights from the training masks only.
    stats_loader = DataLoader(
        MaskStatisticsDataset(train_frames, lut),
        batch_size=8,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for chunk in stats_loader:
        class_counts += chunk.sum(dim=0).numpy()
    class_weights_np = compute_class_weights(class_counts)
    frequencies = class_counts / max(int(class_counts.sum()), 1)
    print("[weights] inverse-log-frequency class weights (clipped to [0.5, 4.0]):")
    for channel, class_id in enumerate(TRAINABLE_IDS):
        name = DEFAULT_CALLIS_OPEN_PROMPTS[class_id][0]
        print(
            f"[weights]   ch{channel} id={class_id:<3d} {name:<11s} "
            f"freq={frequencies[channel]:.5f} weight={class_weights_np[channel]:.3f}"
        )
    class_weights = torch.from_numpy(class_weights_np).to(device)

    train_dataset = AerialFrameDataset(
        train_frames, input_size, train=True, lut=lut, seed=args.seed
    )
    val_dataset = AerialFrameDataset(
        val_frames, input_size, train=False, lut=lut, seed=args.seed
    )
    loader_kwargs = dict(
        batch_size=int(args.batch_size),
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )
    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(int(args.seed))
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=shuffle_generator,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset, shuffle=False, drop_last=False, **loader_kwargs
    )

    # ---- model -----------------------------------------------------------
    model = OpenVocabAerialSegmenter(
        model_name="convnext_base_w",
        pretrained="laion2b_s13b_b82k_augreg",
        fpn_dim=256,
        device=device,
        input_size=input_size,
    )
    trainable_params = [p for p in model.decoder.parameters() if p.requires_grad]
    frozen_params = sum(p.numel() for p in model.clip_model.parameters())
    print(
        f"[model] device={device.type} | frozen CLIP params={frozen_params / 1e6:.1f}M | "
        f"trainable decoder params={sum(p.numel() for p in trainable_params) / 1e6:.2f}M"
    )

    class_ids, class_names, text_protos = model.encode_prompt_bank(
        DEFAULT_CALLIS_OPEN_PROMPTS
    )
    if list(np.asarray(class_ids).tolist()) != list(TRAINABLE_IDS):
        raise RuntimeError(
            "Prompt bank class order does not match TRAINABLE_IDS: "
            f"{np.asarray(class_ids).tolist()} vs {list(TRAINABLE_IDS)}"
        )
    print(f"[model] open-vocab classes: {', '.join(class_names)}")

    optimizer = torch.optim.AdamW(
        model.decoder.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(args.epochs), eta_min=float(args.lr) * 0.01
    )
    scaler = _make_grad_scaler(use_amp)

    # ---- training --------------------------------------------------------
    best_miou = -1.0
    best_epoch = -1
    best_metrics: Dict[str, object] = {}
    history: List[dict] = []

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        started = time.monotonic()
        running = {"loss": 0.0, "ce": 0.0, "dice": 0.0, "distill": 0.0}
        seen = 0

        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, use_amp):
                logits, f_dense, f_clip = model.forward_logits(
                    images, text_protos, out_hw=(input_size, input_size)
                )
                losses = compute_open_vocab_loss(
                    logits,
                    targets,
                    f_dense,
                    f_clip,
                    class_weights=class_weights,
                    ignore_index=IGNORE_INDEX,
                    dice_weight=float(args.dice_weight),
                    distill_weight=float(args.distill_weight),
                )
            scaler.scale(losses["loss"]).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = int(images.shape[0])
            seen += batch_size
            for key in running:
                running[key] += float(losses[key].detach().item()) * batch_size

        learning_rate = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_metrics = {
            key: (value / seen if seen else 0.0) for key, value in running.items()
        }

        val = evaluate(
            model, val_loader, text_protos, device, use_amp, input_size
        )
        elapsed = time.monotonic() - started
        per_class = {
            name: (None if not np.isfinite(val["per_class_iou"][i]) else float(val["per_class_iou"][i]))
            for i, name in enumerate(class_names)
        }
        entry = {
            "epoch": epoch,
            "lr": learning_rate,
            "train_loss": train_metrics["loss"],
            "train_ce": train_metrics["ce"],
            "train_dice": train_metrics["dice"],
            "train_distill": train_metrics["distill"],
            "val_miou": val["miou"],
            "val_pixel_acc": val["pixel_acc"],
            "val_clip_cosine_sim": val["clip_cosine"],
            "val_per_class_iou": per_class,
            "epoch_seconds": elapsed,
        }
        history.append(entry)

        improved = val["miou"] > best_miou
        mark = " | best -> checkpoint saved" if improved else ""
        print(
            f"[train] epoch {epoch:02d}/{args.epochs} | "
            f"loss={train_metrics['loss']:.4f} "
            f"(ce={train_metrics['ce']:.4f} dice={train_metrics['dice']:.4f} "
            f"distill={train_metrics['distill']:.4f}) | lr={learning_rate:.2e} | "
            f"{elapsed:.1f}s"
        )
        print(
            f"[val]   epoch {epoch:02d}/{args.epochs} | mIoU={val['miou']:.4f} | "
            f"acc={val['pixel_acc']:.4f} | clip_cos={val['clip_cosine']:.4f}"
            f"{mark}"
        )

        if improved:
            best_miou = float(val["miou"])
            best_epoch = int(epoch)
            best_metrics = {
                "epoch": best_epoch,
                "miou": best_miou,
                "pixel_acc": float(val["pixel_acc"]),
                "clip_cosine": float(val["clip_cosine"]),
                "per_class_iou": per_class,
            }
            metadata = {
                "epoch": best_epoch,
                "best_val_miou": best_miou,
                "per_class_iou": per_class,
                "val_pixel_acc": float(val["pixel_acc"]),
                "val_clip_cosine_sim": float(val["clip_cosine"]),
                "class_names": list(class_names),
                "trainable_ids": list(TRAINABLE_IDS),
                "train_frames": len(train_frames),
                "val_frames": len(val_frames),
                "spatial_split_x_m": float(split_x),
                "input_size": input_size,
                "val_fraction": float(args.val_fraction),
                "seed": int(args.seed),
            }
            model.save_decoder_checkpoint(
                args.out_checkpoint, metadata=metadata
            )

    if best_epoch < 0:
        raise RuntimeError("Training finished without a validation evaluation")

    # ---- final artifacts -------------------------------------------------
    model.load_decoder_checkpoint(args.out_checkpoint)
    model.eval()
    previews = save_val_previews(
        model,
        val_dataset,
        text_protos,
        device,
        use_amp,
        input_size,
        args.out_dir,
    )

    metrics = {
        "best_epoch": best_epoch,
        "best_val_miou": float(best_metrics["miou"]),
        "per_class_iou": best_metrics["per_class_iou"],
        "val_pixel_acc": float(best_metrics["pixel_acc"]),
        "val_clip_cosine_sim": float(best_metrics["clip_cosine"]),
        "train_frames": len(train_frames),
        "val_frames": len(val_frames),
        "spatial_split_x_m": float(split_x),
        "class_names": list(class_names),
        "trainable_ids": list(TRAINABLE_IDS),
        "checkpoint": str(args.out_checkpoint),
        "manifest": str(args.manifest),
        "history": history,
    }
    metrics_path = Path(args.out_dir) / "train_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, allow_nan=False)

    print(
        f"[done] best epoch={best_epoch} | best val mIoU={best_miou:.4f} | "
        f"pixel acc={best_metrics['pixel_acc']:.4f} | "
        f"clip cosine={best_metrics['clip_cosine']:.4f}"
    )
    print(f"[done] checkpoint -> {args.out_checkpoint}")
    print(f"[done] metrics    -> {metrics_path}")
    print(f"[done] previews   -> {len(previews)} PNGs under "
          f"{Path(args.out_dir) / 'val_previews'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())