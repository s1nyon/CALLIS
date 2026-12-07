#!/usr/bin/env python3
"""Fine-tune a lightweight FPN on a frozen LAION-2B ConvNeXt-Base-W CLIP trunk.

This is the low-altitude, forward-oblique (30 deg) counterpart of
``train_open_vocab_convnext.py``.  It reuses :class:`OpenVocabAerialSegmenter`
from ``open_vocab_convnext_fpn.py`` (frozen visual *and* text towers) and trains
only :class:`OpenVocabFPNDecoder`, keeping the open-vocabulary CLIP prior intact
so that the resulting compact decoder-only checkpoint generalises from the
418-frame train split to the far end of the 7 m street corridor
(``test_7m_far``) and to the cross-route 10 m split (``test``).

Pipeline
--------
1. Read ``split_manifest_v2.json`` (``splits.{train,validation,test,test_7m_far}``,
   each frame carries absolute ``image`` / ``mask`` paths).
2. Encode ``LOW_ALT_OBLIQUE_PROMPTS`` with low-altitude oblique templates into
   seven L2-normalised text prototypes ``[7, 640]``.
3. Train the FPN with inverted-log-frequency weighted cross entropy, multi-class
   soft Dice and a cosine preservation loss against the frozen stride-32 CLIP
   anchor (``dense_embed`` vs. up-sampled ``native_embed``).
4. Select the best epoch by validation ``supported_miou`` and evaluate the best
   checkpoint on ``validation``, ``test_7m_far`` and ``test``.
5. Write ``training_summary.json``, ``epoch_metrics.csv`` and the compact
   decoder-only checkpoint (~15 MB), then print its SHA-256.

The checkpoint schema is::

    {
        "schema_version": 3,
        "architecture": "convnext_clip_fpn",
        "model_name": "convnext_base_w",
        "pretrained": "laion2b_s13b_b82k_augreg",
        "fpn_dim": 256,
        "input_height": 384,
        "input_width": 512,
        "semantic_ids_by_channel": [1, 2, 3, 5, 6, 7, 8],
        "decoder_state_dict": {...},
        "text_prototypes": FloatTensor[7, 640],
        "logit_scale": 22.0,
        "best_val_miou": 0.0,
        "prompt_bank": {...},
    }

Only the decoder and the seven text prototypes are required at inference time;
the frozen CLIP trunk is reconstructed by name/pretrained tag.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

# Reused from the sibling open-vocabulary implementation.  Keep this import
# local to the script directory so it works both as a module and as a CLI.
from open_vocab_convnext_fpn import (  # noqa: E402
    CLIP_MEAN,
    CLIP_STD,
    OpenVocabAerialSegmenter,
    TRAINABLE_IDS,
)


IGNORE_INDEX = -1
MASK_FILL_VALUE = 255
_NORMALIZE_EPS = 1e-6
_MIN_LOGIT_SCALE = 10.0
_MAX_LOGIT_SCALE = 40.0

MODEL_NAME = "convnext_base_w"
PRETRAINED = "laion2b_s13b_b82k_augreg"
SCHEMA_VERSION = 3
ARCHITECTURE = "convnext_clip_fpn"

REQUIRED_SPLITS = ("train", "validation", "test", "test_7m_far")
EVALUATED_SPLITS = ("validation", "test_7m_far", "test")

LOW_ALT_TEMPLATES = (
    "a low-altitude drone view of {}",
    "a street-level oblique aerial photo of {}",
    "an urban photo of {}",
)

# Low-altitude forward-oblique (30 deg) prompt bank aligned with TRAINABLE_IDS.
# Texture/material cues matter much more here than in nadir imagery: the same
# semantic class is seen from the side, often at grazing angles.
LOW_ALT_OBLIQUE_PROMPTS: Dict[int, Tuple[str, List[str]]] = {
    1: (
        "Road",
        [
            "asphalt road",
            "paved street surface",
            "dark grey city road",
            "road intersection",
        ],
    ),
    2: (
        "Building",
        [
            "building wall and facade",
            "urban building roof and walls",
            "house facade",
            "commercial building structure",
        ],
    ),
    3: (
        "Vegetation",
        [
            "green trees and foliage",
            "tree canopy and trunk",
            "roadside bushes and greenery",
        ],
    ),
    5: (
        "Sidewalk",
        [
            "concrete sidewalk pavement",
            "pedestrian walkway curb",
            "grey stone sidewalk",
        ],
    ),
    6: (
        "Terrain",
        [
            "grass lawn ground",
            "bare soil and dirt terrain",
            "open green field ground",
        ],
    ),
    7: (
        "Vehicle",
        [
            "parked car on road",
            "automobile sedan vehicle",
            "truck van or suv on street",
        ],
    ),
    8: (
        "Other",
        [
            "ocean sea water",
            "street light pole",
            "traffic sign or metal structure",
            "roadside barrier",
        ],
    ),
}

assert tuple(int(key) for key in LOW_ALT_OBLIQUE_PROMPTS) == tuple(
    int(value) for value in TRAINABLE_IDS
), "LOW_ALT_OBLIQUE_PROMPTS must follow TRAINABLE_IDS order"


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    """Seed python, numpy, torch and CUDA for reproducible runs."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker an independent but reproducible RNG."""
    base = int(torch.initial_seed()) % (2**32)
    seed = (base + int(worker_id) * 7919) % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def resolve_device(value: str) -> torch.device:
    """Resolve ``auto`` to CUDA (preferred), Apple MPS or CPU."""
    if value != "auto":
        device = torch.device(value)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (TypeError, AttributeError):  # older torch versions
        return torch.cuda.amp.GradScaler(enabled=enabled)


def build_mask_lut() -> np.ndarray:
    """Map raw uint8 mask ids to 0..6 channels; everything else becomes -1."""
    lut = np.full(256, IGNORE_INDEX, dtype=np.int64)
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
    """Load a label mask without palette remapping as uint8 ``(H, W)``."""
    with Image.open(path) as image:
        arr = np.asarray(image)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype != np.uint8:
        if int(arr.max()) > 255:
            raise ValueError(f"Mask {path} has values > 255; expected uint8 ids")
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)


def _image_to_tensor(image: Image.Image) -> torch.Tensor:
    """RGB PIL image -> CLIP-normalised float32 ``[3, H, W]`` tensor."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())
    mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(CLIP_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Frame:
    """One labelled frame with resolved absolute paths."""

    image: Path
    mask: Path
    run_id: str
    index: int


def _resolve_path(value: str, base: Path) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_split_manifest(
    manifest_path: Path,
) -> Tuple[Dict[str, List[Frame]], dict]:
    """Load ``split_manifest_v2.json`` and normalise every split."""
    manifest_path = Path(manifest_path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    splits = payload.get("splits")
    if not isinstance(splits, dict):
        raise ValueError(f"{manifest_path} has no 'splits' object")
    missing = [name for name in REQUIRED_SPLITS if name not in splits]
    if missing:
        raise ValueError(
            f"{manifest_path} is missing required splits: {missing}"
        )

    base = manifest_path.parent
    resolved: Dict[str, List[Frame]] = {}
    missing_files: List[str] = []
    for split_name in REQUIRED_SPLITS:
        raw_frames = splits.get(split_name)
        if not isinstance(raw_frames, list) or not raw_frames:
            raise ValueError(f"Split '{split_name}' is empty or malformed")
        frames: List[Frame] = []
        for position, raw in enumerate(raw_frames):
            if not isinstance(raw, dict):
                raise ValueError(
                    f"Split '{split_name}' frame {position} is not an object"
                )
            image_value = raw.get("image", raw.get("image_path"))
            mask_value = raw.get("mask", raw.get("mask_path"))
            if not image_value or not mask_value:
                raise ValueError(
                    f"Split '{split_name}' frame {position} needs "
                    "'image' and 'mask'"
                )
            image_path = _resolve_path(image_value, base)
            mask_path = _resolve_path(mask_value, base)
            if not image_path.is_file():
                missing_files.append(str(image_path))
            if not mask_path.is_file():
                missing_files.append(str(mask_path))
            frames.append(
                Frame(
                    image=image_path,
                    mask=mask_path,
                    run_id=str(raw.get("run_id", "")),
                    index=int(raw.get("index", position)),
                )
            )
        resolved[split_name] = frames

    if missing_files:
        preview = "\n".join(missing_files[:5])
        raise FileNotFoundError(
            f"{len(missing_files)} frame files are missing, e.g.:\n{preview}"
        )
    return resolved, payload


# ---------------------------------------------------------------------------
# Augmentation / dataset
# ---------------------------------------------------------------------------


def _scaled_random_crop_or_pad(
    rng: random.Random,
    image: Image.Image,
    mask: Image.Image,
    out_hw: Tuple[int, int],
) -> Tuple[Image.Image, Image.Image]:
    """Scale by 0.75-1.25, then random crop (or pad with ignore) to ``out_hw``."""
    height, width = int(out_hw[0]), int(out_hw[1])
    scale = rng.uniform(0.75, 1.25)
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))

    image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    mask = mask.resize((new_w, new_h), Image.Resampling.NEAREST)

    if new_h >= height and new_w >= width:
        top = rng.randint(0, new_h - height)
        left = rng.randint(0, new_w - width)
        box = (left, top, left + width, top + height)
        return image.crop(box), mask.crop(box)

    canvas_image = Image.new("RGB", (width, height), (0, 0, 0))
    canvas_mask = Image.new("L", (width, height), MASK_FILL_VALUE)
    top = rng.randint(0, max(0, height - new_h))
    left = rng.randint(0, max(0, width - new_w))
    canvas_image.paste(image, (left, top))
    canvas_mask.paste(mask, (left, top))
    return canvas_image, canvas_mask


def _augment_pair(
    rng: random.Random,
    rgb: np.ndarray,
    mask: np.ndarray,
    out_hw: Tuple[int, int],
) -> Tuple[Image.Image, Image.Image]:
    """Geometric + photometric augmentation for the train split only."""
    image = Image.fromarray(rgb, mode="RGB")
    mask_image = Image.fromarray(mask, mode="L")

    image, mask_image = _scaled_random_crop_or_pad(
        rng, image, mask_image, out_hw
    )

    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mask_image = mask_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    if rng.random() < 0.5:
        angle = rng.uniform(-8.0, 8.0)
        image = image.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=(0, 0, 0),
        )
        mask_image = mask_image.rotate(
            angle,
            resample=Image.Resampling.NEAREST,
            expand=False,
            fillcolor=MASK_FILL_VALUE,
        )

    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.90, 1.10))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.85, 1.15))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.85, 1.15))

    return image, mask_image


class LowAltSegmentationDataset(Dataset):
    """Manifest frames -> normalised image tensor and channel-index target."""

    def __init__(
        self,
        frames: Sequence[Frame],
        lut: np.ndarray,
        input_hw: Tuple[int, int],
        train: bool,
    ) -> None:
        if not frames:
            raise ValueError("Dataset requires at least one frame")
        self.frames = list(frames)
        self.lut = lut
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.train = bool(train)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        frame = self.frames[int(index)]
        rgb = _read_rgb(frame.image)
        raw_mask = _read_mask(frame.mask)
        height, width = self.input_hw

        if self.train:
            image, mask_image = _augment_pair(
                random, rgb, raw_mask, self.input_hw
            )
        else:
            image = Image.fromarray(rgb, mode="RGB").resize(
                (width, height), Image.Resampling.BILINEAR
            )
            mask_image = Image.fromarray(raw_mask, mode="L").resize(
                (width, height), Image.Resampling.NEAREST
            )

        target_np = self.lut[np.asarray(mask_image, dtype=np.uint8)]
        return {
            "image": _image_to_tensor(image),
            "target": torch.from_numpy(
                np.ascontiguousarray(target_np, dtype=np.int64)
            ),
        }


# ---------------------------------------------------------------------------
# Text prototypes and model wrapper
# ---------------------------------------------------------------------------


def prompt_bank_payload() -> Dict[int, Dict[str, object]]:
    """Serialisable prompt bank for checkpoints and the training summary."""
    return {
        int(class_id): {
            "name": str(name),
            "prompts": list(prompts),
        }
        for class_id, (name, prompts) in LOW_ALT_OBLIQUE_PROMPTS.items()
    }


@torch.no_grad()
def build_low_alt_text_prototypes(
    segmenter: OpenVocabAerialSegmenter,
    templates: Sequence[str] = LOW_ALT_TEMPLATES,
) -> torch.Tensor:
    """Encode the oblique prompt bank into L2-normalised ``[7, D]`` protos."""
    ordered_ids = [int(value) for value in TRAINABLE_IDS]
    prompts: List[str] = []
    spans: List[Tuple[int, int]] = []
    for class_id in ordered_ids:
        _, queries = LOW_ALT_OBLIQUE_PROMPTS[class_id]
        start = len(prompts)
        for query in queries:
            for template in templates:
                prompts.append(template.format(query))
        spans.append((start, len(prompts)))

    if not prompts:
        raise ValueError("Prompt bank produced no prompts")

    tokens = segmenter._tokenizer(prompts).to(segmenter.device)
    features = segmenter.clip_model.encode_text(tokens).float()
    features = F.normalize(features, dim=-1, eps=_NORMALIZE_EPS)

    prototypes = []
    for start, end in spans:
        prototypes.append(
            F.normalize(
                features[start:end].mean(dim=0), dim=0, eps=_NORMALIZE_EPS
            )
        )
    stacked = torch.stack(prototypes, dim=0).float()
    expected = (len(ordered_ids), int(segmenter.embed_dim))
    if tuple(stacked.shape) != expected:
        raise RuntimeError(
            f"text prototype shape {tuple(stacked.shape)} != {expected}"
        )
    return stacked


class LowAltConvNeXtFPN(nn.Module):
    """Frozen CLIP segmenter + trainable FPN + learnable temperature."""

    def __init__(
        self,
        segmenter: OpenVocabAerialSegmenter,
        text_prototypes: torch.Tensor,
        init_logit_scale: float = 22.0,
    ) -> None:
        super().__init__()
        if not _MIN_LOGIT_SCALE <= float(init_logit_scale) <= _MAX_LOGIT_SCALE:
            raise ValueError(
                f"logit scale must be in [{_MIN_LOGIT_SCALE}, "
                f"{_MAX_LOGIT_SCALE}], got {init_logit_scale}"
            )
        self.segmenter = segmenter
        self.register_buffer(
            "text_prototypes",
            text_prototypes.detach().to(dtype=torch.float32).clone(),
        )
        # The decoder already owns a temperature parameter; reuse it so the
        # saved decoder state is self-contained for live inference.
        with torch.no_grad():
            self.segmenter.decoder.log_logit_scale.fill_(
                math.log(float(init_logit_scale))
            )

    @property
    def logit_scale(self) -> torch.Tensor:
        """Temperature clipped to the requested ``[10, 40]`` range."""
        return self.segmenter.decoder.log_logit_scale.clamp(
            min=math.log(_MIN_LOGIT_SCALE),
            max=math.log(_MAX_LOGIT_SCALE),
        ).exp()

    @torch.no_grad()
    def clamp_logit_scale_(self) -> None:
        """Keep the raw parameter inside ``[10, 40]`` after each optimizer step."""
        self.segmenter.decoder.log_logit_scale.clamp_(
            min=math.log(_MIN_LOGIT_SCALE),
            max=math.log(_MAX_LOGIT_SCALE),
        )

    def trainable_parameters(self):
        return self.segmenter.decoder.parameters()

    def train(self, mode: bool = True) -> "LowAltConvNeXtFPN":
        super().train(mode)
        # The frozen CLIP trunk must stay in eval mode (BN/dropout statistics).
        self.segmenter.clip_model.eval()
        return self

    def forward(
        self,
        images: torch.Tensor,
        out_hw: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(logits, dense_embed, native_embed)`` for normalised RGB."""
        dense, native = self.segmenter.forward_dense_features(images)
        # Logits are computed in fp32 even under autocast: softmax and Dice are
        # sensitive to fp16 temperature/logit overflow.
        with torch.autocast(device_type=dense.device.type, enabled=False):
            prototypes = self.text_prototypes.to(
                device=dense.device, dtype=torch.float32
            )
            logits = self.logit_scale.float() * torch.einsum(
                "bdhw,cd->bchw", dense.float(), prototypes
            )
            if out_hw is not None:
                logits = F.interpolate(
                    logits,
                    size=(int(out_hw[0]), int(out_hw[1])),
                    mode="bilinear",
                    align_corners=False,
                )
        return logits, dense, native


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def compute_class_weights(
    frames: Sequence[Frame],
    lut: np.ndarray,
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inverted-log-frequency CE weights clipped to ``[0.5, 4.0]``.

    ``w_c = 1 / log(1.02 + freq_c)`` is normalised to mean 1 over classes that
    actually occur in the train split, then clipped.  Clipping guards against
    the extreme imbalance between Road and Vehicle/Other.
    """
    counts = np.zeros(int(num_classes), dtype=np.float64)
    for frame in frames:
        mask = _read_mask(frame.mask)
        channels = lut[mask]
        valid = channels >= 0
        if bool(valid.any()):
            counts += np.bincount(
                channels[valid], minlength=int(num_classes)
            ).astype(np.float64)

    total = counts.sum()
    if total <= 0:
        raise ValueError("Train split masks contain no trainable class pixels")
    frequency = counts / total
    weights = 1.0 / np.log(1.02 + frequency + 1e-12)
    present = counts > 0
    weights[~present] = 1.0
    mean_weight = float(weights[present].mean())
    if mean_weight > 0:
        weights = weights / mean_weight
    weights = np.clip(weights, 0.5, 4.0).astype(np.float32)
    return weights, counts


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    dense_embed: torch.Tensor,
    native_embed: torch.Tensor,
    class_weights: Optional[torch.Tensor],
    dice_weight: float,
    preserve_weight: float,
    ignore_index: int = IGNORE_INDEX,
) -> Dict[str, torch.Tensor]:
    """Weighted CE + multi-class soft Dice + CLIP-direction preservation."""
    if logits.ndim != 4:
        raise ValueError("logits must have shape (B, K, H, W)")
    num_classes = int(logits.shape[1])
    target = target.to(device=logits.device, dtype=torch.long)
    valid = (target != int(ignore_index)) & (target >= 0) & (
        target < num_classes
    )
    safe_target = target.masked_fill(~valid, int(ignore_index))

    zero = logits.sum() * 0.0
    if bool(valid.any()):
        weights = None
        if class_weights is not None:
            weights = class_weights.to(
                device=logits.device, dtype=logits.dtype
            )
        ce = F.cross_entropy(
            logits,
            safe_target,
            weight=weights,
            ignore_index=int(ignore_index),
        )
    else:
        ce = zero

    # Multi-class soft Dice over valid pixels only; classes absent from the
    # batch are excluded so rare classes (Vehicle / Other) drive the gradient
    # whenever they do appear.
    probs = torch.softmax(logits, dim=1)
    valid_mask = valid.unsqueeze(1).to(probs.dtype)
    probs = probs * valid_mask
    one_hot = F.one_hot(
        safe_target.clamp(min=0, max=max(num_classes - 1, 0)),
        num_classes=num_classes,
    )
    one_hot = one_hot.permute(0, 3, 1, 2).to(probs.dtype) * valid_mask
    reduce_dims = (0, 2, 3)
    intersection = (probs * one_hot).sum(dim=reduce_dims)
    denominator = probs.sum(dim=reduce_dims) + one_hot.sum(dim=reduce_dims)
    dice_per_class = (2.0 * intersection + _NORMALIZE_EPS) / (
        denominator + _NORMALIZE_EPS
    )
    present = (
        torch.bincount(
            safe_target[valid], minlength=num_classes
        )[:num_classes]
        > 0
    )
    if bool(present.any()):
        dice = 1.0 - dice_per_class[present].mean()
    else:
        dice = zero

    # Cosine fidelity between the fused stride-4 embedding and the frozen
    # stride-32 CLIP anchor.  Prevents the FPN from drifting onto one corridor.
    dense = F.normalize(dense_embed.float(), dim=1, eps=_NORMALIZE_EPS)
    native = F.normalize(native_embed.float(), dim=1, eps=_NORMALIZE_EPS)
    if native.shape[-2:] != dense.shape[-2:]:
        native = F.interpolate(
            native,
            size=dense.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        native = F.normalize(native, dim=1, eps=_NORMALIZE_EPS)
    preserve = (1.0 - (dense * native).sum(dim=1)).mean()

    total = (
        ce
        + float(dice_weight) * dice
        + float(preserve_weight) * preserve
    )
    return {
        "loss": total,
        "ce": ce,
        "dice": dice,
        "preserve": preserve,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def confusion_to_report(
    confusion: np.ndarray,
    class_ids: Sequence[int],
    class_names: Sequence[str],
) -> dict:
    """Turn a ``[K, K]`` GT x prediction confusion matrix into metrics."""
    confusion = np.asarray(confusion, dtype=np.float64)
    num_classes = confusion.shape[0]
    per_class = []
    all_ious: List[float] = []
    supported_ious: List[float] = []
    for index in range(num_classes):
        true_positive = float(confusion[index, index])
        support = float(confusion[index, :].sum())
        predicted = float(confusion[:, index].sum())
        false_positive = predicted - true_positive
        false_negative = support - true_positive
        union = true_positive + false_positive + false_negative
        iou = true_positive / union if union > 0.0 else 0.0
        precision = (
            true_positive / predicted if predicted > 0.0 else 0.0
        )
        recall = true_positive / support if support > 0.0 else 0.0
        all_ious.append(float(iou))
        if support > 0.0:
            supported_ious.append(float(iou))
        per_class.append(
            {
                "id": int(class_ids[index]),
                "name": str(class_names[index]),
                "iou": float(iou),
                "precision": float(precision),
                "recall": float(recall),
                "support": int(round(support)),
            }
        )

    total = float(confusion.sum())
    pixel_accuracy = float(np.trace(confusion) / total) if total > 0 else 0.0
    return {
        "frames": 0,
        "supported_miou": (
            float(np.mean(supported_ious)) if supported_ious else 0.0
        ),
        "miou_all_classes": (
            float(np.mean(all_ious)) if all_ious else 0.0
        ),
        "pixel_accuracy": pixel_accuracy,
        "per_class": per_class,
        "confusion_matrix": confusion.astype(np.int64).tolist(),
    }


@torch.inference_mode()
def evaluate_frames(
    model: LowAltConvNeXtFPN,
    frames: Sequence[Frame],
    lut: np.ndarray,
    input_hw: Tuple[int, int],
    device: torch.device,
    amp: bool,
    class_ids: Sequence[int],
    class_names: Sequence[str],
    verbose: bool = False,
) -> dict:
    """Evaluate at the original mask resolution and return per-class metrics."""
    model.eval()
    height, width = int(input_hw[0]), int(input_hw[1])
    num_classes = len(class_ids)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    for position, frame in enumerate(frames):
        rgb = _read_rgb(frame.image)
        mask = _read_mask(frame.mask)
        image = Image.fromarray(rgb, mode="RGB").resize(
            (width, height), Image.Resampling.BILINEAR
        )
        tensor = _image_to_tensor(image).unsqueeze(0).to(
            device=device, non_blocking=True
        )
        with _autocast(device, amp):
            logits, _, _ = model(tensor, out_hw=(height, width))
        logits = F.interpolate(
            logits.float(),
            size=(int(mask.shape[0]), int(mask.shape[1])),
            mode="bilinear",
            align_corners=False,
        )
        prediction = logits.argmax(dim=1)[0].cpu().numpy().astype(np.int64)
        target = lut[mask]
        valid = target >= 0
        if bool(valid.any()):
            flat = (
                target[valid].astype(np.int64) * num_classes
                + prediction[valid]
            )
            confusion += np.bincount(
                flat, minlength=num_classes * num_classes
            ).reshape(num_classes, num_classes)

        if verbose and (position + 1) % 25 == 0:
            print(
                f"    evaluated {position + 1}/{len(frames)} frames",
                flush=True,
            )

    report = confusion_to_report(confusion, class_ids, class_names)
    report["frames"] = len(frames)
    return report


@torch.inference_mode()
def measure_latency(
    model: LowAltConvNeXtFPN,
    input_hw: Tuple[int, int],
    device: torch.device,
    amp: bool,
    warmup: int = 5,
    iterations: int = 20,
) -> dict:
    """Measure forward-only latency for one 384x512 frame."""
    model.eval()
    height, width = int(input_hw[0]), int(input_hw[1])
    sample = torch.randn(1, 3, height, width, device=device)
    for _ in range(max(1, int(warmup))):
        with _autocast(device, amp):
            model(sample, out_hw=(height, width))
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    timings: List[float] = []
    for _ in range(max(1, int(iterations))):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with _autocast(device, amp):
            model(sample, out_hw=(height, width))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append(float((time.perf_counter() - start) * 1000.0))

    values = np.asarray(timings, dtype=np.float64)
    return {
        "input_height": height,
        "input_width": width,
        "iterations": int(values.size),
        "warmup": int(warmup),
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "device": str(device),
        "precision": "fp16-autocast" if amp else "fp32",
    }


# ---------------------------------------------------------------------------
# Checkpoint / outputs
# ---------------------------------------------------------------------------


def save_checkpoint(
    path: Path,
    model: LowAltConvNeXtFPN,
    fpn_dim: int,
    input_hw: Tuple[int, int],
    best_val_miou: float,
) -> Tuple[str, int]:
    """Atomically save the compact decoder-only checkpoint; return sha/size."""
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    decoder_state = {
        key: value.detach().cpu().clone()
        for key, value in model.segmenter.decoder.state_dict().items()
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "architecture": ARCHITECTURE,
        "model_name": MODEL_NAME,
        "pretrained": PRETRAINED,
        "fpn_dim": int(fpn_dim),
        "input_height": int(input_hw[0]),
        "input_width": int(input_hw[1]),
        "semantic_ids_by_channel": [int(value) for value in TRAINABLE_IDS],
        "decoder_state_dict": decoder_state,
        "text_prototypes": model.text_prototypes.detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous(),
        "logit_scale": float(model.logit_scale.detach().cpu()),
        "best_val_miou": float(best_val_miou),
        "prompt_bank": prompt_bank_payload(),
        # Extra, non-breaking metadata useful for offline reports.
        "class_names": [
            str(LOW_ALT_OBLIQUE_PROMPTS[int(value)][0])
            for value in TRAINABLE_IDS
        ],
        "prompt_templates": list(LOW_ALT_TEMPLATES),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return sha256_file(path), int(path.stat().st_size)


def load_best_into_model(
    checkpoint_path: Path,
    model: LowAltConvNeXtFPN,
) -> dict:
    """Restore the best decoder weights + prototypes from disk."""
    checkpoint = torch.load(
        Path(checkpoint_path), map_location="cpu", weights_only=False
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint is not a dictionary")
    if int(checkpoint.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError(
            f"Unexpected checkpoint schema_version="
            f"{checkpoint.get('schema_version')!r}"
        )
    if checkpoint.get("architecture") != ARCHITECTURE:
        raise ValueError(
            f"Unexpected architecture {checkpoint.get('architecture')!r}"
        )
    model.segmenter.decoder.load_state_dict(
        checkpoint["decoder_state_dict"], strict=True
    )
    prototypes = checkpoint["text_prototypes"]
    if not isinstance(prototypes, torch.Tensor):
        raise ValueError("Checkpoint text_prototypes is not a tensor")
    model.text_prototypes.copy_(
        prototypes.to(
            device=model.text_prototypes.device, dtype=torch.float32
        )
    )
    return checkpoint


def _json_safe(value):
    """Recursively convert numpy scalars/arrays to JSON-friendly values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        required=True,
        help="split_manifest_v2.json with train/validation/test/test_7m_far",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory for training_summary.json and epoch_metrics.csv",
    )
    parser.add_argument(
        "--out-checkpoint",
        type=Path,
        required=True,
        help="path of the best decoder-only checkpoint to save",
    )
    parser.add_argument("--input-height", type=int, default=384)
    parser.add_argument("--input-width", type=int, default=512)
    parser.add_argument("--fpn-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument(
        "--preserve-weight",
        type=float,
        default=0.15,
        help="cosine fidelity weight for dense_embed vs native_embed",
    )
    parser.add_argument(
        "--logit-scale",
        type=float,
        default=22.0,
        help="initial learnable logit scale, clipped to [10, 40]",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable CUDA fp16 autocast (use --no-amp to disable)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader worker processes for the train split",
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if args.lr <= 0:
        raise SystemExit("--lr must be > 0")
    if args.weight_decay < 0:
        raise SystemExit("--weight-decay must be >= 0")
    if args.dice_weight < 0 or args.preserve_weight < 0:
        raise SystemExit("--dice-weight/--preserve-weight must be >= 0")
    if not _MIN_LOGIT_SCALE <= args.logit_scale <= _MAX_LOGIT_SCALE:
        raise SystemExit(
            f"--logit-scale must be in [{_MIN_LOGIT_SCALE}, "
            f"{_MAX_LOGIT_SCALE}]"
        )
    if args.input_height <= 0 or args.input_width <= 0:
        raise SystemExit("input dimensions must be positive")
    if args.input_height % 32 != 0 or args.input_width % 32 != 0:
        raise SystemExit(
            "input dimensions must be divisible by 32 (ConvNeXt stride-32)"
        )
    if args.fpn_dim % 16 != 0:
        raise SystemExit("--fpn-dim must be divisible by 16 (GroupNorm)")
    if args.num_workers < 0:
        raise SystemExit("--num-workers must be >= 0")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    _validate_args(args)

    seed_everything(args.seed)
    device = resolve_device(args.device)
    input_hw = (int(args.input_height), int(args.input_width))
    amp_enabled = bool(args.amp) and device.type == "cuda"
    if args.amp and device.type != "cuda":
        print("[warn] --amp requested on a non-CUDA device; running fp32.")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out_checkpoint.expanduser().resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading split manifest: {args.split_manifest}")
    splits, manifest = load_split_manifest(args.split_manifest)
    for name in REQUIRED_SPLITS:
        print(f"      {name:<12} {len(splits[name]):4d} frames")

    lut = build_mask_lut()
    class_ids = [int(value) for value in TRAINABLE_IDS]
    class_names = [
        str(LOW_ALT_OBLIQUE_PROMPTS[class_id][0]) for class_id in class_ids
    ]

    print("[2/6] Computing inverse-log-frequency class weights")
    class_weights_np, class_counts = compute_class_weights(
        splits["train"], lut, len(class_ids)
    )
    class_weights = torch.from_numpy(class_weights_np).to(device)
    print(
        "      counts: "
        + ", ".join(
            f"{name}={int(count)}"
            for name, count in zip(class_names, class_counts)
        )
    )
    print(
        "      weights: "
        + ", ".join(
            f"{name}={float(weight):.2f}"
            for name, weight in zip(class_names, class_weights_np)
        )
    )

    print("[3/6] Building frozen ConvNeXt-Base-W + FPN decoder")
    segmenter = OpenVocabAerialSegmenter(
        model_name=MODEL_NAME,
        pretrained=PRETRAINED,
        fpn_dim=int(args.fpn_dim),
        device=device,
        input_size=max(input_hw),
    )
    clip_trainable = sum(
        parameter.numel()
        for parameter in segmenter.clip_model.parameters()
        if parameter.requires_grad
    )
    if clip_trainable != 0:
        raise RuntimeError(
            f"CLIP trunk is not fully frozen ({clip_trainable} params trainable)"
        )

    text_prototypes = build_low_alt_text_prototypes(segmenter)
    model = LowAltConvNeXtFPN(
        segmenter, text_prototypes, init_logit_scale=args.logit_scale
    ).to(device)

    decoder_parameters = list(model.trainable_parameters())
    decoder_numel = sum(parameter.numel() for parameter in decoder_parameters)
    print(
        f"      trainable decoder params: {decoder_numel:,} "
        f"(~{decoder_numel * 4 / (1024 ** 2):.1f} MB fp32)"
    )
    print(
        f"      text prototypes: {tuple(model.text_prototypes.shape)} "
        f"on {model.text_prototypes.device}"
    )

    train_dataset = LowAltSegmentationDataset(
        splits["train"], lut, input_hw, train=True
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=bool(args.num_workers > 0),
        worker_init_fn=worker_init_fn,
    )

    optimizer = torch.optim.AdamW(
        decoder_parameters,
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(args.epochs),
        eta_min=float(args.lr) * 0.01,
    )
    scaler = _make_grad_scaler(amp_enabled)

    # Training history CSV (one row per epoch).
    csv_path = output_dir / "epoch_metrics.csv"
    csv_handle = csv_path.open("w", encoding="utf-8", newline="")
    csv_writer = csv.writer(csv_handle)
    csv_writer.writerow(
        [
            "epoch",
            "lr",
            "train_loss",
            "ce",
            "dice",
            "preserve",
            "val_supported_miou",
            "val_pixel_accuracy",
            "logit_scale",
            "epoch_seconds",
            "is_best",
        ]
    )
    csv_handle.flush()

    history: List[dict] = []
    best_val_miou = -1.0
    best_epoch = 0

    print("[4/6] Training")
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        epoch_start = time.perf_counter()
        loss_sum = 0.0
        ce_sum = 0.0
        dice_sum = 0.0
        preserve_sum = 0.0
        seen = 0

        for batch_index, batch in enumerate(train_loader):
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp_enabled):
                logits, dense, native = model(images, out_hw=input_hw)
                losses = segmentation_loss(
                    logits,
                    targets,
                    dense,
                    native,
                    class_weights=class_weights,
                    dice_weight=float(args.dice_weight),
                    preserve_weight=float(args.preserve_weight),
                    ignore_index=IGNORE_INDEX,
                )
            scaler.scale(losses["loss"]).backward()
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(decoder_parameters, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            model.clamp_logit_scale_()

            batch_size = int(images.shape[0])
            seen += batch_size
            loss_sum += float(losses["loss"].detach()) * batch_size
            ce_sum += float(losses["ce"].detach()) * batch_size
            dice_sum += float(losses["dice"].detach()) * batch_size
            preserve_sum += float(losses["preserve"].detach()) * batch_size

            if (batch_index + 1) % 10 == 0 or (
                batch_index + 1 == len(train_loader)
            ):
                print(
                    f"    epoch {epoch:02d} "
                    f"[{batch_index + 1}/{len(train_loader)}] "
                    f"loss={loss_sum / max(seen, 1):.4f} "
                    f"ce={ce_sum / max(seen, 1):.4f} "
                    f"dice={dice_sum / max(seen, 1):.4f}",
                    flush=True,
                )

        scheduler.step()
        train_loss = loss_sum / max(seen, 1)
        train_ce = ce_sum / max(seen, 1)
        train_dice = dice_sum / max(seen, 1)
        train_preserve = preserve_sum / max(seen, 1)

        val_report = evaluate_frames(
            model,
            splits["validation"],
            lut,
            input_hw,
            device,
            amp_enabled,
            class_ids,
            class_names,
            verbose=False,
        )
        val_miou = float(val_report["supported_miou"])
        epoch_seconds = float(time.perf_counter() - epoch_start)
        current_lr = float(optimizer.param_groups[0]["lr"])
        current_scale = float(model.logit_scale.detach().cpu())

        is_best = val_miou > best_val_miou
        if is_best:
            best_val_miou = val_miou
            best_epoch = epoch
            sha, size = save_checkpoint(
                checkpoint_path,
                model,
                int(args.fpn_dim),
                input_hw,
                best_val_miou,
            )
            print(
                f"    new best val supported_miou={best_val_miou:.4f} "
                f"-> {checkpoint_path.name} "
                f"({size / (1024 ** 2):.2f} MB, sha256={sha[:12]}...)",
                flush=True,
            )

        row = {
            "epoch": int(epoch),
            "lr": current_lr,
            "train_loss": float(train_loss),
            "ce": float(train_ce),
            "dice": float(train_dice),
            "preserve": float(train_preserve),
            "val_supported_miou": val_miou,
            "val_pixel_accuracy": float(val_report["pixel_accuracy"]),
            "logit_scale": current_scale,
            "epoch_seconds": epoch_seconds,
            "is_best": int(is_best),
        }
        history.append(row)
        csv_writer.writerow(list(row.values()))
        csv_handle.flush()

        print(
            f"  epoch {epoch:02d}/{args.epochs} "
            f"loss={train_loss:.4f} ce={train_ce:.4f} "
            f"dice={train_dice:.4f} preserve={train_preserve:.4f} "
            f"val_miou={val_miou:.4f} acc={row['val_pixel_accuracy']:.4f} "
            f"scale={current_scale:.2f} lr={current_lr:.2e} "
            f"{epoch_seconds:.1f}s",
            flush=True,
        )

    csv_handle.close()

    if best_epoch == 0:
        raise RuntimeError("Training produced no best checkpoint")

    print(
        f"[5/6] Restoring best checkpoint (epoch {best_epoch}, "
        f"val supported_miou={best_val_miou:.4f})"
    )
    checkpoint = load_best_into_model(checkpoint_path, model)
    model.eval()

    split_reports: Dict[str, dict] = {}
    for split_name in EVALUATED_SPLITS:
        print(
            f"      evaluating {split_name} "
            f"({len(splits[split_name])} frames)..."
        )
        report = evaluate_frames(
            model,
            splits[split_name],
            lut,
            input_hw,
            device,
            amp_enabled,
            class_ids,
            class_names,
            verbose=True,
        )
        split_reports[split_name] = report
        print(
            f"      {split_name:<12} supported_miou="
            f"{report['supported_miou']:.4f} "
            f"acc={report['pixel_accuracy']:.4f}"
        )

    latency = measure_latency(
        model,
        input_hw,
        device,
        amp_enabled,
        warmup=5,
        iterations=20,
    )
    print(
        f"      latency {latency['mean_ms']:.1f} ms "
        f"(median {latency['median_ms']:.1f}, "
        f"p95 {latency['p95_ms']:.1f})"
    )

    checkpoint_sha = sha256_file(checkpoint_path)
    checkpoint_bytes = int(checkpoint_path.stat().st_size)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "architecture": ARCHITECTURE,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_manifest": str(Path(args.split_manifest).expanduser().resolve()),
        "dataset_version": manifest.get("dataset_version"),
        "config": {
            "input_height": int(args.input_height),
            "input_width": int(args.input_width),
            "fpn_dim": int(args.fpn_dim),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "dice_weight": float(args.dice_weight),
            "preserve_weight": float(args.preserve_weight),
            "logit_scale_initial": float(args.logit_scale),
            "logit_scale_range": [_MIN_LOGIT_SCALE, _MAX_LOGIT_SCALE],
            "device": str(device),
            "amp": bool(amp_enabled),
            "seed": int(args.seed),
            "num_workers": int(args.num_workers),
        },
        "class_ids": class_ids,
        "class_names": class_names,
        "prompt_templates": list(LOW_ALT_TEMPLATES),
        "prompt_bank": prompt_bank_payload(),
        "class_weights": {
            name: float(weight)
            for name, weight in zip(class_names, class_weights_np)
        },
        "class_pixel_counts": {
            name: int(count)
            for name, count in zip(class_names, class_counts)
        },
        "split_sizes": {
            name: len(splits[name]) for name in REQUIRED_SPLITS
        },
        "training": {
            "best_epoch": int(best_epoch),
            "best_val_supported_miou": float(best_val_miou),
            "epochs": history,
            "epoch_metrics_csv": str(csv_path),
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": checkpoint_sha,
            "bytes": checkpoint_bytes,
            "megabytes": checkpoint_bytes / (1024 ** 2),
            "schema_version": int(checkpoint.get("schema_version", -1)),
            "logit_scale": float(checkpoint.get("logit_scale", float("nan"))),
            "text_prototypes_shape": list(
                checkpoint["text_prototypes"].shape
            ),
        },
        "splits": split_reports,
        "latency": latency,
    }

    summary_path = output_dir / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(summary), handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print("[6/6] Done")
    for split_name in EVALUATED_SPLITS:
        report = split_reports[split_name]
        best_class = sorted(
            report["per_class"], key=lambda item: item["iou"], reverse=True
        )[0]
        worst_class = sorted(
            report["per_class"], key=lambda item: item["iou"]
        )[0]
        print(
            f"      {split_name:<12} "
            f"supported_miou={report['supported_miou']:.4f} "
            f"best={best_class['name']}({best_class['iou']:.3f}) "
            f"worst={worst_class['name']}({worst_class['iou']:.3f})"
        )
    print(f"      summary:    {summary_path}")
    print(f"      checkpoint: {checkpoint_path}")
    print(f"      size:       {checkpoint_bytes / (1024 ** 2):.2f} MB")
    print(f"      sha256:     {checkpoint_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())