"""Shared preprocessing, checkpoint loading and prediction for the Callis U-Net.

Conventions
-----------
``INPUT_SIZE`` is kept as the legacy ``(width, height)`` tuple because v0/v1
callers pass it directly to Pillow.  New rectangular helpers use an explicit
``(height, width)`` tuple, matching checkpoint metadata.
"""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch


MODEL_CODE = Path(__file__).with_name("uavid_model.py")
# SHA-256 of the Phase-2 uavid_model.py (dropout support, identical state_dict).
MODEL_CODE_SHA256 = "57623ba7c1e435a6124632e5ceefc5c7ff5ed698067853078caa532f5e1cebc9"
# Frozen v0/v1 source file hash.  Existing checkpoints embed this value.
LEGACY_MODEL_CODE_SHA256 = "e56a34b77828acc239c5072e55335a9517db4c4c03b175fa6fd2ea1c1cbe03c6"
INPUT_SIZE = (256, 256)  # Legacy Pillow (width, height).
DEFAULT_INPUT_HEIGHT = 256
DEFAULT_INPUT_WIDTH = 256


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_class():
    if sha256(MODEL_CODE) != MODEL_CODE_SHA256:
        raise ValueError(f"U-Net source SHA-256 mismatch: {MODEL_CODE}")
    from uavid_model import UNet

    return UNet


def input_size_from_config(config):
    """Return ``(height, width)`` from a checkpoint or runtime config.

    Priority:
    1. ``input_height`` / ``input_width`` at the top level.
    2. The same keys inside ``model_config``.
    3. ``input_size`` (explicitly treated as ``[height, width]``).
    4. Legacy 256x256 for v0/v1 checkpoints.
    """
    if not isinstance(config, dict):
        return DEFAULT_INPUT_HEIGHT, DEFAULT_INPUT_WIDTH
    model_config = config.get("model_config", {})
    if not isinstance(model_config, dict):
        model_config = {}

    def _pair(source):
        height = source.get("input_height")
        width = source.get("input_width")
        if height is not None and width is not None:
            return int(height), int(width)
        height = source.get("input_h")
        width = source.get("input_w")
        if height is not None and width is not None:
            return int(height), int(width)
        size = source.get("input_size")
        if isinstance(size, (list, tuple)) and len(size) == 2:
            return int(size[0]), int(size[1])
        return None

    for source in (config, model_config):
        pair = _pair(source)
        if pair is not None:
            height, width = pair
            if height > 0 and width > 0:
                return height, width
    # v1 checkpoints only carry a free-form preprocessing string.
    for text in (config.get("preprocessing"), model_config.get("preprocessing")):
        if isinstance(text, str):
            import re

            match = re.search(r"resize\s+(\d+)\s*[xX]\s*(\d+)", text)
            if match:
                return int(match.group(2)), int(match.group(1))
    return DEFAULT_INPUT_HEIGHT, DEFAULT_INPUT_WIDTH


def checkpoint_input_size(checkpoint):
    """Return ``(height, width)`` for a loaded checkpoint dictionary."""
    return input_size_from_config(checkpoint)


def checkpoint_dropout(checkpoint):
    if not isinstance(checkpoint, dict):
        return 0.0
    model_config = checkpoint.get("model_config", {})
    if isinstance(model_config, dict) and model_config.get("dropout") is not None:
        return float(model_config["dropout"])
    if checkpoint.get("dropout") is not None:
        return float(checkpoint["dropout"])
    return 0.0


def load_checkpoint(path, expected_sha256, device=None):
    """Verify, build and strictly load a U-Net checkpoint.

    The returned model carries ``input_height``, ``input_width``,
    ``dropout_p``, ``semantic_ids_by_channel`` and ``checkpoint_metadata``
    attributes so offline/online callers can auto-configure preprocessing.
    """
    if sha256(path) != expected_sha256:
        raise ValueError(f"U-Net checkpoint SHA-256 mismatch: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]
    model = load_model_class()(
        in_channels=config["in_channels"],
        out_channels=config["out_channels"],
        base_channels=config["base_channels"],
        dropout=checkpoint_dropout(checkpoint),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.input_height, model.input_width = checkpoint_input_size(checkpoint)
    model.dropout_p = checkpoint_dropout(checkpoint)
    model.semantic_ids_by_channel = list(checkpoint.get("semantic_ids_by_channel", []))
    model.checkpoint_metadata = checkpoint
    if device is not None:
        model.to(device)
    model.eval()
    return model


def rgb_tensor(rgb, input_size=None):
    """Convert a PIL RGB image to a float32 CHW tensor.

    ``input_size`` is ``(height, width)``.  When omitted, the legacy 256x256
    preprocessing is used, preserving v0/v1 behaviour.
    """
    if input_size is None:
        input_size = (DEFAULT_INPUT_HEIGHT, DEFAULT_INPUT_WIDTH)
    height, width = int(input_size[0]), int(input_size[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid input size: {input_size!r}")
    resized = rgb.resize((width, height), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy())


def predict_tensor(model, image_tensor):
    """Legacy binary v0 prediction (sigmoid >= 0.5) as a uint8 HxW mask."""
    model.eval()
    with torch.inference_mode():
        logits = model(image_tensor.unsqueeze(0))
        return (logits.sigmoid()[0, 0] >= 0.5).to(torch.uint8).cpu().numpy()


def restore_mask(binary_256, original_size):
    return Image.fromarray(binary_256, mode="L").resize(original_size, Image.Resampling.NEAREST)