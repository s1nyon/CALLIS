#!/usr/bin/env python3
"""Online multi-class Callis semantic segmentation ROS node.

The inference engine (``SemanticSegmentationEngine``) is importable without
ROS; ``rospy`` and ``sensor_msgs`` are imported lazily inside ``main()`` so
unit tests can exercise the core on synthetic images without a roscore.

Published topics (original camera header is preserved):
  * /uav/semantic_segmentation/class_id  sensor_msgs/Image mono8
  * /uav/semantic_segmentation/confidence sensor_msgs/Image mono8 0..255
  * /uav/semantic_segmentation/overlay   sensor_msgs/Image rgb8 (optional)
  * /uav/road_segmentation/mask          sensor_msgs/Image mono8 (optional)

``--max-rate-hz`` caps inference starts so the GPU leaves headroom for
Gazebo/RViz; ``--ready-file`` is written after the first published frame.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from unet_inference import (
    checkpoint_input_size, load_checkpoint,
)


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _ConvNeXtClipAdapter(nn.Module):
    """Wraps OpenVocabAerialSegmenter so it exposes the exact UNet [B, C, H, W] interface."""

    def __init__(self, checkpoint_path, expected_sha, device):
        super().__init__()
        actual_sha = _sha256_file(checkpoint_path)
        if str(expected_sha).lower() != actual_sha.lower():
            raise ValueError(
                f"checkpoint sha256 mismatch for {checkpoint_path}: "
                f"expected {expected_sha}, got {actual_sha}"
            )
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        from open_vocab_convnext_fpn import (
            CLIP_MEAN,
            CLIP_STD,
            OpenVocabAerialSegmenter,
        )

        self.segmenter = OpenVocabAerialSegmenter(
            model_name=str(ckpt.get("model_name", "convnext_base_w")),
            pretrained=str(ckpt.get("pretrained", "laion2b_s13b_b82k_augreg")),
            fpn_dim=int(ckpt.get("fpn_dim", 256)),
            device=device,
            input_size=max(int(ckpt.get("input_height", 384)), int(ckpt.get("input_width", 512))),
        )
        self.segmenter.decoder.load_state_dict(ckpt["decoder_state_dict"], strict=True)
        self.segmenter.eval()
        self.register_buffer(
            "text_prototypes",
            ckpt["text_prototypes"].detach().to(device=device, dtype=torch.float32),
        )
        self.register_buffer(
            "clip_mean",
            torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "clip_std",
            torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.logit_scale = float(ckpt.get("logit_scale", 22.0))
        self.checkpoint_metadata = {
            "input_height": int(ckpt.get("input_height", 384)),
            "input_width": int(ckpt.get("input_width", 512)),
            "semantic_ids_by_channel": list(ckpt["semantic_ids_by_channel"]),
            "model_config": {"out_channels": int(len(ckpt["semantic_ids_by_channel"]))},
            "architecture": "convnext_clip_fpn",
        }
        self.dropout_p = 0.0

    def forward(self, x):
        normed = (x - self.clip_mean) / self.clip_std
        use_amp = normed.device.type == "cuda"
        with torch.autocast(device_type=normed.device.type, dtype=torch.float16, enabled=use_amp):
            dense, _ = self.segmenter.forward_dense_features(normed)
        return self.logit_scale * torch.einsum("bdhw,cd->bchw", dense.float(), self.text_prototypes)

CAMERA_TOPIC = "/uav/rgb/image_raw/compressed"
CLASS_ID_TOPIC = "/uav/semantic_segmentation/class_id"
CONFIDENCE_TOPIC = "/uav/semantic_segmentation/confidence"
OVERLAY_TOPIC = "/uav/semantic_segmentation/overlay"
ROAD_MASK_TOPIC = "/uav/road_segmentation/mask"
def _resolve_package_root():
    source_candidate = Path(__file__).resolve().parents[1]
    if (source_candidate / "config/semantic_classes_v1.json").is_file():
        return source_candidate
    try:
        import rospkg

        return Path(rospkg.RosPack().get_path("callis_road_segmentation"))
    except Exception:
        return source_candidate


PACKAGE_ROOT = _resolve_package_root()
DEFAULT_CLASSES = PACKAGE_ROOT / "config/semantic_classes_v1.json"


def default_model_config():
    configured = os.environ.get("CALLIS_SEMANTIC_MODEL_CONFIG")
    if configured:
        return Path(configured).expanduser()
    for name in ("semantic_unet_v2.json", "semantic_unet_v1.json"):
        candidate = PACKAGE_ROOT / "config" / name
        if candidate.is_file():
            return candidate
    return None


def _resolve_path(value, base):
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    candidate = (Path(base) / path).resolve()
    if candidate.exists():
        return candidate
    return candidate


def _parse_color(value):
    value = str(value).lstrip("#")
    if len(value) != 6:
        raise ValueError(f"invalid RGB color {value!r}")
    return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))


def load_class_config(model_config, model_config_path):
    inline = model_config.get("classes")
    if isinstance(inline, list):
        return {"classes": inline}
    value = (model_config.get("classes_config") or model_config.get("class_config")
             or model_config.get("class_config_path"))
    if isinstance(value, dict):
        value = value.get("path")
    candidates = []
    if value:
        candidates.append(_resolve_path(value, Path(model_config_path).parent))
    candidates.append(DEFAULT_CLASSES)
    for candidate in candidates:
        if Path(candidate).is_file():
            return json.loads(Path(candidate).read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"semantic class config not found; tried {[str(item) for item in candidates]}")


def _resolve_device(value):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(value)


class SemanticSegmentationEngine:
    """ROS-free multi-class segmentation engine.

    Loads a SHA-256 verified checkpoint, auto-detects input dimensions and
    dropout from checkpoint metadata, and returns original-resolution
    class/confidence/overlay/road-mask arrays.
    """

    def __init__(self, model_config, device="auto", threads=4):
        model_config_path = Path(model_config).resolve()
        self.model_config_path = model_config_path
        config = json.loads(model_config_path.read_text(encoding="utf-8"))
        self.runtime_config = config
        checkpoint_value = (config.get("checkpoint") or config.get("checkpoint_file")
                            or config.get("model_checkpoint"))
        if not checkpoint_value:
            raise ValueError(f"{model_config_path} has no checkpoint field")
        checkpoint_path = _resolve_path(checkpoint_value, model_config_path.parent)
        expected_sha = config.get("sha256") or config.get("checkpoint_sha256")
        if not expected_sha:
            raise ValueError(f"{model_config_path} has no checkpoint sha256")
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

        self.device = _resolve_device(device)
        if threads and threads > 0:
            torch.set_num_threads(int(threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self.architecture = str(config.get("architecture", "unet"))
        if self.architecture == "convnext_clip_fpn":
            self.model = _ConvNeXtClipAdapter(checkpoint_path, str(expected_sha), device=self.device)
        else:
            self.model = load_checkpoint(checkpoint_path, str(expected_sha), device=self.device)
        metadata = self.model.checkpoint_metadata
        model_config = metadata.get("model_config", {})
        self.out_channels = int(model_config.get("out_channels", 1))
        self.input_height, self.input_width = checkpoint_input_size(metadata)
        if config.get("input_height") and config.get("input_width"):
            self.input_height = int(config["input_height"])
            self.input_width = int(config["input_width"])
        self.dropout = float(config.get("dropout", self.model.dropout_p))
        self.binary = self.out_channels == 1
        if self.binary:
            self.semantic_ids = [1]
        else:
            semantic_ids = (config.get("semantic_ids_by_channel")
                            or metadata.get("semantic_ids_by_channel"))
            if not semantic_ids:
                raise ValueError("checkpoint/config has no semantic_ids_by_channel")
            self.semantic_ids = [int(value) for value in semantic_ids]
            if len(self.semantic_ids) != self.out_channels:
                raise ValueError(
                    f"{len(self.semantic_ids)} semantic IDs for {self.out_channels} channels")

        classes_cfg = load_class_config(config, model_config_path)
        self.classes = classes_cfg["classes"]
        self.name_by_id = {int(item["id"]): item.get("name_en", item.get("key", str(item["id"])))
                           for item in self.classes}
        self.color_by_id = {int(item["id"]): _parse_color(item["color"])
                            for item in self.classes}
        missing = [class_id for class_id in self.semantic_ids if class_id not in self.name_by_id]
        if missing:
            raise ValueError(f"semantic IDs missing from class config: {missing}")
        self.model.eval()
        self._warmup()

    def _warmup(self):
        dummy = torch.zeros(1, 3, self.input_height, self.input_width, device=self.device)
        with torch.inference_mode():
            self.model(dummy)

    def preprocess(self, rgb):
        if isinstance(rgb, np.ndarray):
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f"expected HxWx3 RGB array, got {rgb.shape}")
            image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
        elif isinstance(rgb, Image.Image):
            image = rgb.convert("RGB")
        else:
            raise TypeError(f"unsupported image type: {type(rgb)!r}")
        original = np.asarray(image, dtype=np.uint8)
        resized = image.resize((self.input_width, self.input_height),
                               Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)
        return tensor.to(self.device), original

    def _overlay(self, rgb, class_ids):
        output = rgb.astype(np.float32).copy()
        for class_id in np.unique(class_ids):
            class_id = int(class_id)
            if class_id in (0, 255) or class_id not in self.color_by_id:
                continue
            select = class_ids == class_id
            color = np.asarray(self.color_by_id[class_id], dtype=np.float32)
            output[select] = 0.54 * output[select] + 0.46 * color
        return np.clip(output, 0.0, 255.0).astype(np.uint8)

    def segment(self, rgb):
        """Segment a PIL/numpy RGB image; returns original-resolution arrays."""
        start = time.perf_counter()
        tensor, original = self.preprocess(rgb)
        height, width = original.shape[:2]
        with torch.inference_mode():
            logits = self.model(tensor)
            logits = F.interpolate(logits, size=(height, width), mode="bilinear",
                                   align_corners=False)
            if self.binary:
                road_probability = logits[:, 0].sigmoid()[0]
                road = road_probability >= 0.5
                class_ids = road.to(torch.uint8).cpu().numpy()
                confidence = torch.where(road, road_probability, 1.0 - road_probability)
            else:
                probabilities = logits.softmax(dim=1)[0]
                confidence, channel = probabilities.max(dim=0)
                class_ids = np.asarray(self.semantic_ids, dtype=np.uint8)[
                    channel.cpu().numpy().astype(np.uint8)]
        confidence_u8 = np.round(np.clip(confidence.cpu().numpy(), 0.0, 1.0) * 255.0).astype(np.uint8)
        result = {
            "class_ids": class_ids.astype(np.uint8),
            "confidence": confidence_u8,
            "overlay": self._overlay(original, class_ids),
            "road_mask": (class_ids == 1).astype(np.uint8),
            "input_size": (self.input_height, self.input_width),
            "original_size": (height, width),
            "latency_ms": (time.perf_counter() - start) * 1000.0,
            "semantic_ids_by_channel": list(self.semantic_ids),
            "binary": self.binary,
        }
        return result


def image_message(pixels, encoding, header):
    from sensor_msgs.msg import Image as RosImage

    height, width = pixels.shape[:2]
    channels = 1 if pixels.ndim == 2 else pixels.shape[2]
    return RosImage(header=header, height=height, width=width, encoding=encoding,
                    is_bigendian=0, step=width * channels, data=pixels.tobytes())


class LatestFrame:
    """Single-slot mailbox: drop stale frames instead of queueing them."""

    def __init__(self):
        self.lock = Lock()
        self.pending = None

    def receive(self, message):
        with self.lock:
            self.pending = message

    def take(self):
        with self.lock:
            message, self.pending = self.pending, None
        return message


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=default_model_config())
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--publish-road-mask", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="publish /uav/road_segmentation/mask (default: true)")
    parser.add_argument("--publish-overlay", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="publish /uav/semantic_segmentation/overlay (default: true)")
    parser.add_argument("--max-rate-hz", type=float, default=0.0,
                        help="cap inference at this many frames per second; "
                             "0 disables throttling (default: 0.0)")
    parser.add_argument("--ready-file", type=Path,
                        help="touch this file after publishing the first frame")
    return parser


def main():
    parser = _build_parser()
    # Keep --help usable on a machine without ROS/rospy installed.
    if any(argument in ("-h", "--help") for argument in sys.argv[1:]):
        parser.parse_args()
    import rospy
    from sensor_msgs.msg import CompressedImage, Image as RosImage

    args = parser.parse_args(rospy.myargv()[1:])
    if args.model_config is None:
        parser.error("--model-config is required (no semantic_unet_v2/v1 runtime config found)")
    if args.max_rate_hz < 0.0 or not np.isfinite(args.max_rate_hz):
        parser.error("--max-rate-hz must be a finite non-negative value")
    engine = SemanticSegmentationEngine(args.model_config, args.device, args.threads)
    rospy.init_node("callis_live_semantic_segmentation")
    publishers = {
        "class_id": rospy.Publisher(CLASS_ID_TOPIC, RosImage, queue_size=1),
        "confidence": rospy.Publisher(CONFIDENCE_TOPIC, RosImage, queue_size=1),
    }
    if args.publish_overlay:
        publishers["overlay"] = rospy.Publisher(OVERLAY_TOPIC, RosImage, queue_size=1)
    if args.publish_road_mask:
        publishers["road_mask"] = rospy.Publisher(ROAD_MASK_TOPIC, RosImage, queue_size=1)
    frames = LatestFrame()
    subscriber = rospy.Subscriber(CAMERA_TOPIC, CompressedImage, frames.receive,
                                  queue_size=1, buff_size=2**22, tcp_nodelay=True)
    rospy.loginfo("Semantic U-Net ready (%dx%d, %s). Camera: %s",
                  engine.input_width, engine.input_height, engine.device, CAMERA_TOPIC)
    rospy.loginfo("Publishing %s, %s%s%s", CLASS_ID_TOPIC, CONFIDENCE_TOPIC,
                  f", {OVERLAY_TOPIC}" if args.publish_overlay else "",
                  f", {ROAD_MASK_TOPIC}" if args.publish_road_mask else "")
    if args.max_rate_hz > 0.0:
        rospy.loginfo("Inference capped at %.2f FPS", args.max_rate_hz)
    frame_interval = 1.0 / args.max_rate_hz if args.max_rate_hz > 0.0 else 0.0
    next_frame_time = 0.0
    count = 0
    first_frame = True
    interval_start = time.monotonic()
    try:
        while not rospy.is_shutdown():
            if frame_interval > 0.0:
                delay = next_frame_time - time.monotonic()
                if delay > 0.0:
                    time.sleep(delay)
            message = frames.take()
            if message is None:
                time.sleep(0.005)
                continue
            if frame_interval > 0.0:
                next_frame_time = time.monotonic() + frame_interval
            try:
                with Image.open(BytesIO(message.data)) as source:
                    rgb = source.convert("RGB")
            except (ValueError, OSError) as error:
                rospy.logwarn_throttle(5, "Camera frame could not be decoded: %s", error)
                continue
            result = engine.segment(rgb)
            publishers["class_id"].publish(
                image_message(result["class_ids"], "mono8", message.header))
            publishers["confidence"].publish(
                image_message(result["confidence"], "mono8", message.header))
            if args.publish_overlay:
                publishers["overlay"].publish(
                    image_message(result["overlay"], "rgb8", message.header))
            if args.publish_road_mask:
                publishers["road_mask"].publish(
                    image_message(result["road_mask"], "mono8", message.header))
            if first_frame and args.ready_file is not None:
                args.ready_file.parent.mkdir(parents=True, exist_ok=True)
                args.ready_file.touch()
            first_frame = False
            count += 1
            now = time.monotonic()
            if count == 1 or now - interval_start >= 5.0:
                rospy.loginfo("Published %d frames in %.1f s, latest %.1f ms",
                              count, now - interval_start, result["latency_ms"])
                count, interval_start = 0, now
    finally:
        subscriber.unregister()


if __name__ == "__main__":
    main()