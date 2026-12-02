#!/usr/bin/env python3
"""Run the frozen Callis U-Net on the live ROS Noetic camera stream."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from threading import Lock
import time

import cv2
import numpy as np
from PIL import Image
import rospkg
import rospy
from sensor_msgs.msg import CompressedImage, Image as RosImage
import torch

from unet_inference import INPUT_SIZE, load_checkpoint, predict_tensor, restore_mask, rgb_tensor


CAMERA_TOPIC = "/uav/rgb/image_raw/compressed"
OVERLAY_TOPIC = "/uav/road_segmentation/overlay"
MASK_TOPIC = "/uav/road_segmentation/mask"
WINDOW = "Callis | Downward RGB + road segmentation"


def default_config():
    relative = Path("config/nadir_unet_v0.json")
    candidate = Path(__file__).resolve().parents[1] / relative
    if candidate.is_file():
        return candidate
    return Path(rospkg.RosPack().get_path("callis_road_segmentation")) / relative


class RoadInference:
    def __init__(self, threads, model_config):
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        config = json.loads(model_config.read_text(encoding="utf-8"))
        checkpoint = model_config.parent / config["checkpoint"]
        self.model = load_checkpoint(checkpoint, config["sha256"])
        predict_tensor(self.model, torch.zeros(3, *INPUT_SIZE[::-1]))

    def segment(self, rgb):
        prediction = predict_tensor(self.model, rgb_tensor(rgb))
        mask = np.asarray(restore_mask(prediction, rgb.size))
        overlay = np.array(rgb)
        road = mask == 1
        overlay[road] = (0.6 * overlay[road] + 0.4 * np.array([0, 220, 95])).astype(np.uint8)
        return mask, overlay


def image_message(pixels, encoding, header):
    height, width = pixels.shape[:2]
    channels = 1 if pixels.ndim == 2 else pixels.shape[2]
    return RosImage(header=header, height=height, width=width, encoding=encoding,
                    is_bigendian=0, step=width * channels, data=pixels.tobytes())


class LatestFrame:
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


def preview(rgb, overlay):
    side_by_side = np.concatenate((np.asarray(rgb), overlay), axis=1)
    cv2.imshow(WINDOW, cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, help="checkpoint path and SHA-256 JSON")
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--no-window", action="store_true", help="publish ROS outputs without opening a window")
    parser.add_argument("--ready-file", type=Path, help="touch this file after publishing the first overlay")
    args = parser.parse_args(rospy.myargv()[1:])

    inference = RoadInference(args.threads, args.model_config or default_config())
    rospy.init_node("callis_nadir_road")
    overlay_publisher = rospy.Publisher(OVERLAY_TOPIC, RosImage, queue_size=1)
    mask_publisher = rospy.Publisher(MASK_TOPIC, RosImage, queue_size=1)
    frames = LatestFrame()
    subscriber = rospy.Subscriber(CAMERA_TOPIC, CompressedImage, frames.receive,
                                  queue_size=1, buff_size=2**22, tcp_nodelay=True)
    rospy.loginfo("Waiting for %s. Road overlay: %s", CAMERA_TOPIC, OVERLAY_TOPIC)
    if not args.no_window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 480)

    count = 0
    first_frame = True
    interval_start = time.monotonic()
    try:
        while not rospy.is_shutdown():
            message = frames.take()
            if message is not None:
                start = time.monotonic()
                try:
                    with Image.open(BytesIO(message.data)) as source:
                        rgb = source.convert("RGB")
                except (ValueError, OSError) as error:
                    rospy.logwarn_throttle(5, "Camera frame could not be decoded: %s", error)
                    continue
                mask, overlay = inference.segment(rgb)
                mask_publisher.publish(image_message(mask, "mono8", message.header))
                overlay_publisher.publish(image_message(overlay, "rgb8", message.header))
                if not args.no_window:
                    preview(rgb, overlay)
                if first_frame and args.ready_file is not None:
                    args.ready_file.touch()
                count += 1
                now = time.monotonic()
                if first_frame or now - interval_start >= 5:
                    rospy.loginfo("Published %d frames in %.1f s, latest frame %.1f ms",
                                  count, now - interval_start, 1000 * (now - start))
                    first_frame = False
                    count, interval_start = 0, now
            if args.no_window:
                if message is None:
                    time.sleep(0.01)
            elif cv2.waitKey(1 if message is not None else 10) & 0xff in (27, ord("q")):
                break
    finally:
        subscriber.unregister()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
