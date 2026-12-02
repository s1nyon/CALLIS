#!/usr/bin/env python3
"""Lightweight ROS Noetic bridge calling the host OpenVocabConvNeXtFPN GPU server.

Subscribes:
  - /uav/rgb/image_raw       (sensor_msgs/Image, rgb8)
  - /uav/aerial_georef/odom  (nav_msgs/Odometry, optional for trajectory Path)

Publishes (preserving exact input RGB header.stamp for C++ aerial_semantic_fusion_node):
  - /uav/semantic_segmentation/class_id    (sensor_msgs/Image, mono8, 1024x1024)
  - /uav/semantic_segmentation/confidence  (sensor_msgs/Image, mono8 0..255, 1024x1024)
  - /uav/semantic_segmentation/overlay     (sensor_msgs/Image, rgb8, 512x512)
  - /callis/live_open_vocab/rgb_overlay    (sensor_msgs/Image, rgb8, RViz alias)
  - /callis/live_open_vocab/trajectory     (nav_msgs/Path, thinned aerial trail)
"""

from __future__ import annotations

import base64
import io
import json
import math
import threading
import time
import urllib.request
from typing import Optional

import numpy as np
from PIL import Image
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path as RosPath
from sensor_msgs.msg import Image as RosImage


class LiveOpenVocabSegBridge:
    def __init__(self) -> None:
        self.server_url = str(rospy.get_param("~server_url", "http://127.0.0.1:18090")).rstrip("/")
        self.rgb_topic = str(rospy.get_param("~rgb_topic", "/uav/rgb/image_raw"))
        self.odom_topic = str(rospy.get_param("~odom_topic", "/uav/aerial_georef/odom"))
        self.max_rate_hz = float(rospy.get_param("~max_rate_hz", 10.0))
        self.jpeg_quality = int(rospy.get_param("~jpeg_quality", 90))
        self.map_frame = str(rospy.get_param("~map_frame", "callis_map"))

        self._lock = threading.Lock()
        self._latest_rgb: Optional[RosImage] = None
        self._has_new_rgb = False
        self._event = threading.Event()
        self._last_infer_wall = 0.0
        self._frames_done = 0

        self._path_msg = RosPath()
        self._path_msg.header.frame_id = self.map_frame
        self._last_path_xyz = None

        self.pub_cid = rospy.Publisher("/uav/semantic_segmentation/class_id", RosImage, queue_size=2)
        self.pub_conf = rospy.Publisher("/uav/semantic_segmentation/confidence", RosImage, queue_size=2)
        self.pub_overlay = rospy.Publisher("/uav/semantic_segmentation/overlay", RosImage, queue_size=2)
        self.pub_rviz_overlay = rospy.Publisher("/callis/live_open_vocab/rgb_overlay", RosImage, queue_size=2)
        self.pub_traj = rospy.Publisher("/callis/live_open_vocab/trajectory", RosPath, queue_size=2)

        rospy.Subscriber(self.rgb_topic, RosImage, self._on_rgb, queue_size=2, buff_size=2**24)
        rospy.Subscriber(self.odom_topic, Odometry, self._on_odom, queue_size=20)

        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()
        rospy.loginfo(
            "live_open_vocab_seg_node ready: server=%s max_rate=%.1f Hz rgb=%s",
            self.server_url,
            self.max_rate_hz,
            self.rgb_topic,
        )

    def _on_rgb(self, msg: RosImage) -> None:
        with self._lock:
            self._latest_rgb = msg
            self._has_new_rgb = True
        self._event.set()

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        xyz = (float(p.x), float(p.y), float(p.z))
        if self._last_path_xyz is not None:
            dist = math.sqrt(
                (xyz[0] - self._last_path_xyz[0]) ** 2
                + (xyz[1] - self._last_path_xyz[1]) ** 2
                + (xyz[2] - self._last_path_xyz[2]) ** 2
            )
            if dist < 1.0:
                return
        self._last_path_xyz = xyz
        ps = PoseStamped()
        ps.header = msg.header
        ps.header.frame_id = self.map_frame
        ps.pose = msg.pose.pose
        self._path_msg.header.stamp = msg.header.stamp
        self._path_msg.poses.append(ps)
        if len(self._path_msg.poses) > 4000:
            self._path_msg.poses = self._path_msg.poses[-4000:]
        self.pub_traj.publish(self._path_msg)

    def _decode_rgb_to_jpeg(self, msg: RosImage) -> bytes:
        h, w = int(msg.height), int(msg.width)
        enc = msg.encoding.lower()
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        if enc in ("rgb8", "bgr8"):
            img = arr.reshape((h, msg.step // 3, 3))[:, :w, :]
            if enc == "bgr8":
                img = img[:, :, ::-1]
        elif enc in ("rgba8", "bgra8"):
            img = arr.reshape((h, msg.step // 4, 4))[:, :w, :3]
            if enc == "bgra8":
                img = img[:, :, ::-1]
        else:
            raise ValueError(f"unsupported RGB encoding: {msg.encoding}")
        buf = io.BytesIO()
        Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=self.jpeg_quality)
        return buf.getvalue()

    def _make_ros_img(self, arr: np.ndarray, encoding: str, header) -> RosImage:
        out = RosImage()
        out.header = header
        out.height = int(arr.shape[0])
        out.width = int(arr.shape[1])
        out.encoding = encoding
        out.is_bigendian = 0
        channels = 1 if arr.ndim == 2 else int(arr.shape[2])
        out.step = int(arr.shape[1]) * channels
        out.data = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
        return out

    def _worker_loop(self) -> None:
        min_period = 1.0 / max(self.max_rate_hz, 0.1)
        while not rospy.is_shutdown():
            self._event.wait(timeout=0.2)
            self._event.clear()
            with self._lock:
                if not self._has_new_rgb or self._latest_rgb is None:
                    continue
                msg = self._latest_rgb
                self._has_new_rgb = False

            now = time.monotonic()
            wait_s = min_period - (now - self._last_infer_wall)
            if wait_s > 0.0:
                time.sleep(wait_s)

            try:
                jpeg_bytes = self._decode_rgb_to_jpeg(msg)
                req = urllib.request.Request(
                    f"{self.server_url}/infer",
                    data=jpeg_bytes,
                    headers={"Content-Type": "application/octet-stream"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))

                cid_arr = np.asarray(
                    Image.open(io.BytesIO(base64.b64decode(payload["class_id_png"]))),
                    dtype=np.uint8,
                )
                conf_arr = np.asarray(
                    Image.open(io.BytesIO(base64.b64decode(payload["conf_png"]))),
                    dtype=np.uint8,
                )
                ov_arr = np.asarray(
                    Image.open(io.BytesIO(base64.b64decode(payload["overlay_png"]))),
                    dtype=np.uint8,
                )

                self.pub_cid.publish(self._make_ros_img(cid_arr, "mono8", msg.header))
                self.pub_conf.publish(self._make_ros_img(conf_arr, "mono8", msg.header))
                ov_msg = self._make_ros_img(ov_arr, "rgb8", msg.header)
                self.pub_overlay.publish(ov_msg)
                self.pub_rviz_overlay.publish(ov_msg)

                self._last_infer_wall = time.monotonic()
                self._frames_done += 1
                if self._frames_done % 25 == 1:
                    rospy.loginfo(
                        "live_open_vocab_seg_node: frame=%d backend=%s infer=%.1f ms (model=%.1f ms)",
                        self._frames_done,
                        payload.get("backend", "unknown"),
                        float(payload.get("infer_ms", 0.0)),
                        float(payload.get("model_ms", 0.0)),
                    )
            except Exception as exc:
                rospy.logwarn_throttle(5.0, "live_open_vocab_seg_node infer failed: %s", exc)
                time.sleep(0.2)


def main() -> int:
    rospy.init_node("live_open_vocab_seg_node")
    LiveOpenVocabSegBridge()
    rospy.spin()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
