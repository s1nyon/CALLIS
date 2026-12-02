#!/usr/bin/env python3
"""Callis v2.0 Real-Time Incremental Holographic OpenVocab-3D Mapping Node for RViz.

Streams live 105m M400 sensor data (Scheme A ESKF pose + 10 Hz LiDAR + 1024x1024 RGB)
to the host RTX 4060 ClearCLIP+FastSAM server (http://127.0.0.1:18090/infer) and
incrementally builds & publishes a de-ghosted, neon-boosted holographic 3D semantic map
directly in RViz in real time!

Published Topics:
  - /callis/live_open_vocab/semantic_map  (sensor_msgs/PointCloud2, RGB8 incremental map)
  - /callis/live_open_vocab/current_scan  (sensor_msgs/PointCloud2, live laser sweep)
  - /callis/live_open_vocab/trajectory    (nav_msgs/Path, glowing flight trail)
  - /callis/live_open_vocab/rgb_overlay   (sensor_msgs/Image, live semantic RGB preview)
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import sys
import threading
import time
import urllib.request
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path as RosPath
from sensor_msgs.msg import CameraInfo, Image as RosImage, PointCloud2, PointField
from std_msgs.msg import Header

_WS_SRC = Path(__file__).resolve().parents[2]
for p in (
    str(_WS_SRC / "callis_aerial_georef" / "src"),
    str(_WS_SRC / "callis_semantic_fusion_3d" / "scripts"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from callis_aerial_georef.georef_utils import (  # noqa: E402
    GeorefConfig,
    PoseEstimate,
    project_scan_to_world,
    quat_to_rot,
    rot_to_rpy,
    rpy_to_rot,
)
from open_vocab_query_node import _pack_xyzrgb_cloud  # noqa: E402


# Holographic neon-boosted Callis palette for pure-black RViz rendering
HOLO_PALETTE = np.zeros((256, 3), dtype=np.uint8)
HOLO_PALETTE[0] = (75, 95, 118)     # Unknown (cool slate)
HOLO_PALETTE[1] = (45, 165, 255)    # Road (neon cyber blue)
HOLO_PALETTE[2] = (255, 185, 45)    # Building (luminous gold)
HOLO_PALETTE[3] = (30, 225, 135)    # Vegetation (emerald hologram)
HOLO_PALETTE[4] = (120, 235, 110)   # Grass
HOLO_PALETTE[5] = (185, 135, 255)   # Sidewalk (electric violet)
HOLO_PALETTE[6] = (175, 138, 98)    # Terrain (warm sand)
HOLO_PALETTE[7] = (255, 72, 96)     # Vehicle (crimson neon)
HOLO_PALETTE[8] = (210, 228, 248)   # Other (ice silver)


def _unpack_xyz(msg: PointCloud2) -> np.ndarray:
    fields = {f.name: f for f in msg.fields}
    n_pts = int(msg.width) * int(msg.height)
    if n_pts == 0 or "x" not in fields:
        return np.zeros((0, 3), dtype=np.float64)
    dt = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": ["<f4", "<f4", "<f4"],
            "offsets": [fields["x"].offset, fields["y"].offset, fields["z"].offset],
            "itemsize": int(msg.point_step),
        }
    )
    arr = np.frombuffer(memoryview(msg.data), dtype=dt, count=n_pts)
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64)
    return xyz[np.all(np.isfinite(xyz), axis=1)]


class LiveOpenVocabMapperNode:
    def __init__(self) -> None:
        self.map_frame = str(rospy.get_param("~map_frame", "callis_map"))
        self.gpu_url = str(rospy.get_param("~gpu_server_url", "http://127.0.0.1:18090/infer"))
        self.voxel_m = float(rospy.get_param("~voxel_m", 0.25))
        self.max_range_m = float(rospy.get_param("~max_range_m", 145.0))
        self.min_alt_m = float(rospy.get_param("~min_alt_m", 25.0))
        self.max_tilt_deg = float(rospy.get_param("~max_tilt_deg", 8.5))
        self.publish_hz = float(rospy.get_param("~publish_hz", 2.0))

        default_sf = _WS_SRC / "callis_sim" / "config" / "sensor_frames.json"
        sf_path = Path(rospy.get_param("~sensor_frames", str(default_sf)))
        self.cfg = GeorefConfig.from_sensor_frames(sf_path)
        sf_data = json.loads(sf_path.read_text(encoding="utf-8"))
        rgb_cfg = sf_data["rgb"]
        self.R_base_cam = rpy_to_rot(*[float(v) for v in rgb_cfg["rpy"]]) @ quat_to_rot(
            np.asarray(rgb_cfg["optical_quaternion_xyzw"], dtype=np.float64)
        )
        self.t_base_cam = np.asarray(rgb_cfg["xyz"], dtype=np.float64)

        self._lock = threading.Lock()
        self._latest_pose: Optional[PoseEstimate] = None
        self._latest_K: Optional[np.ndarray] = None
        self._latest_img_hw: Tuple[int, int] = (1024, 1024)
        self._pending_rgb: Optional[Tuple[float, bytes, PoseEstimate]] = None
        self._latest_seg: Optional[Tuple[np.ndarray, np.ndarray, PoseEstimate, Tuple[int, int]]] = None

        # Incremental online voxel store: packed_key -> [x, y, z, label, conf]
        self._voxels: Dict[int, Tuple[float, float, float, int, float]] = {}
        self._path_msg = RosPath()
        self._path_msg.header.frame_id = self.map_frame
        self._last_path_xy: Optional[np.ndarray] = None

        self.pub_map = rospy.Publisher("/callis/live_open_vocab/semantic_map", PointCloud2, queue_size=1)
        self.pub_scan = rospy.Publisher("/callis/live_open_vocab/current_scan", PointCloud2, queue_size=2)
        self.pub_path = rospy.Publisher("/callis/live_open_vocab/trajectory", RosPath, queue_size=2)
        self.pub_overlay = rospy.Publisher("/callis/live_open_vocab/rgb_overlay", RosImage, queue_size=1)

        self.sub_odom = rospy.Subscriber("/uav/aerial_georef/odom", Odometry, self._on_odom, queue_size=20)
        self.sub_cinfo = rospy.Subscriber("/uav/rgb/camera_info", CameraInfo, self._on_cinfo, queue_size=2)
        self.sub_rgb = rospy.Subscriber("/uav/rgb/image_raw", RosImage, self._on_rgb, queue_size=1, buff_size=2**24)
        self.sub_lidar = rospy.Subscriber("/uav/lidar/points", PointCloud2, self._on_lidar, queue_size=5)

        self._stop = False
        self._worker = threading.Thread(target=self._gpu_worker_loop, daemon=True)
        self._worker.start()
        self._pub_timer = rospy.Timer(rospy.Duration(1.0 / max(0.5, self.publish_hz)), self._on_publish_timer)

        rospy.loginfo(
            "live_open_vocab_mapper_node ready (voxel=%.2fm, max_range=%.0fm, gpu=%s)",
            self.voxel_m,
            self.max_range_m,
            self.gpu_url,
        )

    def _on_cinfo(self, msg: CameraInfo) -> None:
        if len(msg.K) >= 9 and msg.K[0] > 0:
            self._latest_K = np.asarray(msg.K, dtype=np.float64).reshape(3, 3)
            self._latest_img_hw = (int(msg.height), int(msg.width))

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        pose = PoseEstimate(
            stamp_s=msg.header.stamp.to_sec(),
            pos_enu=np.array([p.x, p.y, p.z], dtype=np.float64),
            vel_enu=np.array([v.x, v.y, v.z], dtype=np.float64),
            rot_eb=quat_to_rot(np.array([q.x, q.y, q.z, q.w], dtype=np.float64)),
        )
        with self._lock:
            self._latest_pose = pose

        # Append to glowing RViz trajectory trail every 1.0 m
        xy = pose.pos_enu[:2]
        if self._last_path_xy is None or float(np.linalg.norm(xy - self._last_path_xy)) >= 1.0:
            self._last_path_xy = xy.copy()
            ps = PoseStamped()
            ps.header = Header(stamp=msg.header.stamp, frame_id=self.map_frame)
            ps.pose = msg.pose.pose
            self._path_msg.header.stamp = msg.header.stamp
            self._path_msg.poses.append(ps)
            self.pub_path.publish(self._path_msg)

    def _on_rgb(self, msg: RosImage) -> None:
        with self._lock:
            pose = self._latest_pose
        if pose is None or pose.pos_enu[2] < self.min_alt_m:
            return
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding == "bgr8":
            arr = arr[:, :, ::-1]
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
        with self._lock:
            self._pending_rgb = (msg.header.stamp.to_sec(), buf.getvalue(), pose)

    def _gpu_worker_loop(self) -> None:
        while not self._stop and not rospy.is_shutdown():
            item = None
            with self._lock:
                if self._pending_rgb is not None:
                    item = self._pending_rgb
                    self._pending_rgb = None
            if item is None:
                time.sleep(0.05)
                continue
            _, jpg_bytes, pose = item
            try:
                req = urllib.request.Request(
                    self.gpu_url,
                    data=jpg_bytes,
                    headers={"Content-Type": "image/jpeg"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                cid_img = np.asarray(Image.open(io.BytesIO(base64.b64decode(res["class_id_png"]))), dtype=np.uint8)
                conf_img = np.asarray(Image.open(io.BytesIO(base64.b64decode(res["conf_png"]))), dtype=np.float32) / 255.0
                ov_img = np.asarray(Image.open(io.BytesIO(base64.b64decode(res["overlay_png"]))), dtype=np.uint8)

                with self._lock:
                    self._latest_seg = (cid_img, conf_img, pose, (int(res["orig_height"]), int(res["orig_width"])))

                # Publish live semantic overlay image to RViz
                img_msg = RosImage()
                img_msg.header = Header(stamp=rospy.Time.now(), frame_id="uav/rgb_optical_frame")
                img_msg.height = int(ov_img.shape[0])
                img_msg.width = int(ov_img.shape[1])
                img_msg.encoding = "rgb8"
                img_msg.step = img_msg.width * 3
                img_msg.data = np.ascontiguousarray(ov_img).tobytes()
                self.pub_overlay.publish(img_msg)
            except Exception as exc:
                rospy.logwarn_throttle(5.0, "live_open_vocab_mapper: GPU server wait/err: %s", exc)
                time.sleep(0.5)

    def _on_lidar(self, msg: PointCloud2) -> None:
        with self._lock:
            pose = self._latest_pose
            seg = self._latest_seg
            K = self._latest_K
        if pose is None or pose.pos_enu[2] < self.min_alt_m:
            return
        roll, pitch, _ = rot_to_rpy(pose.rot_eb)
        if abs(math.degrees(roll)) > self.max_tilt_deg or abs(math.degrees(pitch)) > self.max_tilt_deg:
            return

        pts_lidar = _unpack_xyz(msg)
        world_pts = project_scan_to_world(pts_lidar, pose, self.cfg, min_range_m=5.0, max_range_m=self.max_range_m)
        if world_pts.shape[0] == 0:
            return

        # Publish bright cyan live laser sweep
        sweep_rgb = np.tile(np.array([[100, 245, 255]], dtype=np.uint8), (world_pts.shape[0], 1))
        self.pub_scan.publish(_pack_xyzrgb_cloud(world_pts, sweep_rgb, msg.header.stamp, self.map_frame))

        # Project world points into latest open-vocab semantic frame to colorize live
        labels = np.zeros((world_pts.shape[0],), dtype=np.uint8)
        confs = np.zeros((world_pts.shape[0],), dtype=np.float32)
        if seg is not None and K is not None:
            cid_img, conf_img, seg_pose, (orig_h, orig_w) = seg
            sh, sw = cid_img.shape[:2]
            sx, sy = sw / float(orig_w), sh / float(orig_h)
            fx, fy = float(K[0, 0]) * sx, float(K[1, 1]) * sy
            cx, cy = float(K[0, 2]) * sx, float(K[1, 2]) * sy

            R_wc = seg_pose.rot_eb @ self.R_base_cam
            t_wc = seg_pose.pos_enu + seg_pose.rot_eb @ self.t_base_cam
            pts_c = (world_pts - t_wc[None, :]) @ R_wc
            z = pts_c[:, 2]
            valid_z = (z >= 10.0) & (z <= 250.0)
            if np.any(valid_z):
                iz = np.flatnonzero(valid_z)
                u = np.round(fx * (pts_c[iz, 0] / z[iz]) + cx).astype(np.int32)
                v = np.round(fy * (pts_c[iz, 1] / z[iz]) + cy).astype(np.int32)
                in_img = (u >= 0) & (u < sw) & (v >= 0) & (v < sh)
                if np.any(in_img):
                    iv = iz[in_img]
                    labels[iv] = cid_img[v[in_img], u[in_img]]
                    confs[iv] = conf_img[v[in_img], u[in_img]]

        # Insert into incremental voxel dictionary
        ijk = np.floor(world_pts / self.voxel_m).astype(np.int64)
        bias = np.int64(1 << 20)
        keys = (
            (((ijk[:, 0] + bias) & 0x1FFFFF) << 42)
            | (((ijk[:, 1] + bias) & 0x1FFFFF) << 21)
            | ((ijk[:, 2] + bias) & 0x1FFFFF)
        )
        # Keep unique voxels within this scan for fast Python insertion
        _, uniq_idx = np.unique(keys, return_index=True)
        with self._lock:
            vox = self._voxels
            for i in uniq_idx:
                k = int(keys[i])
                lbl = int(labels[i])
                cf = float(confs[i])
                old = vox.get(k)
                if old is None:
                    vox[k] = (float(world_pts[i, 0]), float(world_pts[i, 1]), float(world_pts[i, 2]), lbl, cf)
                elif lbl > 0 and (old[3] == 0 or cf >= old[4] * 0.9):
                    vox[k] = (old[0], old[1], old[2], lbl, max(cf, old[4]))

    def _on_publish_timer(self, _event) -> None:
        with self._lock:
            n = len(self._voxels)
            if n == 0:
                return
            vals = list(self._voxels.values())

        arr = np.asarray(vals, dtype=np.float32)  # (N, 5)
        xyz = arr[:, 0:3]
        lbls = arr[:, 3].astype(np.uint8)
        rgb = HOLO_PALETTE[lbls]
        self.pub_map.publish(_pack_xyzrgb_cloud(xyz, rgb, rospy.Time.now(), self.map_frame))


def main() -> int:
    rospy.init_node("live_open_vocab_mapper_node", anonymous=False)
    LiveOpenVocabMapperNode()
    rospy.spin()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
