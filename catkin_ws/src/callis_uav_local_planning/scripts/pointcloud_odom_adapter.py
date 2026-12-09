#!/usr/bin/env python3
"""Transform FAST-LIO / LIO-GNSS odometry & registered clouds into callis_map for SUPER."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
from typing import Optional, Sequence, Tuple

import numpy as np


_FIELD_FLOAT32 = 7


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def quat_xyzw_to_rot(q_xyzw: Sequence[float]) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rot_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if q[3] < 0.0:
        q = -q
    return q / n


def make_se3(rot: np.ndarray, pos: Sequence[float]) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    t[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return t


def invert_se3(t: np.ndarray) -> np.ndarray:
    rot = t[:3, :3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot.T
    out[:3, 3] = -rot.T @ t[:3, 3]
    return out


def load_t_base_lidar(sensor_frames_path: str, lidar_install: str) -> np.ndarray:
    path = Path(sensor_frames_path)
    if not path.is_file():
        return np.eye(4, dtype=np.float64)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    lidar = cfg["lidar"]
    installs = lidar.get("installations", {})
    selected = lidar_install or lidar.get("default_installation", "upright_tilted")
    profile = {**lidar, **installs.get(selected, {})}
    xyz = profile["xyz"]
    rpy = profile["rpy"]
    return make_se3(rpy_to_rot(rpy[0], rpy[1], rpy[2]), xyz)


class SuperTransformCore:
    """Computes T_map_base and T_map_camera_init cleanly for SUPER ROG-Map."""

    def __init__(
        self,
        t_base_lidar: np.ndarray,
        gnss_fusion: bool = True,
        max_abs_z_m: float = 80.0,
        max_abs_xy_m: float = 2000.0,
    ) -> None:
        self.t_base_lidar = np.asarray(t_base_lidar, dtype=np.float64).copy()
        self.t_lidar_base = invert_se3(self.t_base_lidar)
        self.gnss_fusion = bool(gnss_fusion)
        self.max_abs_z_m = float(max_abs_z_m)
        self.max_abs_xy_m = float(max_abs_xy_m)
        self.lio_degraded = False
        self.latest_raw_lio: Optional[np.ndarray] = None
        self.latest_t_map_cam: np.ndarray = self.t_base_lidar.copy()

    def set_lio_degraded(self, degraded: bool) -> None:
        """Mark FAST-LIO as diverged; stop trusting raw LIO for map alignment."""
        self.lio_degraded = bool(degraded)

    def _is_pose_sane(self, p: Sequence[float]) -> bool:
        """Reject non-finite or grossly out-of-range LIO poses."""
        try:
            xyz = np.asarray(p, dtype=np.float64).reshape(3)
        except (TypeError, ValueError):
            return False
        if not np.isfinite(xyz).all():
            return False
        if abs(float(xyz[2])) > self.max_abs_z_m:
            return False
        return math.hypot(float(xyz[0]), float(xyz[1])) <= self.max_abs_xy_m

    def on_raw_lio(self, p: Sequence[float], q_xyzw: Sequence[float]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.lio_degraded or not self._is_pose_sane(p):
            return None
        t_cam_lidar = make_se3(quat_xyzw_to_rot(q_xyzw), p)
        self.latest_raw_lio = t_cam_lidar
        if self.gnss_fusion:
            return None
        # Without GNSS fusion, level camera_init via T_base_lidar
        self.latest_t_map_cam = self.t_base_lidar
        t_map_lidar = self.t_base_lidar @ t_cam_lidar
        t_map_base = t_map_lidar @ self.t_lidar_base
        return t_map_base[:3, 3].copy(), rot_to_quat_xyzw(t_map_base[:3, :3])

    def on_fused_odom(
        self, p: Sequence[float], q_xyzw: Sequence[float]
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self._is_pose_sane(p):
            return None
        t_map_lidar = make_se3(quat_xyzw_to_rot(q_xyzw), p)
        if not self.lio_degraded and self.latest_raw_lio is not None:
            self.latest_t_map_cam = t_map_lidar @ invert_se3(self.latest_raw_lio)
        t_map_base = t_map_lidar @ self.t_lidar_base
        return t_map_base[:3, 3].copy(), rot_to_quat_xyzw(t_map_base[:3, :3])

    def transform_cloud(self, xyz: np.ndarray) -> np.ndarray:
        if len(xyz) == 0:
            return xyz
        rot = self.latest_t_map_cam[:3, :3]
        trans = self.latest_t_map_cam[:3, 3]
        return (xyz.astype(np.float64) @ rot.T + trans).astype(np.float32)


def _run_ros_node() -> None:
    import rospy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import String

    rospy.init_node("callis_super_adapter", anonymous=False)
    gnss_fusion = bool(rospy.get_param("~gnss_fusion", True))
    lidar_install = str(rospy.get_param("~lidar_install", "upright_tilted"))
    sensor_frames = str(rospy.get_param("~sensor_frames", ""))
    map_frame = str(rospy.get_param("~map_frame", "callis_map"))
    cloud_in_topic = str(rospy.get_param("~cloud_in_topic", "/cloud_registered"))
    raw_odom_topic = str(rospy.get_param("~raw_odom_topic", "/Odometry"))
    fused_odom_topic = str(rospy.get_param("~fused_odom_topic", "/callis/lio_gnss/odometry"))
    lio_stats_topic = str(rospy.get_param("~lio_stats_topic", "/callis/lio_gnss/stats"))
    cloud_out_topic = str(rospy.get_param("~cloud_out_topic", "/callis/super/cloud"))
    odom_out_topic = str(rospy.get_param("~odom_out_topic", "/callis/super/odom"))

    t_base_lidar = load_t_base_lidar(sensor_frames, lidar_install)
    core = SuperTransformCore(t_base_lidar=t_base_lidar, gnss_fusion=gnss_fusion)
    lock = threading.Lock()

    odom_pub = rospy.Publisher(odom_out_topic, Odometry, queue_size=20)
    cloud_pub = rospy.Publisher(cloud_out_topic, PointCloud2, queue_size=10)

    def publish_odom(stamp, p_base: np.ndarray, q_base: np.ndarray, twist) -> None:
        out = Odometry()
        out.header.stamp = stamp
        out.header.frame_id = map_frame
        out.child_frame_id = "uav/base_link"
        out.pose.pose.position.x = float(p_base[0])
        out.pose.pose.position.y = float(p_base[1])
        out.pose.pose.position.z = float(p_base[2])
        out.pose.pose.orientation.x = float(q_base[0])
        out.pose.pose.orientation.y = float(q_base[1])
        out.pose.pose.orientation.z = float(q_base[2])
        out.pose.pose.orientation.w = float(q_base[3])
        out.twist = twist
        odom_pub.publish(out)

    def raw_odom_cb(msg: Odometry) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        with lock:
            res = core.on_raw_lio([pos.x, pos.y, pos.z], [ori.x, ori.y, ori.z, ori.w])
        if res is not None:
            publish_odom(msg.header.stamp, res[0], res[1], msg.twist)

    def fused_odom_cb(msg: Odometry) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        with lock:
            res = core.on_fused_odom([pos.x, pos.y, pos.z], [ori.x, ori.y, ori.z, ori.w])
        if res is None:
            rospy.logwarn_throttle(5.0, "SUPER adapter: fused odom pose rejected (non-finite or out of bounds)")
            return
        publish_odom(msg.header.stamp, res[0], res[1], msg.twist)

    def lio_stats_cb(msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except (TypeError, ValueError):
            rospy.logwarn_throttle(5.0, "SUPER adapter: invalid LIO stats JSON on %s", lio_stats_topic)
            return
        if not isinstance(payload, dict):
            return
        degraded = bool(payload.get("lio_degraded", False))
        with lock:
            changed = degraded != core.lio_degraded
            core.set_lio_degraded(degraded)
        if not changed:
            return
        if degraded:
            rospy.logwarn("SUPER adapter: LIO degraded, stopping cloud/transform updates")
        else:
            rospy.loginfo("SUPER adapter: LIO recovered, resuming cloud/transform updates")

    fields_xyz = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]

    def cloud_cb(msg: PointCloud2) -> None:
        with lock:
            degraded = core.lio_degraded
        if degraded:
            rospy.logwarn_throttle(
                5.0,
                "SUPER adapter: LIO degraded, skip publishing %s to %s",
                cloud_in_topic,
                cloud_out_topic,
            )
            return
        count = int(msg.width) * int(msg.height)
        if count <= 0 or msg.point_step < 12 or not msg.data:
            return
        offsets = {}
        for f in msg.fields:
            if f.name in ("x", "y", "z") and f.datatype == _FIELD_FLOAT32:
                offsets[f.name] = int(f.offset)
        if len(offsets) < 3:
            return
        dtype = np.dtype(
            {
                "names": ["x", "y", "z"],
                "formats": ["<f4", "<f4", "<f4"],
                "offsets": [offsets["x"], offsets["y"], offsets["z"]],
                "itemsize": int(msg.point_step),
            }
        )
        arr = np.frombuffer(msg.data, dtype=dtype, count=count)
        xyz = np.empty((count, 3), dtype=np.float32)
        xyz[:, 0] = arr["x"]
        xyz[:, 1] = arr["y"]
        xyz[:, 2] = arr["z"]
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        if len(xyz) == 0:
            return
        with lock:
            xyz_map = core.transform_cloud(xyz)
        out = PointCloud2()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = map_frame
        out.height = 1
        out.width = len(xyz_map)
        out.fields = fields_xyz
        out.is_bigendian = False
        out.point_step = 12
        out.row_step = 12 * len(xyz_map)
        out.is_dense = True
        out.data = np.ascontiguousarray(xyz_map, dtype=np.float32).tobytes()
        cloud_pub.publish(out)

    rospy.Subscriber(raw_odom_topic, Odometry, raw_odom_cb, queue_size=20, tcp_nodelay=True)
    if gnss_fusion:
        rospy.Subscriber(fused_odom_topic, Odometry, fused_odom_cb, queue_size=20, tcp_nodelay=True)
    rospy.Subscriber(lio_stats_topic, String, lio_stats_cb, queue_size=10, tcp_nodelay=True)
    rospy.Subscriber(cloud_in_topic, PointCloud2, cloud_cb, queue_size=4, buff_size=2**23, tcp_nodelay=True)
    rospy.loginfo(
        "SUPER adapter ready: gnss_fusion=%s, lio_stats=%s, out=(%s, %s) in %s",
        gnss_fusion,
        lio_stats_topic,
        cloud_out_topic,
        odom_out_topic,
        map_frame,
    )
    rospy.spin()


if __name__ == "__main__":
    _run_ros_node()
