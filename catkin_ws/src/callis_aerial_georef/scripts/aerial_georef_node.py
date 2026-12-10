#!/usr/bin/env python3
"""Callis v2.0 Stage H1 Real-Time UAV Aerial Georeferencing ROS Node.

Supports switching between all three Stage H1 candidate schemes via `~scheme`:
  - scheme_a: Tightly-coupled GNSS/RTK + IMU 15-state ESKF (POS / Direct Georef)
  - scheme_b: Scheme A POS + strictly-gated local sliding-window point-to-plane refinement
  - scheme_c: 6-DoF fixed-lag factor graph smoother with Huber robust GNSS kernels

Subscribes (NO ground truth, NO FAST-LIO):
  - /uav/payload/imu       (sensor_msgs/Imu, 200-250 Hz)
  - /uav/gnss/enu_pose     (geometry_msgs/PoseWithCovarianceStamped, >1 Hz)
  - /uav/gnss/velocity     (geometry_msgs/TwistWithCovarianceStamped, >1 Hz)
  - /uav/gnss/heading      (geometry_msgs/QuaternionStamped, >1 Hz)
  - /uav/gnss/rtk_fix      (sensor_msgs/NavSatFix, >1 Hz)
  - /uav/lidar/points      (sensor_msgs/PointCloud2, 10 Hz)

Publishes (>= 10 Hz):
  - /uav/aerial_georef/odom         (nav_msgs/Odometry)
  - /uav/aerial_georef/pose         (geometry_msgs/PoseStamped)
  - /uav/aerial_georef/cloud_world  (sensor_msgs/PointCloud2)
  - /uav/aerial_georef/diagnostics  (std_msgs/String, JSON)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Optional

import numpy as np
import rospy
from geometry_msgs.msg import (
    PoseStamped,
    PoseWithCovarianceStamped,
    QuaternionStamped,
    TwistWithCovarianceStamped,
)
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, NavSatFix, PointCloud2, PointField
from std_msgs.msg import Header, String

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from callis_aerial_georef.georef_utils import (  # noqa: E402
    GeorefConfig,
    GnssMeasurement,
    ImuMeasurement,
    PoseEstimate,
    project_scan_to_world,
    quat_to_rot,
    rot_to_rpy,
    voxel_downsample,
    yaw_from_rot,
)
from callis_aerial_georef.scheme_a_eskf import SchemeAEskfEstimator  # noqa: E402
from callis_aerial_georef.scheme_b_pos_refinement import SchemeBPosRefinementEstimator  # noqa: E402
from callis_aerial_georef.scheme_c_factor_graph import SchemeCFactorGraphEstimator  # noqa: E402


def _unpack_xyz(msg: PointCloud2) -> np.ndarray:
    fields = {f.name: f for f in msg.fields}
    n_pts = int(msg.width) * int(msg.height)
    if n_pts == 0 or "x" not in fields:
        return np.zeros((0, 3), dtype=np.float64)
    step = int(msg.point_step)
    dt = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": ["<f4", "<f4", "<f4"],
            "offsets": [fields["x"].offset, fields["y"].offset, fields["z"].offset],
            "itemsize": step,
        }
    )
    arr = np.frombuffer(memoryview(msg.data), dtype=dt, count=n_pts)
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64)
    return xyz[np.all(np.isfinite(xyz), axis=1)]


def _pack_xyz_holo_rgb_cloud(xyz: np.ndarray, stamp: rospy.Time, frame_id: str) -> PointCloud2:
    """Pack XYZ + sleek holographic RGB8 elevation gradient (deep midnight-blue ground -> cyan -> emerald -> gold)."""
    n = int(xyz.shape[0])
    msg = PointCloud2()
    msg.header = Header(stamp=stamp, frame_id=frame_id)
    msg.height = 1
    msg.width = n
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = 16 * n
    msg.is_dense = True
    if n == 0:
        msg.data = b""
        return msg

    z = xyz[:, 2].astype(np.float32)
    # Piecewise holographic LUT: dim deep-blue ground so buildings/trees/towers pop sharply!
    z_stops = np.array([-1.0, 0.4, 2.5, 6.0, 12.0, 24.0, 40.0], dtype=np.float32)
    r_stops = np.array([14.0, 18.0, 24.0, 40.0, 245.0, 255.0, 255.0], dtype=np.float32)
    g_stops = np.array([34.0, 52.0, 185.0, 235.0, 195.0, 230.0, 248.0], dtype=np.float32)
    b_stops = np.array([72.0, 105.0, 235.0, 170.0, 65.0, 130.0, 210.0], dtype=np.float32)

    r = np.clip(np.interp(z, z_stops, r_stops), 0, 255).astype(np.uint32)
    g = np.clip(np.interp(z, z_stops, g_stops), 0, 255).astype(np.uint32)
    b = np.clip(np.interp(z, z_stops, b_stops), 0, 255).astype(np.uint32)
    rgb_u32 = (r << np.uint32(16)) | (g << np.uint32(8)) | b

    buf = np.empty((n, 4), dtype=np.float32)
    buf[:, 0:3] = xyz.astype(np.float32)
    buf[:, 3] = rgb_u32.view(np.float32)
    msg.data = np.ascontiguousarray(buf).tobytes()
    return msg


class AerialGeorefNode:
    def __init__(self) -> None:
        self.scheme = str(rospy.get_param("~scheme", "scheme_a")).strip().lower()
        self.map_frame = str(rospy.get_param("~map_frame", "callis_map"))
        self.base_frame = str(rospy.get_param("~base_frame", "uav/base_link"))
        self.publish_cloud = bool(rospy.get_param("~publish_cloud", True))
        self.cloud_voxel_m = float(rospy.get_param("~cloud_voxel_m", 0.15))
        self.cloud_max_range_m = float(rospy.get_param("~cloud_max_range_m", 135.0))
        self.cloud_max_tilt_deg = float(rospy.get_param("~cloud_max_tilt_deg", 7.5))
        self.cloud_min_alt_m = float(rospy.get_param("~cloud_min_alt_m", 90.0))

        default_sf = Path(__file__).resolve().parents[2] / "callis_sim" / "config" / "sensor_frames_high_alt.json"
        sensor_frames_path = Path(rospy.get_param("~sensor_frames", str(default_sf)))
        self.cfg = GeorefConfig.from_sensor_frames(sensor_frames_path)
        self.cfg.gyro_noise_std = float(rospy.get_param("~gyro_noise_std", self.cfg.gyro_noise_std))
        self.cfg.accel_noise_std = float(rospy.get_param("~accel_noise_std", self.cfg.accel_noise_std))
        self.cfg.use_imu_attitude_prior = bool(
            rospy.get_param("~use_imu_attitude_prior", self.cfg.use_imu_attitude_prior)
        )
        self.cfg.fg_window_size = int(rospy.get_param("~fg_window_size", self.cfg.fg_window_size))

        if self.scheme == "scheme_a":
            self.estimator = SchemeAEskfEstimator(self.cfg)
        elif self.scheme == "scheme_b":
            self.estimator = SchemeBPosRefinementEstimator(self.cfg)
        elif self.scheme == "scheme_c":
            self.estimator = SchemeCFactorGraphEstimator(self.cfg)
        else:
            raise ValueError(f"Unsupported scheme {self.scheme!r}; choose scheme_a, scheme_b, or scheme_c")

        self._lock = threading.Lock()
        self._latest_vel: Optional[np.ndarray] = None
        self._latest_vel_std: Optional[np.ndarray] = None
        self._latest_heading_rad: Optional[float] = None
        self._latest_fix_status: int = 2
        self._scan_count = 0
        self._total_scan_ms = 0.0

        self.pub_odom = rospy.Publisher("/uav/aerial_georef/odom", Odometry, queue_size=20)
        self.pub_pose = rospy.Publisher("/uav/aerial_georef/pose", PoseStamped, queue_size=20)
        self.pub_cloud = rospy.Publisher("/uav/aerial_georef/cloud_world", PointCloud2, queue_size=5)
        self.pub_diag = rospy.Publisher("/uav/aerial_georef/diagnostics", String, queue_size=10)

        self.sub_imu = rospy.Subscriber("/uav/payload/imu", Imu, self._on_imu, queue_size=100)
        self.sub_vel = rospy.Subscriber("/uav/gnss/velocity", TwistWithCovarianceStamped, self._on_vel, queue_size=20)
        self.sub_hdg = rospy.Subscriber("/uav/gnss/heading", QuaternionStamped, self._on_hdg, queue_size=20)
        self.sub_fix = rospy.Subscriber("/uav/gnss/rtk_fix", NavSatFix, self._on_fix, queue_size=20)
        self.sub_enu = rospy.Subscriber("/uav/gnss/enu_pose", PoseWithCovarianceStamped, self._on_gnss_enu, queue_size=20)
        self.sub_lidar = rospy.Subscriber("/uav/lidar/points", PointCloud2, self._on_lidar, queue_size=10)

        rospy.loginfo("aerial_georef_node started with scheme=%s map_frame=%s", self.scheme, self.map_frame)

    def _on_imu(self, msg: Imu) -> None:
        t = msg.header.stamp.to_sec()
        if t <= 0.0:
            return
        q = np.array([msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w], dtype=np.float64)
        quat = q if np.linalg.norm(q) > 0.5 else None
        imu = ImuMeasurement(
            stamp_s=t,
            ang_vel=np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], dtype=np.float64),
            lin_acc=np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z], dtype=np.float64),
            quat_xyzw=quat,
        )
        with self._lock:
            self.estimator.predict_imu(imu)

    def _on_vel(self, msg: TwistWithCovarianceStamped) -> None:
        v = np.array([msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z], dtype=np.float64)
        cov = np.asarray(msg.twist.covariance, dtype=np.float64).reshape(6, 6)
        std = np.sqrt(np.maximum(np.diag(cov)[0:3], 1e-4))
        with self._lock:
            self._latest_vel = v
            self._latest_vel_std = std

    def _on_hdg(self, msg: QuaternionStamped) -> None:
        q = np.array([msg.quaternion.x, msg.quaternion.y, msg.quaternion.z, msg.quaternion.w], dtype=np.float64)
        yaw = yaw_from_rot(quat_to_rot(q))
        with self._lock:
            self._latest_heading_rad = yaw

    def _on_fix(self, msg: NavSatFix) -> None:
        with self._lock:
            self._latest_fix_status = int(msg.status.status)

    def _on_gnss_enu(self, msg: PoseWithCovarianceStamped) -> None:
        t = msg.header.stamp.to_sec()
        p = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z], dtype=np.float64)
        cov = np.asarray(msg.pose.covariance, dtype=np.float64).reshape(6, 6)
        pos_std = np.sqrt(np.maximum(np.diag(cov)[0:3], 1e-4))
        with self._lock:
            gnss = GnssMeasurement(
                stamp_s=t,
                pos_enu=p,
                pos_std=pos_std,
                vel_enu=self._latest_vel,
                vel_std=self._latest_vel_std,
                heading_rad=self._latest_heading_rad,
                fix_status=self._latest_fix_status,
            )
            pose = self.estimator.update_gnss(gnss)
        if pose is not None:
            self._publish_pose(pose, msg.header.stamp)

    def _on_lidar(self, msg: PointCloud2) -> None:
        t0 = time.perf_counter()
        pts = _unpack_xyz(msg)
        with self._lock:
            pose = self.estimator.current_pose()
            if pose.stamp_s < 0.0:
                return
            roll, pitch, _ = rot_to_rpy(pose.rot_eb)
            if (
                pose.pos_enu[2] < self.cloud_min_alt_m
                or abs(math.degrees(roll)) > self.cloud_max_tilt_deg
                or abs(math.degrees(pitch)) > self.cloud_max_tilt_deg
            ):
                world_pts = np.zeros((0, 3), dtype=np.float64)
            elif isinstance(self.estimator, SchemeBPosRefinementEstimator):
                pose, world_pts = self.estimator.refine_and_project_scan(pts, prior_pose=pose)
            else:
                world_pts = project_scan_to_world(
                    pts, pose, self.cfg, min_range_m=5.0, max_range_m=self.cloud_max_range_m
                )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._scan_count += 1
        self._total_scan_ms += dt_ms

        self._publish_pose(pose, msg.header.stamp)
        if self.publish_cloud and world_pts.shape[0] > 0:
            if self.cloud_voxel_m > 0.0:
                world_pts = voxel_downsample(world_pts, self.cloud_voxel_m)
            self.pub_cloud.publish(_pack_xyz_holo_rgb_cloud(world_pts, msg.header.stamp, self.map_frame))

        if self._scan_count % 10 == 0:
            diag = {
                "scheme": self.scheme,
                "scans": self._scan_count,
                "mean_scan_ms": round(self._total_scan_ms / max(1, self._scan_count), 3),
                "refinement_applied": pose.refinement_applied,
                "gnss_rejected": pose.gnss_rejected,
            }
            self.pub_diag.publish(String(data=json.dumps(diag)))

    def _publish_pose(self, pose: PoseEstimate, stamp: rospy.Time) -> None:
        q = pose.quat_xyzw
        ps = PoseStamped()
        ps.header = Header(stamp=stamp, frame_id=self.map_frame)
        ps.pose.position.x = float(pose.pos_enu[0])
        ps.pose.position.y = float(pose.pos_enu[1])
        ps.pose.position.z = float(pose.pos_enu[2])
        ps.pose.orientation.x = float(q[0])
        ps.pose.orientation.y = float(q[1])
        ps.pose.orientation.z = float(q[2])
        ps.pose.orientation.w = float(q[3])
        self.pub_pose.publish(ps)

        odom = Odometry()
        odom.header = ps.header
        odom.child_frame_id = self.base_frame
        odom.pose.pose = ps.pose
        odom.twist.twist.linear.x = float(pose.vel_enu[0])
        odom.twist.twist.linear.y = float(pose.vel_enu[1])
        odom.twist.twist.linear.z = float(pose.vel_enu[2])
        self.pub_odom.publish(odom)


def main() -> int:
    rospy.init_node("aerial_georef_node", anonymous=False)
    AerialGeorefNode()
    rospy.spin()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
