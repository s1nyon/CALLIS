#!/usr/bin/env python3
"""ROS 1 node wrapping LioGnssPoseGraph for online drift-free 3D mapping."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import String

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from gnss_fusion_core import (  # noqa: E402
    LioGnssPoseGraph,
    SyntheticGnssNoiseConfig,
    invert_se3,
    make_se3,
    quat_xyzw_to_rot,
    rot_to_quat_xyzw,
    rpy_to_rot,
)


def _load_t_base_lidar(sensor_frames_path: str, lidar_install: str) -> np.ndarray:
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


class LioGnssFusionNode:
    def __init__(self) -> None:
        self.lio_topic = rospy.get_param("~lio_topic", "/Odometry")
        self.gnss_topic = rospy.get_param("~gnss_topic", "/mavros/global_position/raw/fix")
        self.map_frame = rospy.get_param("~map_frame", "callis_map")
        self.lidar_frame = rospy.get_param("~lidar_frame", "uav/lidar_link")
        self.lidar_install = rospy.get_param("~lidar_install", "upright_tilted")
        self.sensor_frames = rospy.get_param("~sensor_frames", "")
        keyframe_dist_m = float(rospy.get_param("~keyframe_dist_m", 1.8))
        synthetic_noise = bool(rospy.get_param("~synthetic_noise", False))

        t_base_lidar = _load_t_base_lidar(self.sensor_frames, self.lidar_install)
        self.graph = LioGnssPoseGraph(
            t_base_lidar=t_base_lidar,
            map_frame=self.map_frame,
            keyframe_dist_m=keyframe_dist_m,
            synthetic_noise=SyntheticGnssNoiseConfig(enabled=synthetic_noise),
        )
        self.lock = threading.Lock()
        self._anchor_logged = False
        self._align_logged = False

        self.odom_pub = rospy.Publisher("/callis/lio_gnss/odometry", Odometry, queue_size=20)
        self.keyframes_pub = rospy.Publisher(
            "/callis/lio_gnss/keyframe_poses", String, queue_size=4, latch=True
        )
        self.stats_pub = rospy.Publisher("/callis/lio_gnss/stats", String, queue_size=4, latch=True)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

        self.gnss_sub = rospy.Subscriber(
            self.gnss_topic, NavSatFix, self.gnss_callback, queue_size=50, tcp_nodelay=True
        )
        self.lio_sub = rospy.Subscriber(
            self.lio_topic, Odometry, self.lio_callback, queue_size=50, tcp_nodelay=True
        )
        self.stats_timer = rospy.Timer(rospy.Duration(1.0), self.publish_stats)
        rospy.on_shutdown(self.on_shutdown)

        rospy.loginfo(
            "LIO-GNSS fusion ready: lio=%s, gnss=%s, map_frame=%s, synthetic_noise=%s",
            self.lio_topic,
            self.gnss_topic,
            self.map_frame,
            synthetic_noise,
        )

    def gnss_callback(self, msg: NavSatFix) -> None:
        if msg.status.status < 0:
            return
        stamp_ns = msg.header.stamp.to_nsec() if msg.header.stamp.to_nsec() > 0 else rospy.Time.now().to_nsec()
        sigma_xy = None
        sigma_z = None
        if msg.position_covariance_type > 0:
            if msg.position_covariance[0] > 0.0 and msg.position_covariance[4] > 0.0:
                sigma_xy = max(0.25, float(np.sqrt(0.5 * (msg.position_covariance[0] + msg.position_covariance[4]))))
            if msg.position_covariance[8] > 0.0:
                sigma_z = max(0.35, float(np.sqrt(msg.position_covariance[8])))
        with self.lock:
            self.graph.add_gnss_lla(
                stamp_ns,
                float(msg.latitude),
                float(msg.longitude),
                float(msg.altitude),
                sigma_xy_m=sigma_xy,
                sigma_z_m=sigma_z,
            )
            if self.graph.anchor_lla is not None and not self._anchor_logged:
                self._anchor_logged = True
                rospy.loginfo(
                    "GNSS local ENU anchor locked at %s",
                    self.graph.anchor_lla,
                )

    def lio_callback(self, msg: Odometry) -> None:
        stamp = msg.header.stamp
        stamp_ns = stamp.to_nsec() if stamp.to_nsec() > 0 else rospy.Time.now().to_nsec()
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        p_lio = np.array([pos.x, pos.y, pos.z], dtype=np.float64)
        q_lio = np.array([ori.x, ori.y, ori.z, ori.w], dtype=np.float64)

        with self.lock:
            was_aligned = self.graph.aligned
            p_map, q_map, optimized = self.graph.add_lio_odom(stamp_ns, p_lio, q_lio)
            if self.graph.aligned and not was_aligned and not self._align_logged:
                self._align_logged = True
                rospy.loginfo(
                    "GNSS-LIO initial alignment converged: yaw=%.2f deg, rmse=%.3f m (n=%d)",
                    np.degrees(self.graph.alignment_yaw_rad),
                    self.graph.alignment_rmse_m,
                    sum(1 for kf in self.graph.keyframes if kf.gnss_enu is not None),
                )
            kf_payload = self.graph.keyframe_poses_payload() if optimized else None

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.map_frame
        odom.child_frame_id = self.lidar_frame
        odom.pose.pose.position.x = float(p_map[0])
        odom.pose.pose.position.y = float(p_map[1])
        odom.pose.pose.position.z = float(p_map[2])
        odom.pose.pose.orientation.x = float(q_map[0])
        odom.pose.pose.orientation.y = float(q_map[1])
        odom.pose.pose.orientation.z = float(q_map[2])
        odom.pose.pose.orientation.w = float(q_map[3])
        odom.twist = msg.twist
        self.odom_pub.publish(odom)

        # Broadcast callis_map -> camera_init TF for RViz & downstream adapters
        t_map_lidar = make_se3(quat_xyzw_to_rot(q_map), p_map)
        t_cam_lidar = make_se3(quat_xyzw_to_rot(q_lio), p_lio)
        t_map_cam = t_map_lidar @ invert_se3(t_cam_lidar)
        q_mc = rot_to_quat_xyzw(t_map_cam[:3, :3])
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = self.map_frame
        tf_msg.child_frame_id = msg.header.frame_id or "camera_init"
        tf_msg.transform.translation.x = float(t_map_cam[0, 3])
        tf_msg.transform.translation.y = float(t_map_cam[1, 3])
        tf_msg.transform.translation.z = float(t_map_cam[2, 3])
        tf_msg.transform.rotation.x = float(q_mc[0])
        tf_msg.transform.rotation.y = float(q_mc[1])
        tf_msg.transform.rotation.z = float(q_mc[2])
        tf_msg.transform.rotation.w = float(q_mc[3])
        self.tf_broadcaster.sendTransform(tf_msg)

        if kf_payload is not None:
            self.keyframes_pub.publish(String(data=json.dumps(kf_payload, separators=(",", ":"))))

    def publish_stats(self, _event) -> None:
        with self.lock:
            payload = self.graph.stats_dict()
        self.stats_pub.publish(String(data=json.dumps(payload, separators=(",", ":"))))

    def on_shutdown(self) -> None:
        with self.lock:
            payload = self.graph.stats_dict()
        rospy.loginfo("LIO-GNSS fusion shutdown stats: %s", json.dumps(payload, sort_keys=True))


def main() -> None:
    rospy.init_node("callis_lio_gnss_fusion", anonymous=False)
    LioGnssFusionNode()
    rospy.spin()


if __name__ == "__main__":
    main()
