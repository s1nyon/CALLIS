#!/usr/bin/env python3
"""ROS 1 node wrapping LioGnssPoseGraph for online drift-free 3D mapping."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import sys
import threading

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix, PointCloud2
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
    rot_z,
    rpy_to_rot,
)
from submap_loop_closure import LoopClosureConfig, SubmapLoopDetector  # noqa: E402


def _pointcloud2_to_xyz_fast(msg: PointCloud2) -> np.ndarray:
    """Zero-copy NumPy extraction of finite (N, 3) float64 XYZ from PointCloud2."""
    n_pts = int(msg.width) * int(msg.height)
    if n_pts <= 0 or msg.point_step <= 0 or not msg.data:
        return np.empty((0, 3), dtype=np.float64)
    offsets = {}
    for field in msg.fields:
        if field.name in ("x", "y", "z") and field.datatype == 7:  # FLOAT32
            offsets[field.name] = int(field.offset)
    if len(offsets) != 3:
        return np.empty((0, 3), dtype=np.float64)
    endian = ">" if msg.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [endian + "f4", endian + "f4", endian + "f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": int(msg.point_step),
        }
    )
    arr = np.frombuffer(msg.data, dtype=dtype, count=n_pts)
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64, copy=False)
    finite = np.all(np.isfinite(xyz), axis=1)
    return xyz[finite]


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
        self.enable_loop_closure = bool(rospy.get_param("~enable_loop_closure", True))
        self.cloud_topic = rospy.get_param("~cloud_topic", "/cloud_registered")

        t_base_lidar = _load_t_base_lidar(self.sensor_frames, self.lidar_install)
        self.graph = LioGnssPoseGraph(
            t_base_lidar=t_base_lidar,
            map_frame=self.map_frame,
            keyframe_dist_m=keyframe_dist_m,
            synthetic_noise=SyntheticGnssNoiseConfig(enabled=synthetic_noise),
        )
        self.loop_detector = (
            SubmapLoopDetector(
                LoopClosureConfig(
                    search_radius_xy_m=10.0,
                    min_inlier_ratio=0.45,
                    max_inlier_rmse_m=0.35,
                    max_corr_xy_m=2.5,
                    max_corr_z_m=1.5,
                    max_corr_yaw_deg=15.0,
                )
            )
            if self.enable_loop_closure
            else None
        )
        self._cloud_lock = threading.Lock()
        self._latest_cloud_msg = None
        self._latest_cloud_stamp_ns = 0
        self._last_lc_kf_id = -1
        self._lc_stop = threading.Event()
        self._lc_queue: "queue.Queue" = queue.Queue(maxsize=4)
        self._lc_thread = None
        self.lock = threading.Lock()
        self._anchor_logged = False
        self._align_logged = False
        self._last_degraded_state = False
        self._last_healthy_t_map_cam = np.eye(4, dtype=np.float64)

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
        self.cloud_sub = (
            rospy.Subscriber(
                self.cloud_topic, PointCloud2, self.cloud_callback, queue_size=2, tcp_nodelay=True
            )
            if self.enable_loop_closure
            else None
        )
        if self.loop_detector is not None:
            self._lc_thread = threading.Thread(
                target=self._loop_closure_worker, name="lio_gnss_loop_worker", daemon=True
            )
            self._lc_thread.start()
        self.stats_timer = rospy.Timer(rospy.Duration(1.0), self.publish_stats)
        rospy.on_shutdown(self.on_shutdown)

        rospy.loginfo(
            "LIO-GNSS fusion ready: lio=%s, gnss=%s, map_frame=%s, synthetic_noise=%s, loop_closure=%s",
            self.lio_topic,
            self.gnss_topic,
            self.map_frame,
            synthetic_noise,
            self.enable_loop_closure,
        )

    def cloud_callback(self, msg: PointCloud2) -> None:
        if not self.enable_loop_closure:
            return
        stamp_ns = msg.header.stamp.to_nsec() if msg.header.stamp.to_nsec() > 0 else rospy.Time.now().to_nsec()
        # O(1) cache only; actual NumPy decoding happens lazily in the background
        # loop-closure worker strictly on new keyframes so odom never stalls.
        with self._cloud_lock:
            self._latest_cloud_msg = msg
            self._latest_cloud_stamp_ns = int(stamp_ns)

    def _loop_closure_worker(self) -> None:
        while not self._lc_stop.is_set() and not rospy.is_shutdown():
            try:
                job = self._lc_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if job is None:
                break
            kf_id, stamp_ns, p_map, q_map, t_lio, cloud_msg, poses_dict = job
            try:
                pts_cam = _pointcloud2_to_xyz_fast(cloud_msg)
                if pts_cam.shape[0] < 30:
                    continue
                r_map = quat_xyzw_to_rot(q_map)
                yaw_map = float(np.arctan2(r_map[1, 0], r_map[0, 0]))
                t_map_lidar = make_se3(r_map, p_map)
                t_map_cam = t_map_lidar @ invert_se3(t_lio)
                pts_map = pts_cam @ t_map_cam[:3, :3].T + t_map_cam[:3, 3]
                pts_local = (pts_map - p_map) @ rot_z(-yaw_map).T
                self.loop_detector.add_keyframe_scan(kf_id, stamp_ns, pts_local, p_map, q_map)
                if kf_id - self._last_lc_kf_id < 5:
                    continue
                lc = self.loop_detector.detect_loop(kf_id, poses_dict)
                if lc is not None and lc.accepted:
                    with self.lock:
                        added = self.graph.add_loop_closure(
                            lc.kf_i, lc.kf_j, lc.rel_dp_in_i_frame, lc.rel_dyaw_rad
                        )
                    if added:
                        self._last_lc_kf_id = kf_id
                        rospy.loginfo(
                            "LIO-GNSS accepted 4-DoF loop closure kf %d <-> %d (fitness=%.2f, rmse=%.3fm)",
                            lc.kf_i, lc.kf_j, lc.fitness, lc.rmse_m,
                        )
            except Exception as exc:
                rospy.logwarn_throttle(5.0, "Async loop-closure worker error: %s", exc)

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
                sigma_z = max(0.75, float(np.sqrt(msg.position_covariance[8])))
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
            prev_kf_count = len(self.graph.keyframes)
            p_map, q_map, optimized = self.graph.add_lio_odom(stamp_ns, p_lio, q_lio)
            if self.graph.aligned and not was_aligned and not self._align_logged:
                self._align_logged = True
                rospy.loginfo(
                    "GNSS-LIO initial alignment converged: yaw=%.2f deg, rmse=%.3f m (n=%d)",
                    np.degrees(self.graph.alignment_yaw_rad),
                    self.graph.alignment_rmse_m,
                    sum(1 for kf in self.graph.keyframes if kf.gnss_enu is not None),
                )
            lc_job = None
            if (
                self.loop_detector is not None
                and self.graph.aligned
                and len(self.graph.keyframes) > prev_kf_count
            ):
                with self._cloud_lock:
                    cloud_msg = self._latest_cloud_msg
                    cloud_stamp_ns = self._latest_cloud_stamp_ns
                if cloud_msg is not None and abs(int(stamp_ns) - cloud_stamp_ns) <= 350_000_000:
                    kf = self.graph.keyframes[-1]
                    poses_dict = {
                        item.kf_id: (item.p_map.copy(), item.q_map.copy())
                        for item in self.graph.keyframes
                    }
                    lc_job = (
                        kf.kf_id,
                        kf.stamp_ns,
                        kf.p_map.copy(),
                        kf.q_map.copy(),
                        kf.t_lio.copy(),
                        cloud_msg,
                        poses_dict,
                    )
            kf_payload = self.graph.keyframe_poses_payload() if optimized else None
            lio_degraded = bool(self.graph.lio_degraded)
            degraded_changed = lio_degraded != self._last_degraded_state
            self._last_degraded_state = lio_degraded
            immediate_stats = self.graph.stats_dict() if degraded_changed else None

        if immediate_stats is not None:
            self.stats_pub.publish(String(data=json.dumps(immediate_stats, separators=(",", ":"))))
            if lio_degraded:
                rospy.logerr(
                    "LIO-GNSS front-end degraded (%s); publishing immediate failover stats",
                    immediate_stats.get("lio_degraded_reason"),
                )
            else:
                rospy.loginfo("LIO-GNSS front-end recovered from degradation")

        if lc_job is not None:
            try:
                self._lc_queue.put_nowait(lc_job)
            except queue.Full:
                try:
                    self._lc_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._lc_queue.put_nowait(lc_job)
                except queue.Full:
                    pass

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

        # Broadcast callis_map -> camera_init TF for RViz & downstream adapters.
        # Freeze T_map_cam during LIO degradation so an exploded raw LIO pose never
        # yanks camera_init-framed displays or transforms.
        if not lio_degraded:
            t_map_lidar = make_se3(quat_xyzw_to_rot(q_map), p_map)
            t_cam_lidar = make_se3(quat_xyzw_to_rot(q_lio), p_lio)
            self._last_healthy_t_map_cam = t_map_lidar @ invert_se3(t_cam_lidar)
        t_map_cam = self._last_healthy_t_map_cam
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
        self._lc_stop.set()
        try:
            self._lc_queue.put_nowait(None)
        except queue.Full:
            pass
        with self.lock:
            payload = self.graph.stats_dict()
        rospy.loginfo("LIO-GNSS fusion shutdown stats: %s", json.dumps(payload, sort_keys=True))


def main() -> None:
    rospy.init_node("callis_lio_gnss_fusion", anonymous=False)
    LioGnssFusionNode()
    rospy.spin()


if __name__ == "__main__":
    main()
