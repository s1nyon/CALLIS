#!/usr/bin/env python3
"""Real-time incremental 3-D semantic fusion for the Callis live demo.

The core :class:`LiveSemanticMapEngine` is ROS-free and host-testable.
``main()`` imports ``rospy``/``sensor_msgs`` lazily and wires the engine to
FAST-LIO, the online RGB segmentation and odometry.

Geometry and semantics stay in the truth-free FAST-LIO ``camera_init`` frame.
``/Odometry`` supplies ``T_camera_init_lidar``.  ``T_lidar_camera`` is loaded
from ``sensor_frames.json`` with exactly the offline fusion convention::

    T_base_camera = T_base_rgb_camera_link @ T_rgb_camera_link_optical
    T_lidar_camera = inv(T_base_lidar) @ T_base_camera

The RGB mounting uses ``rpy`` (roll, pitch, yaw); the optical transform uses
``optical_quaternion_xyzw``.

``camera_init`` is the FAST-LIO init frame, which inherits the tilted
``upright_tilted`` MID-360 mount (20 deg nose-down).  To show the map level, the
node broadcasts a latched static ``callis_map -> camera_init`` TF built from
``T_base_lidar``; all live topics keep publishing in ``camera_init`` so RViz
rotates the whole session at once with no point-copy overhead::

    p_map = R_base_lidar @ p_camera_init + t_base_lidar
"""
from __future__ import annotations

import argparse
import bisect
from collections import OrderedDict, deque
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
_SCRIPT_DIR = Path(__file__).resolve().parent
_PACKAGE_ROOT = _SCRIPT_DIR.parent
_PACKAGE_SRC = _PACKAGE_ROOT / "src"
_CALLIS_CORE_SRC = _PACKAGE_ROOT.parent / "callis_core" / "src"
for _p in (_SCRIPT_DIR, _PACKAGE_SRC, _CALLIS_CORE_SRC):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import holo_tile_streamer
import holo_viz_palette
import semantic_fusion_utils as fusion_utils
import semantic_projection_filters as proj_filters
import ugv_coop_layer

from callis_semantic_fusion_3d.live_extrinsics import (
    _UGV_LABEL_PRIORITY,
    _installation,
    _quaternion_from_euler,
    _quaternion_from_matrix,
    _quaternion_matrix,
    _transform,
    check_motion_write_gate,
    check_scan_ground_sanity,
    compute_t_map_cam_synced,
    decimate_viz_cloud,
    decimate_viz_cloud_with_labels,
    default_class_config,
    default_sensor_frames,
    extract_ugv_band_points,
    filter_dynamic_agent_points,
    load_base_lidar_transform,
    load_sensor_frames,
    load_t_lidar_camera,
)
from callis_semantic_fusion_3d.live_map_engine import (
    LiveSemanticMapEngine,
    _SPATIAL_CHUNK_COALESCE,
    _pack_voxel_keys,
    build_spatial_buckets,
    build_voxel_index,
)
from callis_semantic_fusion_3d.live_ros_codecs import (
    FRAME_ID,
    _POINT_FIELD_DTYPES,
    _make_labeled_pointcloud2,
    _make_pointcloud2,
    image_to_mono8,
    pointcloud2_to_xyz,
)

TRAJECTORY_MIN_STEP_M = 0.15
CAMERA_INFO_QUEUE = 60
SEMANTIC_PAIR_QUEUE = 12
FUSION_BACKLOG = 8


class LiveSemanticFusionNode:
    """ROS bindings around :class:`LiveSemanticMapEngine`."""

    def __init__(self, engine, args, rospy, t_base_lidar=None):
        self.engine = engine
        self.args = args
        self.rospy = rospy
        self.lock = threading.RLock()
        self._raw_odom_lock = threading.RLock()
        self._raw_lio_diverged_reason = None
        self.first_odom = False
        self.first_cloud = False
        self.ready_written = False
        self.latest_pose = None
        self.latest_camera_info = None
        self.camera_infos = OrderedDict()
        self.semantic_pending = OrderedDict()
        self.fusion_queue = deque(maxlen=FUSION_BACKLOG)
        self.trajectory = []
        self.last_trajectory_xyz = None
        self.fusing = False
        self.tf_publisher = None
        self.t_base_lidar = None
        self.gnss_fusion = bool(getattr(args, "gnss_fusion", False))
        self.output_frame_id = (
            getattr(args, "map_frame", "callis_map") if self.gnss_fusion else FRAME_ID
        )

        # Opt-in low-bandwidth map exports; empty topics keep the legacy path.
        self.ugv_band_topic = str(
            getattr(args, "ugv_band_topic", "") or "").strip()
        self.viz_topic = str(getattr(args, "viz_topic", "") or "").strip()
        self.ugv_band_z_min = float(getattr(args, "ugv_band_z_min", -1.2))
        self.ugv_band_z_max = float(getattr(args, "ugv_band_z_max", 2.3))
        self.ugv_band_voxel_m = float(getattr(args, "ugv_band_voxel_m", 0.10))
        self.viz_max_points = int(getattr(args, "viz_max_points", 0))
        self.viz_tiled = bool(getattr(args, "viz_tiled", False))
        self.viz_tile_rate_hz = float(getattr(args, "viz_tile_rate_hz", 4.0))
        self.viz_tiles_per_tick = int(getattr(args, "viz_tiles_per_tick", 16))
        self._last_viz_connections = 0
        self._viz_tiles_sent = 0
        self.viz_style = str(getattr(args, "viz_style", "solid") or "solid").strip()
        self.viz_z_min = float(getattr(args, "viz_z_min", -0.5))
        self.viz_z_max = float(getattr(args, "viz_z_max", 12.0))
        self.viz_bead_spacing_m = float(getattr(args, "viz_bead_spacing_m", 4.0))
        self._optional_map_topics = bool(self.ugv_band_topic or self.viz_topic)

        # Decouple 20 Hz UAV pose/trajectory publishing from the slow map timer
        # so RViz keeps rendering silky-smooth motion, and optionally throttle
        # only the opt-in --viz-topic cloud.
        pose_rate_hz = float(getattr(args, "pose_rate_hz", 20.0))
        self._pose_min_interval_s = (
            1.0 / pose_rate_hz if pose_rate_hz > 0.0 else math.inf
        )
        self._last_pose_pub_mono_s = -math.inf
        self._last_traj_pub_mono_s = -math.inf
        self._viz_publish_interval_s = max(
            0.0, float(getattr(args, "viz_publish_interval_s", 0.0)))
        self._last_viz_pub_mono_s = -math.inf
        self._last_viz_points = None

        # GNSS-fusion keyframe submap state (inactive when --gnss-fusion is off)
        self.submap_store = None
        self._raw_lio_engine = None
        self._latest_t_map_cam = None
        self._latest_raw_lio = None
        self._latest_fused_odom = None
        self._optimized_kf_stamps = None
        self._optimized_kf_positions = None
        self._optimized_kf_quats = None
        self._last_reassemble_positions = None
        self._last_reassemble_wall_s = 0.0
        self._last_reassemble_duration_s = 0.0
        self._last_reassemble_chunk_count = 0
        self._submap_mutation_gen = 0
        self._last_reassemble_gen = 0
        self._reassemble_pending = False
        self._reassemble_in_progress = False
        self._reassemble_count = 0
        self._lio_degraded = False
        self._reassemble_event = threading.Event()
        self._reassemble_stop = threading.Event()
        self._reassemble_thread = None

        # Motion-stability write gate (suppresses scan writes during hard turns / steep tilts)
        self.max_write_angular_vel_rad_s = float(
            getattr(args, "max_write_angular_vel_rad_s", 0.0)
        )
        self.max_write_tilt_deg = float(
            getattr(args, "max_write_tilt_deg", 0.0)
        )
        self._motion_prev_stamp_ns = None
        self._motion_prev_quat = None
        self._motion_write_gated = False
        self._motion_gate_hold_until_ns = 0
        self._motion_gate_reason = ""
        self.motion_gated_scan_count = 0
        self._motion_r_base_lidar = (
            None
            if t_base_lidar is None
            else np.asarray(t_base_lidar, dtype=np.float64)[:3, :3].copy()
        )

        if self.gnss_fusion:
            import keyframe_submap_store as submap_mod

            # Main engine operates in level callis_map coordinates; tighten its Z guard,
            # while _raw_lio_engine stays in 20-deg tilted camera_init (wide Z bounds).
            self.engine.odom_z_min = -4.0
            self.engine.odom_z_max = 32.0

            if t_base_lidar is None:
                t_base_lidar = load_base_lidar_transform(
                    self.args.sensor_frames, self.args.lidar_install)
            self._motion_r_base_lidar = np.asarray(
                t_base_lidar, dtype=np.float64)[:3, :3].copy()
            self._latest_t_map_cam = np.asarray(
                t_base_lidar, dtype=np.float64).reshape(4, 4)
            self._raw_lio_engine = LiveSemanticMapEngine(
                voxel_m=engine.voxel_m,
                class_config=engine.class_config,
                t_lidar_camera=engine.t_lidar_camera,
                max_gap_ms=engine.max_gap_ns / 1e6,
                max_odoms=max(2400, engine.max_odoms),
                odom_guard_enabled=engine.odom_guard_enabled,
                odom_z_min=-80.0,
                odom_z_max=80.0,
                odom_max_step_m=engine.odom_max_step_m,
            )
            self.submap_store = submap_mod.KeyframeSubmapStore(
                voxel_m=engine.voxel_m,
                class_ids=engine.class_ids,
                t_lidar_camera=engine.t_lidar_camera,
                palette_256x3=engine._palette,
                camera_max_depth_m=engine.camera_max_depth_m,
                z_buffer_tolerance_m=engine.z_buffer_tolerance_m,
                min_depth_m=engine.min_depth_m,
                min_views=engine.min_views,
                min_confidence=engine.min_confidence,
                single_view_min_confidence=engine.single_view_min_confidence,
                keyframe_dist_m=float(getattr(args, "submap_keyframe_dist_m", 3.0)),
                zbuf_dilate_px=engine.zbuf_dilate_px,
                boundary_erode_px=engine.boundary_erode_px,
                weight_ref_range_m=engine.weight_ref_range_m,
                denoise_isolated=engine.denoise_isolated,
                height_prior=engine.height_prior,
                scan_min_range_m=engine.scan_min_range_m,
                scan_max_range_m=engine.scan_max_range_m,
                min_voxel_points=engine.min_voxel_points,
                filter_isolated_geometry=bool(
                    getattr(args, "filter_isolated_geometry", False)
                ),
                isolated_min_neighbors=int(
                    getattr(args, "isolated_min_neighbors", 3)
                ),
                isolated_coarse_scale=int(
                    getattr(args, "isolated_coarse_scale", 2)
                ),
                filter_underground_below_m=float(
                    getattr(args, "filter_underground_below_m", 0.0)
                ),
                smooth_semantic_passes=int(
                    getattr(args, "smooth_semantic_passes", 0)
                ),
            )

        from geometry_msgs.msg import Point, PoseStamped
        from nav_msgs.msg import Odometry, Path
        from sensor_msgs.msg import CameraInfo, Image, PointCloud2
        from std_msgs.msg import ColorRGBA, Empty, String
        from visualization_msgs.msg import Marker, MarkerArray

        self._Point = Point
        self._PoseStamped = PoseStamped
        self._Path = Path
        self._ColorRGBA = ColorRGBA
        self._String = String
        self._Marker = Marker
        self._MarkerArray = MarkerArray
        self.publishers = {
            "map": rospy.Publisher("/callis/live/semantic_map", PointCloud2,
                                   queue_size=1, latch=True),
            "trajectory": rospy.Publisher("/callis/live/trajectory", Path,
                                          queue_size=1, latch=True),
            "trajectory_beads": rospy.Publisher(
                "/callis/live/trajectory_beads", MarkerArray,
                queue_size=1, latch=True),
            "pose": rospy.Publisher("/callis/live/uav_pose", PoseStamped,
                                    queue_size=1),
            "stats": rospy.Publisher("/callis/live/stats", String, queue_size=1),
        }
        if self.ugv_band_topic:
            self.publishers["ugv_band"] = rospy.Publisher(
                self.ugv_band_topic, PointCloud2, queue_size=1, latch=True)
        if self.viz_topic:
            if self.viz_tiled:
                self.publishers["viz"] = rospy.Publisher(
                    self.viz_topic, PointCloud2, queue_size=64, latch=False)
            else:
                self.publishers["viz"] = rospy.Publisher(
                    self.viz_topic, PointCloud2, queue_size=1, latch=True)
        self.subscribers = [
            rospy.Subscriber("/cloud_registered", PointCloud2,
                             self.cloud_callback, queue_size=30,
                             tcp_nodelay=True),
            rospy.Subscriber("/Odometry", Odometry,
                             self.raw_lio_odom_callback if self.gnss_fusion else self.odom_callback,
                             queue_size=200, tcp_nodelay=True),
            rospy.Subscriber("/uav/rgb/camera_info", CameraInfo,
                             self.camera_info_callback, queue_size=10),
            rospy.Subscriber("/uav/semantic_segmentation/class_id", Image,
                             self.class_callback, queue_size=10,
                             tcp_nodelay=True),
            rospy.Subscriber("/uav/semantic_segmentation/confidence", Image,
                             self.confidence_callback, queue_size=10,
                             tcp_nodelay=True),
        ]
        self._dynamic_mask_topic = str(getattr(args, "mask_dynamic_pose_topic", "") or "").strip()
        self._dynamic_mask_radius_m = max(0.0, float(getattr(args, "mask_dynamic_radius_m", 1.15)))
        self._dynamic_mask_max_age_s = max(0.1, float(getattr(args, "mask_dynamic_max_age_s", 2.5)))
        self._dynamic_agent_xyz = None
        self._dynamic_agent_mono_s = -math.inf
        self.masked_dynamic_points = 0
        if self._dynamic_mask_topic and self._dynamic_mask_radius_m > 0.0:
            self.subscribers.append(
                rospy.Subscriber(
                    self._dynamic_mask_topic,
                    PoseStamped,
                    self.dynamic_agent_pose_callback,
                    queue_size=5,
                )
            )
        if self.gnss_fusion:
            self.subscribers.extend([
                rospy.Subscriber(
                    getattr(args, "gnss_odom_topic", "/callis/lio_gnss/odometry"),
                    Odometry,
                    self.odom_callback,
                    queue_size=200,
                    tcp_nodelay=True,
                ),
                rospy.Subscriber(
                    getattr(args, "gnss_keyframes_topic", "/callis/lio_gnss/keyframe_poses"),
                    String,
                    self.gnss_keyframes_callback,
                    queue_size=4,
                ),
                rospy.Subscriber(
                    getattr(args, "gnss_stats_topic", "/callis/lio_gnss/stats"),
                    String,
                    self.gnss_stats_callback,
                    queue_size=4,
                ),
            ])
        self.fusion_timer = rospy.Timer(
            rospy.Duration(1.0 / args.fusion_rate_hz), self.fusion_timer_callback)
        self.publish_timer = rospy.Timer(
            rospy.Duration(1.0 / args.publish_rate_hz), self.publish_timer_callback)
        self.viz_tile_timer = None
        if self.viz_topic and self.viz_tiled:
            self.subscribers.append(
                rospy.Subscriber(
                    f"{self.viz_topic}/sync_request",
                    Empty,
                    self.viz_sync_request_callback,
                    queue_size=4,
                )
            )

        # Optional air-ground cooperative mapping (UGV registered cloud + RGB seg)
        self.ugv_coop = bool(getattr(args, "ugv_coop", False))
        self.ugv_source_weight = float(getattr(args, "ugv_source_weight", 0.75))
        self.ugv_camera_max_depth_m = float(
            getattr(args, "ugv_camera_max_depth_m", 18.0)
        )
        self.source_viz_topic = str(
            getattr(args, "source_viz_topic", "") or ""
        ).strip()
        self.ugv_coop_store = None
        self.t_base_ugv_camera = None
        self._ugv_poses = []
        self._ugv_pose_stamps = []
        self._ugv_camera_infos = OrderedDict()
        self._ugv_latest_camera_info = None
        self._ugv_semantic_pending = OrderedDict()
        self._ugv_fusion_queue = deque(maxlen=FUSION_BACKLOG)
        self._ugv_scans_ingested = 0
        self._ugv_semantic_frames_fused = 0
        self._ugv_last_sem_pose = None
        self._ugv_sem_min_dist_m = 0.40
        self._ugv_sem_min_yaw_rad = 0.15
        self._ugv_uav_mask_radius_m = 0.85
        if self.ugv_coop:
            xyz_str = str(getattr(args, "ugv_camera_xyz", "0.34,0.0,0.34"))
            rpy_str = str(getattr(args, "ugv_camera_rpy", "0.0,0.08,0.0"))
            ugv_cam_xyz = [float(v) for v in xyz_str.split(",")]
            ugv_cam_rpy = [float(v) for v in rpy_str.split(",")]
            t_base_cam_link = _transform(ugv_cam_xyz, rpy=ugv_cam_rpy)
            t_cam_link_optical = _transform(
                [0.0, 0.0, 0.0], quaternion_xyzw=(-0.5, 0.5, -0.5, 0.5)
            )
            self.t_base_ugv_camera = t_base_cam_link @ t_cam_link_optical
            self.ugv_coop_store = ugv_coop_layer.UgvCoopVoxelStore(
                voxel_m=engine.voxel_m,
                num_classes=engine.num_classes,
                class_ids=engine.class_ids,
                min_views=engine.min_views,
                single_view_min_confidence=engine.single_view_min_confidence,
                source_weight=self.ugv_source_weight,
            )
            if self.source_viz_topic:
                self.publishers["source_viz"] = rospy.Publisher(
                    self.source_viz_topic, PointCloud2, queue_size=1, latch=True
                )
            self.uav_prior_topic = str(
                getattr(args, "uav_prior_topic", "/callis/live/uav_prior_tiles")
                or ""
            ).strip()
            self._last_uav_prior_connections = 0
            self.uav_prior_timer = None
            if self.uav_prior_topic:
                self.publishers["uav_prior"] = rospy.Publisher(
                    self.uav_prior_topic, PointCloud2, queue_size=64, latch=False
                )
                self.subscribers.append(
                    rospy.Subscriber(
                        f"{self.uav_prior_topic}/sync_request",
                        Empty,
                        self.uav_prior_sync_request_callback,
                        queue_size=4,
                    )
                )
                self.uav_prior_timer = rospy.Timer(
                    rospy.Duration(0.20), self.uav_prior_tile_timer_callback
                )
            self.subscribers.extend([
                rospy.Subscriber(
                    getattr(args, "ugv_pose_topic", "/callis/ugv/pose"),
                    PoseStamped,
                    self.ugv_pose_callback,
                    queue_size=100,
                    tcp_nodelay=True,
                ),
                rospy.Subscriber(
                    getattr(args, "ugv_cloud_topic", "/callis/ugv/registered_cloud"),
                    PointCloud2,
                    self.ugv_cloud_callback,
                    queue_size=10,
                    tcp_nodelay=True,
                ),
                rospy.Subscriber(
                    getattr(args, "ugv_camera_info_topic", "/ugv/rgb/camera_info"),
                    CameraInfo,
                    self.ugv_camera_info_callback,
                    queue_size=10,
                ),
                rospy.Subscriber(
                    getattr(args, "ugv_class_topic", "/ugv/semantic_segmentation/class_id"),
                    Image,
                    self.ugv_class_callback,
                    queue_size=10,
                    tcp_nodelay=True,
                ),
                rospy.Subscriber(
                    getattr(args, "ugv_confidence_topic", "/ugv/semantic_segmentation/confidence"),
                    Image,
                    self.ugv_confidence_callback,
                    queue_size=10,
                    tcp_nodelay=True,
                ),
            ])
            rospy.loginfo(
                "UGV cooperative mapping enabled (w_ugv=%.2f, cam_max_depth=%.1fm, source_viz=%s)",
                self.ugv_source_weight,
                self.ugv_camera_max_depth_m,
                self.source_viz_topic or "disabled",
            )
            self.viz_tile_timer = rospy.Timer(
                rospy.Duration(1.0 / self.viz_tile_rate_hz),
                self.tile_publish_timer_callback,
            )
        if not self.gnss_fusion:
            self._setup_level_tf(t_base_lidar)
        else:
            self._reassemble_thread = threading.Thread(
                target=self._reassemble_worker_loop,
                name="callis_submap_reassemble",
                daemon=True,
            )
            self._reassemble_thread.start()

    def stop_workers(self):
        """Stop the background submap reassembly thread cleanly."""
        self._reassemble_stop.set()
        self._reassemble_event.set()
        if self._reassemble_thread is not None and self._reassemble_thread.is_alive():
            self._reassemble_thread.join(timeout=60.0)

    def _setup_level_tf(self, t_base_lidar):
        """Broadcast the latched level ``map -> camera_init`` static transform."""
        if not getattr(self.args, "publish_level_tf", True):
            self.rospy.loginfo(
                "Level TF disabled; live topics stay tilted in camera_init")
            return
        map_frame = getattr(self.args, "map_frame", "callis_map")
        if map_frame == FRAME_ID:
            self.rospy.logwarn(
                "Ignoring level TF: --map-frame equals child frame %s", FRAME_ID)
            return
        if t_base_lidar is None:
            t_base_lidar = load_base_lidar_transform(
                self.args.sensor_frames, self.args.lidar_install)
        self.t_base_lidar = np.asarray(
            t_base_lidar, dtype=np.float64).reshape(4, 4)
        from tf2_msgs.msg import TFMessage

        self.tf_publisher = self.rospy.Publisher(
            "/tf_static", TFMessage, queue_size=1, latch=True)
        message = self.level_tf_message(
            self.rospy.Time.now(), map_frame, FRAME_ID)
        self.tf_publisher.publish(message)
        self.rospy.loginfo(
            "Broadcasting latched /tf_static %s -> %s (tilt removed)",
            map_frame, FRAME_ID)

    def level_tf_message(self, stamp, parent_frame, child_frame):
        """Build the ``TFMessage`` carrying ``T_parent_child`` (latched once)."""
        from geometry_msgs.msg import TransformStamped
        from tf2_msgs.msg import TFMessage

        transform = TransformStamped()
        transform.header.stamp = stamp
        transform.header.frame_id = parent_frame
        transform.child_frame_id = child_frame
        translation = self.t_base_lidar[:3, 3]
        quaternion = _quaternion_from_matrix(self.t_base_lidar[:3, :3])
        transform.transform.translation.x = float(translation[0])
        transform.transform.translation.y = float(translation[1])
        transform.transform.translation.z = float(translation[2])
        transform.transform.rotation.x = float(quaternion[0])
        transform.transform.rotation.y = float(quaternion[1])
        transform.transform.rotation.z = float(quaternion[2])
        transform.transform.rotation.w = float(quaternion[3])
        message = TFMessage()
        message.transforms = [transform]
        return message

    def _maybe_write_ready(self):
        if self.ready_written or not (self.first_odom and self.first_cloud):
            return
        path = self.args.ready_file
        if path is None:
            self.ready_written = True
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{time.time():.6f}\n", encoding="utf-8")
        self.ready_written = True
        self.rospy.loginfo("FAST-LIO is alive; wrote ready file %s", path)

    def _update_t_map_cam(self):
        if self._latest_fused_odom is None or self._raw_lio_engine is None:
            return
        fused_stamp, fused_xyz, fused_quat = self._latest_fused_odom
        with self._raw_odom_lock:
            synced = compute_t_map_cam_synced(
                self._raw_lio_engine, fused_stamp, fused_xyz, fused_quat
            )
        if synced is not None:
            self._latest_t_map_cam = synced

    def _sync_raw_lio_divergence(self):
        with self._raw_odom_lock:
            reason = self._raw_lio_diverged_reason
        if reason is not None and not self.engine.odom_diverged:
            self.engine.odom_diverged = True
            if self.engine.odom_divergence_reason is None:
                self.engine.odom_divergence_reason = reason

    def raw_lio_odom_callback(self, message):
        stamp = message.header.stamp.to_nsec()
        position = message.pose.pose.position
        quaternion = message.pose.pose.orientation
        xyz = np.asarray([position.x, position.y, position.z], dtype=np.float64)
        quat = np.asarray([quaternion.x, quaternion.y,
                           quaternion.z, quaternion.w], dtype=np.float64)
        # Never acquire self.lock here so /Odometry ingestion is never starved
        # by map reassembly, publishing, or RGB fusion.
        with self._raw_odom_lock:
            accepted = self._raw_lio_engine.add_odom(stamp, xyz, quat)
            if not accepted:
                self._raw_lio_diverged_reason = (
                    self._raw_lio_engine.odom_divergence_reason
                )
                self.rospy.logerr_throttle(
                    2,
                    "Odometry divergence detected on raw LIO (%s); freezing semantic map updates",
                    self._raw_lio_diverged_reason,
                )
                return
            self._latest_raw_lio = (stamp, xyz, quat)

    def gnss_stats_callback(self, message):
        try:
            payload = json.loads(message.data)
        except (ValueError, TypeError):
            return
        degraded = bool(payload.get("lio_degraded", False))
        with self.lock:
            if degraded and not self._lio_degraded:
                self.rospy.logwarn(
                    "LIO-GNSS reported front-end degeneracy (%s); pausing map writes until recovery",
                    payload.get("lio_degraded_reason"),
                )
            elif not degraded and self._lio_degraded:
                self.rospy.loginfo(
                    "LIO-GNSS front-end recovered; resuming live semantic map writes"
                )
            self._lio_degraded = degraded

    def gnss_keyframes_callback(self, message):
        try:
            payload = json.loads(message.data)
        except (ValueError, TypeError):
            return
        frames = payload.get("frames") or []
        if len(frames) < 2 or not payload.get("aligned", False):
            return
        stamps = np.asarray([int(f["stamp_ns"]) for f in frames], dtype=np.int64)
        positions = np.asarray([f["p_map"] for f in frames], dtype=np.float64)
        quats = np.asarray([f["q_map"] for f in frames], dtype=np.float64)
        if not (np.isfinite(positions).all() and np.isfinite(quats).all()):
            return
        if self.engine.odom_guard_enabled:
            z_vals = positions[:, 2]
            if (
                float(np.min(z_vals)) < self.engine.odom_z_min
                or float(np.max(z_vals)) > self.engine.odom_z_max
                or float(np.max(np.abs(positions[:, :2]))) > 1500.0
            ):
                self.rospy.logwarn_throttle(
                    5,
                    "Ignoring diverged GNSS keyframe pose batch (z=[%.1f, %.1f])",
                    float(np.min(z_vals)),
                    float(np.max(z_vals)),
                )
                return
        with self.lock:
            if self.engine.odom_diverged:
                return
            self._optimized_kf_stamps = stamps
            self._optimized_kf_positions = positions
            self._optimized_kf_quats = quats
            threshold = float(getattr(self.args, "submap_reassemble_threshold_m", 0.35))
            trigger = False
            if self._last_reassemble_positions is None:
                trigger = True
            else:
                common = min(len(positions), len(self._last_reassemble_positions))
                if common > 0:
                    delta = np.linalg.norm(
                        positions[:common] - self._last_reassemble_positions[:common],
                        axis=1,
                    )
                    if float(np.max(delta)) >= threshold:
                        trigger = True
            if not trigger and self._should_trigger_periodic_reassemble():
                trigger = True
            if trigger:
                self._reassemble_pending = True
                self._reassemble_event.set()

    def _should_trigger_periodic_reassemble(self):
        """Return True when chunk growth or wall time warrants a periodic reassembly."""
        if not self.gnss_fusion or self.submap_store is None:
            return False
        if self._optimized_kf_stamps is None or len(self._optimized_kf_stamps) < 2:
            return False
        chunk_count = self.submap_store.chunk_count
        new_chunks = chunk_count - self._last_reassemble_chunk_count
        if new_chunks <= 0:
            return False
        chunk_trigger = int(getattr(self.args, "submap_reassemble_chunks", 25))
        if chunk_trigger > 0 and new_chunks >= chunk_trigger:
            return True
        interval_s = float(getattr(self.args, "submap_reassemble_interval_s", 45.0))
        if (
            interval_s > 0.0
            and self._last_reassemble_wall_s > 0.0
            and (time.monotonic() - self._last_reassemble_wall_s) >= interval_s
        ):
            return True
        return False

    def _refresh_trajectory_from_keyframes(self, stamps, positions, quats):
        last_kf_stamp = int(stamps[-1]) if len(stamps) else -1
        tail = [
            item for item in self.trajectory
            if int(item[0]) > last_kf_stamp
        ]
        self.trajectory = [
            (int(s), p.copy(), q.copy())
            for s, p, q in zip(stamps, positions, quats)
        ] + tail
        self.last_trajectory_xyz = (
            self.trajectory[-1][1].copy()
            if self.trajectory
            else None
        )

    def _reassemble_worker_loop(self):
        while not self._reassemble_stop.is_set():
            self._reassemble_event.wait(timeout=2.0)
            self._reassemble_event.clear()
            if self._reassemble_stop.is_set():
                break
            try:
                self._run_async_reassemble_once()
            except Exception as error:
                self.rospy.logwarn_throttle(
                    5, "Background submap reassembly failed: %s", error
                )

    def _run_async_reassemble_once(self):
        """Snapshot chunks under lock, reassemble lock-free, then swap into engine."""
        with self.lock:
            if not self.gnss_fusion or self.submap_store is None:
                return False
            if self.engine.odom_diverged or self._lio_degraded:
                return False
            if self._optimized_kf_stamps is None or len(self._optimized_kf_stamps) < 2:
                return False
            if self.submap_store.chunk_count == 0:
                return False
            if not self._reassemble_pending and not self._should_trigger_periodic_reassemble():
                return False
            now = time.monotonic()
            min_cooldown_s = max(12.0, min(90.0, 2.5 * self._last_reassemble_duration_s))
            if self._last_reassemble_wall_s > 0.0 and (now - self._last_reassemble_wall_s) < min_cooldown_s:
                return False
            stamps = self._optimized_kf_stamps.copy()
            positions = self._optimized_kf_positions.copy()
            quats = self._optimized_kf_quats.copy()
            chunks_snapshot = self.submap_store.snapshot_chunks()
            snap_chunk_count = self.submap_store.chunk_count
            snap_gen = self._submap_mutation_gen
            ugv_snap = (
                self.ugv_coop_store.snapshot()
                if self.ugv_coop_store is not None
                else None
            )
            self._reassemble_pending = False
            self._reassemble_in_progress = True

        if not chunks_snapshot:
            with self.lock:
                self._reassemble_in_progress = False
            return False

        started = time.perf_counter()
        try:
            merged = self.submap_store.reassemble(
                stamps, positions, quats, chunks_snapshot=chunks_snapshot
            )
            if ugv_snap is not None and (
                len(ugv_snap["xyz"]) > 0 or len(ugv_snap.get("keyframes", ())) > 0
            ):
                aligned_ugv = ugv_coop_layer.align_ugv_snapshot_to_uav_keyframes(
                    ugv_snap,
                    stamps,
                    positions,
                    quats,
                    voxel_m=self.engine.voxel_m,
                    num_classes=self.engine.num_classes,
                )
                merged_coop = ugv_coop_layer.merge_with_uav_arrays(
                    merged,
                    aligned_ugv,
                    self.engine._palette,
                    self.engine.class_ids,
                    self.engine.min_views,
                    self.engine.single_view_min_confidence,
                    ugv_min_points=2,
                    suppress_near_uav_z_voxels=2,
                    suppress_near_uav_xy_voxels=1,
                )
                merged.update(merged_coop)
                merged["voxel_count"] = int(len(merged["xyz"]))
            prebuilt_index = build_voxel_index(merged["voxel_keys"])
            prebuilt_spatial = build_spatial_buckets(
                merged["xyz"], tile_m=self.engine._spatial_tile_m
            )
        except RuntimeError:
            with self.lock:
                self._reassemble_in_progress = False
            return False
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        with self.lock:
            self._reassemble_in_progress = False
            if self._reassemble_stop.is_set() or self.engine.odom_diverged or self._lio_degraded:
                return False
            self.engine.replace_map_from_arrays(
                merged["xyz"],
                merged["voxel_keys"],
                merged["counts"],
                merged["scores"],
                merged["votes"],
                merged["observations"],
                merged["labels"],
                merged["confidence"],
                merged["colors"],
                prebuilt_index=prebuilt_index,
                prebuilt_spatial_buckets=prebuilt_spatial,
                source_mask=merged.get("source_mask"),
            )
            self._last_reassemble_positions = positions
            self._last_reassemble_chunk_count = snap_chunk_count
            self._last_reassemble_gen = snap_gen
            self._last_reassemble_wall_s = time.monotonic()
            self._last_reassemble_duration_s = elapsed_ms * 1e-3
            self._reassemble_count += 1
            self._refresh_trajectory_from_keyframes(stamps, positions, quats)
            reassemble_idx = self._reassemble_count

        self.rospy.loginfo(
            "Reassembled global semantic map #%d (async, %.1f ms) [backend=%s] from %d submap chunks -> %d voxels "
            "(sparse_filtered=%d, ug_filtered=%d, isolated_filtered=%d, denoised=%d, smoothed=%d, motion_gated_scans=%d)",
            reassemble_idx,
            elapsed_ms,
            merged.get("backend", "python"),
            merged["chunk_count"],
            merged["voxel_count"],
            int(merged.get("filtered_sparse_voxels", 0)),
            int(merged.get("filtered_underground_voxels", 0)),
            int(merged.get("filtered_isolated_voxels", 0)),
            int(merged.get("denoised_voxels", 0)),
            int(merged.get("smoothed_voxels", 0)),
            int(self.motion_gated_scan_count),
        )
        return True

    def reassemble_global_map(self, force=False):
        """Reassemble all keyframe semantic submaps synchronously (used on shutdown)."""
        if not self.gnss_fusion or self.submap_store is None:
            return False
        if self._optimized_kf_stamps is None or len(self._optimized_kf_stamps) < 2:
            return False
        if self.submap_store.chunk_count == 0:
            return False
        now = time.monotonic()
        if not force and self._last_reassemble_wall_s > 0.0 and (now - self._last_reassemble_wall_s) < 12.0:
            return False
        merged = self.submap_store.reassemble(
            self._optimized_kf_stamps,
            self._optimized_kf_positions,
            self._optimized_kf_quats,
        )
        ugv_snap = (
            self.ugv_coop_store.snapshot()
            if self.ugv_coop_store is not None
            else None
        )
        if ugv_snap is not None and (
            len(ugv_snap["xyz"]) > 0 or len(ugv_snap.get("keyframes", ())) > 0
        ):
            aligned_ugv = ugv_coop_layer.align_ugv_snapshot_to_uav_keyframes(
                ugv_snap,
                self._optimized_kf_stamps,
                self._optimized_kf_positions,
                self._optimized_kf_quats,
                voxel_m=self.engine.voxel_m,
                num_classes=self.engine.num_classes,
            )
            merged_coop = ugv_coop_layer.merge_with_uav_arrays(
                merged,
                aligned_ugv,
                self.engine._palette,
                self.engine.class_ids,
                self.engine.min_views,
                self.engine.single_view_min_confidence,
                ugv_min_points=2,
                suppress_near_uav_z_voxels=2,
                suppress_near_uav_xy_voxels=1,
            )
            merged.update(merged_coop)
            merged["voxel_count"] = int(len(merged["xyz"]))
        self.engine.replace_map_from_arrays(
            merged["xyz"],
            merged["voxel_keys"],
            merged["counts"],
            merged["scores"],
            merged["votes"],
            merged["observations"],
            merged["labels"],
            merged["confidence"],
            merged["colors"],
            source_mask=merged.get("source_mask"),
        )
        self._last_reassemble_positions = self._optimized_kf_positions.copy()
        self._last_reassemble_chunk_count = self.submap_store.chunk_count
        self._last_reassemble_gen = self._submap_mutation_gen
        self._last_reassemble_wall_s = now
        self._reassemble_pending = False
        self._reassemble_count += 1
        self._refresh_trajectory_from_keyframes(
            self._optimized_kf_stamps,
            self._optimized_kf_positions,
            self._optimized_kf_quats,
        )
        self.rospy.loginfo(
            "Reassembled global semantic map #%d from %d submap chunks -> %d voxels "
            "(sparse_filtered=%d, isolated_filtered=%d, denoised=%d, smoothed=%d, motion_gated_scans=%d)",
            self._reassemble_count,
            merged["chunk_count"],
            merged["voxel_count"],
            int(merged.get("filtered_sparse_voxels", 0)),
            int(merged.get("filtered_isolated_voxels", 0)),
            int(merged.get("denoised_voxels", 0)),
            int(merged.get("smoothed_voxels", 0)),
            int(self.motion_gated_scan_count),
        )
        return True

    def odom_callback(self, message):
        stamp = message.header.stamp.to_nsec()
        position = message.pose.pose.position
        quaternion = message.pose.pose.orientation
        xyz = np.asarray([position.x, position.y, position.z], dtype=np.float64)
        quat = np.asarray([quaternion.x, quaternion.y,
                           quaternion.z, quaternion.w], dtype=np.float64)
        trajectory_grew = False
        with self.lock:
            accepted = self.engine.add_odom(stamp, xyz, quat)
            if not accepted:
                self.rospy.logerr_throttle(
                    2,
                    "Odometry divergence detected (%s); freezing semantic map & trajectory",
                    self.engine.odom_divergence_reason,
                )
                return
            if self.max_write_angular_vel_rad_s > 0.0 or self.max_write_tilt_deg > 0.0:
                steady, reason = check_motion_write_gate(
                    self._motion_prev_stamp_ns,
                    self._motion_prev_quat,
                    stamp,
                    quat,
                    max_angular_vel_rad_s=self.max_write_angular_vel_rad_s,
                    max_tilt_deg=self.max_write_tilt_deg,
                    check_tilt=self.gnss_fusion,
                    r_base_sensor=self._motion_r_base_lidar,
                )
                self._motion_write_gated = not steady
                if not steady:
                    # Keep gating for a short hysteresis window so scans that
                    # arrive just after a violent turn are rejected too.
                    self._motion_gate_hold_until_ns = max(
                        self._motion_gate_hold_until_ns,
                        int(stamp) + 350_000_000,
                    )
                self._motion_gate_reason = reason
                self._motion_prev_stamp_ns = stamp
                self._motion_prev_quat = quat.copy()
            if self.gnss_fusion:
                self._latest_fused_odom = (stamp, xyz, quat)
                self._update_t_map_cam()
            if (self.last_trajectory_xyz is None
                    or np.linalg.norm(xyz - self.last_trajectory_xyz)
                    >= TRAJECTORY_MIN_STEP_M):
                self.trajectory.append((stamp, xyz.copy(), quat.copy()))
                self.last_trajectory_xyz = xyz.copy()
                trajectory_grew = True
            self.latest_pose = (stamp, xyz, quat)
            self.first_odom = True
            self._maybe_write_ready()
            pose_item = self.latest_pose
            trajectory_snapshot = list(self.trajectory) if trajectory_grew else None
        # Publish outside self.lock so odometry ingestion never blocks on RViz.
        now_mono = time.monotonic()
        if (now_mono - self._last_pose_pub_mono_s) >= self._pose_min_interval_s:
            self.publishers["pose"].publish(self._pose_stamped(pose_item))
            self._last_pose_pub_mono_s = now_mono
        if (trajectory_snapshot is not None
                and (now_mono - self._last_traj_pub_mono_s) >= 0.20):
            self.publishers["trajectory"].publish(
                self._trajectory_message(trajectory_snapshot,
                                         self.rospy.Time.now()))
            self._last_traj_pub_mono_s = now_mono

    def _trajectory_message(self, trajectory, stamp):
        """Build a ``nav_msgs/Path`` snapshot for pose/trajectory publishers."""
        path = self._Path()
        path.header.stamp = stamp
        path.header.frame_id = self.output_frame_id
        path.poses = [self._pose_stamped(item) for item in trajectory]
        return path

    def cloud_callback(self, message):
        try:
            xyz = pointcloud2_to_xyz(message)
        except (ValueError, TypeError) as error:
            self.rospy.logwarn_throttle(5, "Cannot decode /cloud_registered: %s", error)
            return
        stamp_ns = message.header.stamp.to_nsec()
        with self.lock:
            self._sync_raw_lio_divergence()
            if self._lio_degraded:
                self.engine.rejected_scan_count += 1
                self.rospy.logwarn_throttle(
                    5,
                    "Pausing /cloud_registered map write while LIO-GNSS is in GNSS failover",
                )
                return
            if self.engine.odom_guard_enabled and self.engine.odom_diverged:
                self.engine.rejected_scan_count += 1
                self.rospy.logwarn_throttle(
                    5,
                    "Dropping /cloud_registered scan because odometry diverged (%s)",
                    self.engine.odom_divergence_reason,
                )
                return
            if self._motion_write_gated or self._motion_gate_hold_until_ns > stamp_ns:
                self.motion_gated_scan_count += 1
                self.first_cloud = True
                self._maybe_write_ready()
                self.rospy.loginfo_throttle(
                    5,
                    "Gating /cloud_registered write during aggressive motion (%s; total=%d)",
                    self._motion_gate_reason,
                    self.motion_gated_scan_count,
                )
                return
            if self.gnss_fusion:
                with self._raw_odom_lock:
                    t_lio = self._raw_lio_engine.interpolate_odom(stamp_ns)
                if t_lio is None:
                    self.engine.rejected_scan_count += 1
                    self.first_cloud = True
                    self._maybe_write_ready()
                    self.rospy.logwarn_throttle(
                        5,
                        "Dropping /cloud_registered scan: no raw LIO odometry within max_gap_ms (total_rejected=%d)",
                        self.engine.rejected_scan_count,
                    )
                    return
                t_map_cam = self._latest_t_map_cam
                if t_map_cam is not None:
                    r_map_lidar_scan = t_map_cam[:3, :3] @ t_lio[:3, :3]
                else:
                    r_map_lidar_scan = t_lio[:3, :3]
                scan_quat = _quaternion_from_matrix(r_map_lidar_scan)
                scan_steady, scan_reason = check_motion_write_gate(
                    None,
                    None,
                    stamp_ns,
                    scan_quat,
                    max_angular_vel_rad_s=0.0,
                    max_tilt_deg=self.max_write_tilt_deg,
                    check_tilt=True,
                    r_base_sensor=self._motion_r_base_lidar,
                )
                if not scan_steady:
                    self.motion_gated_scan_count += 1
                    self.first_cloud = True
                    self._maybe_write_ready()
                    self.rospy.loginfo_throttle(
                        5,
                        "Gating /cloud_registered write from scan tilt (%s; total=%d)",
                        scan_reason,
                        self.motion_gated_scan_count,
                    )
                    return
                if len(xyz):
                    xyz = self.engine.filter_scan_range(xyz, t_lio[:3, 3])
                if t_map_cam is not None and len(xyz):
                    xyz_map = xyz @ t_map_cam[:3, :3].T + t_map_cam[:3, 3]
                else:
                    xyz_map = xyz
                if (
                    len(xyz_map)
                    and self._dynamic_agent_xyz is not None
                    and self._dynamic_mask_radius_m > 0.0
                    and (time.monotonic() - self._dynamic_agent_mono_s) <= self._dynamic_mask_max_age_s
                ):
                    keep_non_agent = filter_dynamic_agent_points(
                        xyz_map, self._dynamic_agent_xyz, self._dynamic_mask_radius_m
                    )
                    dropped = int(len(xyz_map) - np.count_nonzero(keep_non_agent))
                    if dropped > 0:
                        self.masked_dynamic_points += dropped
                        xyz_map = xyz_map[keep_non_agent]
                        xyz = xyz[keep_non_agent]
                sane, sanity_reason = check_scan_ground_sanity(xyz_map)
                if not sane:
                    self.motion_gated_scan_count += 1
                    self.first_cloud = True
                    self._maybe_write_ready()
                    self.rospy.loginfo_throttle(
                        5,
                        "Gating /cloud_registered write from ground sanity (%s; total=%d)",
                        sanity_reason,
                        self.motion_gated_scan_count,
                    )
                    return
                self.engine.add_scan(xyz_map)
                if len(xyz):
                    self.submap_store.add_scan(stamp_ns, xyz, t_lio)
                    self._submap_mutation_gen += 1
            else:
                t_odom = self.engine.interpolate_odom(stamp_ns)
                origin = None if t_odom is None else t_odom[:3, 3]
                if (
                    len(xyz)
                    and self._dynamic_agent_xyz is not None
                    and self._dynamic_mask_radius_m > 0.0
                    and (time.monotonic() - self._dynamic_agent_mono_s) <= self._dynamic_mask_max_age_s
                ):
                    keep_non_agent = filter_dynamic_agent_points(
                        xyz, self._dynamic_agent_xyz, self._dynamic_mask_radius_m
                    )
                    dropped = int(len(xyz) - np.count_nonzero(keep_non_agent))
                    if dropped > 0:
                        self.masked_dynamic_points += dropped
                        xyz = xyz[keep_non_agent]
                self.engine.add_scan(xyz, sensor_origin_xyz=origin)
            self.first_cloud = True
            self._maybe_write_ready()

    def dynamic_agent_pose_callback(self, message):
        pos = message.pose.position
        x, y, z = float(pos.x), float(pos.y), float(pos.z)
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            with self.lock:
                self._dynamic_agent_xyz = (x, y, z)
                self._dynamic_agent_mono_s = time.monotonic()

    def camera_info_callback(self, message):
        stamp = message.header.stamp.to_nsec()
        with self.lock:
            self.latest_camera_info = message
            self.camera_infos[stamp] = message
            while len(self.camera_infos) > CAMERA_INFO_QUEUE:
                self.camera_infos.popitem(last=False)

    def _semantic_callback(self, message, key):
        stamp = message.header.stamp.to_nsec()
        with self.lock:
            entry = self.semantic_pending.get(stamp)
            if entry is None:
                entry = {}
                self.semantic_pending[stamp] = entry
            entry[key] = message
            if "class_ids" in entry and "confidence" in entry:
                pair = self.semantic_pending.pop(stamp)
                try:
                    class_ids = image_to_mono8(pair["class_ids"])
                    confidence = image_to_mono8(pair["confidence"])
                except (ValueError, TypeError) as error:
                    self.rospy.logwarn_throttle(
                        5, "Cannot decode semantic images at %d: %s", stamp, error)
                    return
                if class_ids.shape != confidence.shape:
                    self.rospy.logwarn_throttle(
                        5, "Semantic class/confidence shape mismatch at %d", stamp)
                    return
                self.fusion_queue.append((stamp, class_ids, confidence))
            while len(self.semantic_pending) > SEMANTIC_PAIR_QUEUE:
                self.semantic_pending.popitem(last=False)

    def class_callback(self, message):
        self._semantic_callback(message, "class_ids")

    def confidence_callback(self, message):
        self._semantic_callback(message, "confidence")

    # -- UGV cooperative mapping callbacks ----------------------------------
    def _t_engine_map(self):
        if self.gnss_fusion:
            return np.eye(4, dtype=np.float64)
        return np.linalg.inv(self.t_base_lidar)

    def _interpolate_ugv_pose(self, stamp_ns):
        if not self._ugv_poses:
            return None
        max_gap_ns = self.engine.max_gap_ns
        idx = bisect.bisect_left(self._ugv_pose_stamps, int(stamp_ns))
        if idx < len(self._ugv_pose_stamps) and self._ugv_pose_stamps[idx] == int(stamp_ns):
            _, pos, quat = self._ugv_poses[idx]
            return _transform(pos, quaternion_xyzw=quat)
        if idx == 0:
            s0, pos0, quat0 = self._ugv_poses[0]
            if abs(s0 - int(stamp_ns)) <= max_gap_ns:
                return _transform(pos0, quaternion_xyzw=quat0)
            return None
        if idx >= len(self._ugv_poses):
            s1, pos1, quat1 = self._ugv_poses[-1]
            if abs(int(stamp_ns) - s1) <= max_gap_ns:
                return _transform(pos1, quaternion_xyzw=quat1)
            return None
        s0, pos0, quat0 = self._ugv_poses[idx - 1]
        s1, pos1, quat1 = self._ugv_poses[idx]
        if (s1 - s0) > max_gap_ns or s1 == s0:
            if abs(int(stamp_ns) - s0) <= max_gap_ns:
                return _transform(pos0, quaternion_xyzw=quat0)
            if abs(s1 - int(stamp_ns)) <= max_gap_ns:
                return _transform(pos1, quaternion_xyzw=quat1)
            return None
        alpha = float(int(stamp_ns) - s0) / float(s1 - s0)
        pos = (1.0 - alpha) * pos0 + alpha * pos1
        quat = LiveSemanticMapEngine._slerp(quat0, quat1, alpha)
        return _transform(pos, quaternion_xyzw=quat)

    def ugv_pose_callback(self, message):
        stamp = int(message.header.stamp.to_nsec())
        pos = np.asarray(
            [
                message.pose.position.x,
                message.pose.position.y,
                message.pose.position.z,
            ],
            dtype=np.float64,
        )
        quat = np.asarray(
            [
                message.pose.orientation.x,
                message.pose.orientation.y,
                message.pose.orientation.z,
                message.pose.orientation.w,
            ],
            dtype=np.float64,
        )
        if not np.isfinite(pos).all() or not np.isfinite(quat).all():
            return
        norm = float(np.linalg.norm(quat))
        if norm < 1e-9:
            return
        quat = quat / norm
        with self.lock:
            if self._ugv_pose_stamps and stamp <= self._ugv_pose_stamps[-1]:
                return
            self._ugv_poses.append((stamp, pos, quat))
            self._ugv_pose_stamps.append(stamp)
            if len(self._ugv_poses) > 400:
                self._ugv_poses.pop(0)
                self._ugv_pose_stamps.pop(0)

    def _nearest_uav_anchor_pose(self, xy_center):
        """Return ``(stamp_ns, pos_3, quat_xyzw_4)`` of the UAV keyframe nearest ``xy_center``."""
        if (
            self._optimized_kf_stamps is not None
            and self._optimized_kf_positions is not None
            and self._optimized_kf_quats is not None
            and len(self._optimized_kf_stamps) > 0
        ):
            xy = np.asarray(xy_center, dtype=np.float64).reshape(2)
            diff = self._optimized_kf_positions[:, :2] - xy[None, :]
            idx = int(np.argmin(np.einsum("ij,ij->i", diff, diff)))
            return (
                int(self._optimized_kf_stamps[idx]),
                self._optimized_kf_positions[idx].copy(),
                self._optimized_kf_quats[idx].copy(),
            )
        if self.latest_pose is not None:
            stamp, pos, quat = self.latest_pose
            return (int(stamp), pos.copy(), quat.copy())
        return None

    def uav_prior_sync_request_callback(self, _msg):
        with self.lock:
            gen = self.engine.request_uav_prior_resync()
        self.rospy.loginfo(
            "Received UGV prior sync_request; streaming UAV-only prior tiles (gen=%d)",
            gen,
        )

    def uav_prior_tile_timer_callback(self, _event):
        """Stream pure UAV-only 8 m tiles to ugv_map_localizer (zero UGV self-pollution)."""
        prior_pub = self.publishers.get("uav_prior")
        if prior_pub is None:
            return
        conns = prior_pub.get_num_connections()
        if conns > self._last_uav_prior_connections:
            with self.lock:
                self.engine.request_uav_prior_resync()
        self._last_uav_prior_connections = conns
        if conns == 0:
            return

        with self.lock:
            if self._ugv_poses:
                ugv_pos = self._ugv_poses[-1][1]
                priority_xy = (float(ugv_pos[0]), float(ugv_pos[1]))
            elif self.latest_pose is not None:
                priority_xy = (
                    float(self.latest_pose[1][0]),
                    float(self.latest_pose[1][1]),
                )
            else:
                priority_xy = None
            gen, dirty_keys, deleted_keys = self.engine.pop_dirty_uav_prior_tile_batch(
                max_tiles=24, priority_xy=priority_xy
            )
            if not dirty_keys and not deleted_keys:
                return
            snapshots = [
                (key, self.engine.snapshot_uav_prior_tile_arrays(key))
                for key in dirty_keys
            ]
            output_frame_id = self.output_frame_id

        stamp = self.rospy.Time.now()
        empty_xyz = np.empty((0, 3), dtype=np.float32)
        empty_rgb = np.empty((0,), dtype=np.float32)
        for key in deleted_keys:
            frame = holo_tile_streamer.format_tile_frame_id(
                output_frame_id, gen, key[0], key[1]
            )
            prior_pub.publish(_make_pointcloud2(empty_xyz, empty_rgb, stamp, frame_id=frame))
        for key, tile_xyz in snapshots:
            frame = holo_tile_streamer.format_tile_frame_id(
                output_frame_id, gen, key[0], key[1]
            )
            if len(tile_xyz) == 0:
                prior_pub.publish(
                    _make_pointcloud2(empty_xyz, empty_rgb, stamp, frame_id=frame)
                )
                continue
            zeros_rgb = np.zeros(len(tile_xyz), dtype=np.float32)
            prior_pub.publish(
                _make_pointcloud2(tile_xyz, zeros_rgb, stamp, frame_id=frame)
            )

    def ugv_cloud_callback(self, message):
        if not self.ugv_coop or self.ugv_coop_store is None:
            return
        try:
            xyz = pointcloud2_to_xyz(message)
        except (ValueError, TypeError) as error:
            self.rospy.logwarn_throttle(
                5, "Cannot decode UGV registered cloud: %s", error
            )
            return
        if len(xyz) == 0:
            return
        with self.lock:
            if self.engine.odom_guard_enabled and self.engine.odom_diverged:
                return
            t_eng_map = self._t_engine_map()
            if not self.gnss_fusion:
                xyz = (xyz @ t_eng_map[:3, :3].T) + t_eng_map[:3, 3]
            if self.latest_pose is not None and self._ugv_uav_mask_radius_m > 0.0:
                uav_xyz = self.latest_pose[1]
                diff = xyz - uav_xyz
                keep = np.einsum("ij,ij->i", diff, diff) > (
                    self._ugv_uav_mask_radius_m * self._ugv_uav_mask_radius_m
                )
                xyz = xyz[keep]
            if len(xyz) == 0:
                return
            anchor_pose = self._nearest_uav_anchor_pose(xyz[:, :2].mean(axis=0))
            self.ugv_coop_store.add_scan(xyz, anchor_pose=anchor_pose)
            self.engine.add_ugv_blindspot_scan(
                xyz, suppress_z_voxels=3, suppress_xy_voxels=1
            )
            self._ugv_scans_ingested += 1

    def ugv_camera_info_callback(self, message):
        stamp = int(message.header.stamp.to_nsec())
        with self.lock:
            self._ugv_camera_infos[stamp] = message
            self._ugv_latest_camera_info = message
            while len(self._ugv_camera_infos) > CAMERA_INFO_QUEUE:
                self._ugv_camera_infos.popitem(last=False)

    def _ugv_semantic_callback(self, message, key):
        stamp = int(message.header.stamp.to_nsec())
        with self.lock:
            entry = self._ugv_semantic_pending.setdefault(stamp, {})
            entry[key] = message
            if "class_ids" in entry and "confidence" in entry:
                pair = self._ugv_semantic_pending.pop(stamp)
                try:
                    class_ids = image_to_mono8(pair["class_ids"])
                    confidence = image_to_mono8(pair["confidence"])
                except (ValueError, TypeError) as error:
                    self.rospy.logwarn_throttle(
                        5, "Cannot decode UGV semantic images at %d: %s", stamp, error
                    )
                    return
                if class_ids.shape != confidence.shape:
                    return
                self._ugv_fusion_queue.append((stamp, class_ids, confidence))
            while len(self._ugv_semantic_pending) > SEMANTIC_PAIR_QUEUE:
                self._ugv_semantic_pending.popitem(last=False)

    def ugv_class_callback(self, message):
        self._ugv_semantic_callback(message, "class_ids")

    def ugv_confidence_callback(self, message):
        self._ugv_semantic_callback(message, "confidence")

    def fusion_timer_callback(self, _event):
        if self.fusing:
            return
        self.fusing = True
        try:
            with self.lock:
                self._sync_raw_lio_divergence()
                if self._lio_degraded:
                    self.fusion_queue.clear()
                    self._ugv_fusion_queue.clear()
                    return
                if self.engine.odom_guard_enabled and self.engine.odom_diverged:
                    self.fusion_queue.clear()
                    self._ugv_fusion_queue.clear()
                    return

                # 1) UAV semantic fusion step
                if self.fusion_queue and self.latest_camera_info is not None:
                    stamp, class_ids, confidence = self.fusion_queue.popleft()
                    camera_info = self.camera_infos.get(stamp, self.latest_camera_info)
                    try:
                        k = np.asarray(camera_info.K, dtype=np.float64).reshape(3, 3)
                    except ValueError:
                        self.rospy.logwarn_throttle(5, "Invalid CameraInfo K")
                        k = None
                    if k is not None:
                        result = self.engine.fuse_semantic_frame(
                            stamp, class_ids, confidence, k)
                        if not result.get("accepted"):
                            self.rospy.logwarn_throttle(
                                5, "Skipped semantic fusion: %s", result.get("reason"))
                        if self.gnss_fusion and self.submap_store is not None:
                            with self._raw_odom_lock:
                                t_lio = self._raw_lio_engine.interpolate_odom(stamp)
                            if t_lio is not None:
                                self.submap_store.fuse_semantic_frame(
                                    stamp, t_lio, class_ids, confidence, k)
                                self._submap_mutation_gen += 1
                            if self._reassemble_pending or self._should_trigger_periodic_reassemble():
                                self._reassemble_pending = True
                                self._reassemble_event.set()

                # 2) UGV cooperative semantic fusion step
                if (
                    self.ugv_coop
                    and self.ugv_coop_store is not None
                    and self.t_base_ugv_camera is not None
                    and self._ugv_fusion_queue
                    and self._ugv_latest_camera_info is not None
                ):
                    u_stamp, u_cls, u_conf = self._ugv_fusion_queue.popleft()
                    u_info = self._ugv_camera_infos.get(
                        u_stamp, self._ugv_latest_camera_info
                    )
                    try:
                        u_k = np.asarray(u_info.K, dtype=np.float64).reshape(3, 3)
                    except ValueError:
                        u_k = None
                    t_map_ugv = self._interpolate_ugv_pose(u_stamp)
                    if u_k is not None and t_map_ugv is not None:
                        ux = float(t_map_ugv[0, 3])
                        uy = float(t_map_ugv[1, 3])
                        uyaw = float(math.atan2(t_map_ugv[1, 0], t_map_ugv[0, 0]))
                        skip_stationary = False
                        if (
                            self._ugv_last_sem_pose is not None
                            and self._ugv_semantic_frames_fused >= 2
                        ):
                            lx, ly, lyaw = self._ugv_last_sem_pose
                            dyaw = abs(math.atan2(math.sin(uyaw - lyaw), math.cos(uyaw - lyaw)))
                            if (
                                math.hypot(ux - lx, uy - ly) < self._ugv_sem_min_dist_m
                                and dyaw < self._ugv_sem_min_yaw_rad
                            ):
                                skip_stationary = True
                        if not skip_stationary:
                            t_eng_cam = (
                                self._t_engine_map()
                                @ t_map_ugv
                                @ self.t_base_ugv_camera
                            )
                            u_res = self.engine.fuse_camera_semantic_frame(
                                u_stamp,
                                u_cls,
                                u_conf,
                                u_k,
                                t_eng_cam,
                                source_weight=self.ugv_source_weight,
                                source_bit=ugv_coop_layer.SOURCE_UGV,
                                max_depth_m=self.ugv_camera_max_depth_m,
                                height_prior=True,
                                return_votes=True,
                            )
                            if u_res.get("voted_voxels", 0) > 0:
                                sem_anchor = self._nearest_uav_anchor_pose(
                                    t_eng_cam[:2, 3]
                                )
                                self.ugv_coop_store.add_semantic_votes(
                                    u_res["voted_keys"],
                                    u_res["voted_columns"],
                                    u_res["voted_scores"],
                                    xyz_fallback=u_res["voted_xyz"],
                                    apply_source_weight=False,
                                    anchor_pose=sem_anchor,
                                )
                                self._ugv_semantic_frames_fused += 1
                                self._ugv_last_sem_pose = (ux, uy, uyaw)
        finally:
            self.fusing = False

    def _pose_stamped(self, item):
        stamp, xyz, quat = item
        message = self._PoseStamped()
        message.header.stamp = self.rospy.Time(
            int(stamp // 1_000_000_000), int(stamp % 1_000_000_000))
        message.header.frame_id = self.output_frame_id
        message.pose.position.x = float(xyz[0])
        message.pose.position.y = float(xyz[1])
        message.pose.position.z = float(xyz[2])
        message.pose.orientation.x = float(quat[0])
        message.pose.orientation.y = float(quat[1])
        message.pose.orientation.z = float(quat[2])
        message.pose.orientation.w = float(quat[3])
        return message

    def _trajectory_beads_message(self, trajectory, stamp, frame_id):
        """Build a 2-layer glowing holographic bead MarkerArray along trajectory."""
        array = self._MarkerArray()
        if not trajectory:
            clear = self._Marker()
            clear.header.stamp = stamp
            clear.header.frame_id = frame_id
            clear.action = self._Marker.DELETEALL
            array.markers.append(clear)
            return array

        traj_xyz = np.asarray(
            [item[1] for item in trajectory], dtype=np.float32
        ).reshape(-1, 3)
        beads = holo_viz_palette.sample_trajectory_beads(
            traj_xyz, spacing_m=self.viz_bead_spacing_m
        )
        points = [
            self._Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
            for p in beads
        ]
        layers = (
            (0, "holo_beads_core", 0.24, (0.92, 0.98, 1.00, 0.96)),
            (1, "holo_beads_halo", 0.56, (0.18, 0.86, 1.00, 0.30)),
        )
        for marker_id, ns, diameter, rgba in layers:
            marker = self._Marker()
            marker.header.stamp = stamp
            marker.header.frame_id = frame_id
            marker.ns = ns
            marker.id = marker_id
            marker.type = self._Marker.SPHERE_LIST
            marker.action = self._Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = diameter
            marker.scale.y = diameter
            marker.scale.z = diameter
            marker.color = self._ColorRGBA(
                r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3]
            )
            marker.points = points
            array.markers.append(marker)
        return array

    def viz_sync_request_callback(self, _msg):
        """Queue every active tile on a new generation when RViz connects/resets."""
        with self.lock:
            gen = self.engine.request_tile_resync()
        self.rospy.loginfo(
            "Received RViz viz sync_request; streaming full tiled map (gen=%d)",
            gen,
        )

    def tile_publish_timer_callback(self, _event):
        """Stream dirty 8 m x 8 m full-resolution voxel tiles to RViz."""
        viz_pub = self.publishers.get("viz")
        if viz_pub is None:
            return
        conns = viz_pub.get_num_connections()
        if conns > self._last_viz_connections:
            with self.lock:
                self.engine.request_tile_resync()
        self._last_viz_connections = conns
        if conns == 0:
            return

        with self.lock:
            priority_xy = (
                (float(self.latest_pose[1][0]), float(self.latest_pose[1][1]))
                if self.latest_pose is not None
                else None
            )
            gen, dirty_keys, deleted_keys = self.engine.pop_dirty_tile_batch(
                max_tiles=self.viz_tiles_per_tick,
                priority_xy=priority_xy,
            )
            if not dirty_keys and not deleted_keys:
                return
            snapshots = [
                (key, *self.engine.snapshot_tile_arrays(key))
                for key in dirty_keys
            ]
            output_frame_id = self.output_frame_id
            gnss_fusion = self.gnss_fusion
            t_base_lidar = self.t_base_lidar

        # Style and serialize tiles outside self.lock so LiDAR/fusion never stall.
        stamp = self.rospy.Time.now()
        t_map_source = None if gnss_fusion else t_base_lidar
        empty_xyz = np.empty((0, 3), dtype=np.float32)
        empty_rgb = np.empty((0,), dtype=np.float32)

        for key in deleted_keys:
            frame = holo_tile_streamer.format_tile_frame_id(
                output_frame_id, gen, key[0], key[1])
            viz_pub.publish(
                _make_pointcloud2(empty_xyz, empty_rgb, stamp, frame_id=frame))

        sent = 0
        for key, tile_xyz, tile_colors, tile_labels in snapshots:
            frame = holo_tile_streamer.format_tile_frame_id(
                output_frame_id, gen, key[0], key[1])
            if len(tile_xyz) == 0:
                viz_pub.publish(
                    _make_pointcloud2(empty_xyz, empty_rgb, stamp, frame_id=frame))
                continue
            styled = tile_colors
            if self.viz_style != "solid":
                styled = holo_viz_palette.style_viz_colors(
                    tile_xyz,
                    tile_colors,
                    labels=tile_labels,
                    style=self.viz_style,
                    t_map_source=t_map_source,
                    z_min=self.viz_z_min,
                    z_max=self.viz_z_max,
                )
            rgb = self.engine.pack_rgb_float32(styled)
            viz_pub.publish(
                _make_pointcloud2(tile_xyz, rgb, stamp, frame_id=frame))
            sent += 1
        self._viz_tiles_sent += sent

    def publish_timer_callback(self, _event):
        stamp = self.rospy.Time.now()
        optional_maps = self._optional_map_topics
        with self.lock:
            if optional_maps:
                xyz, colors, labels = (
                    self.engine.snapshot_publish_arrays_with_labels())
            else:
                xyz, colors = self.engine.snapshot_publish_arrays()
                labels = None
            trajectory = list(self.trajectory)
            latest_pose = self.latest_pose
            stats = self.engine.stats()
            output_frame_id = self.output_frame_id
            gnss_fusion = self.gnss_fusion
            submap_chunks = (
                self.submap_store.chunk_count
                if self.submap_store is not None
                else None
            )
            reassemble_count = self._reassemble_count
        # Serialize/publish outside self.lock.
        band_xyz = None
        band_labels = None
        viz_xyz = None
        if optional_maps:
            # Tiny opt-in exports are published every tick (latched) so late
            # subscribers still receive the latest snapshot.
            if self.ugv_band_topic:
                band_xyz, band_labels = extract_ugv_band_points(
                    xyz,
                    labels,
                    z_min=self.ugv_band_z_min,
                    z_max=self.ugv_band_z_max,
                    voxel_m=self.ugv_band_voxel_m,
                )
                self.publishers["ugv_band"].publish(
                    _make_labeled_pointcloud2(
                        band_xyz, band_labels, stamp,
                        frame_id=output_frame_id))
            if self.viz_topic and not self.viz_tiled:
                # Optional wall-time throttle keeps the map timer from flooding
                # RViz; check the gate before decimation to avoid wasted work.
                now_mono = time.monotonic()
                if len(xyz):
                    viz_due = (
                        self._last_viz_pub_mono_s == -math.inf
                        or (now_mono - self._last_viz_pub_mono_s)
                        >= self._viz_publish_interval_s
                    )
                else:
                    # Interval 0 preserves the legacy "publish every tick".
                    viz_due = self._viz_publish_interval_s <= 0.0
                if viz_due:
                    viz_xyz, viz_colors, viz_labels = (
                        decimate_viz_cloud_with_labels(
                            xyz, colors, labels, self.viz_max_points)
                    )
                    if self.viz_style != "solid":
                        t_map_source = (
                            None if gnss_fusion else self.t_base_lidar
                        )
                        viz_colors = holo_viz_palette.style_viz_colors(
                            viz_xyz,
                            viz_colors,
                            labels=viz_labels,
                            style=self.viz_style,
                            t_map_source=t_map_source,
                            z_min=self.viz_z_min,
                            z_max=self.viz_z_max,
                        )
                    viz_rgb = self.engine.pack_rgb_float32(viz_colors)
                    self.publishers["viz"].publish(
                        _make_pointcloud2(
                            viz_xyz, viz_rgb, stamp,
                            frame_id=output_frame_id))
                    self._last_viz_pub_mono_s = now_mono
                    self._last_viz_points = int(len(viz_xyz))
            # Only the heavy full-resolution map is connection-gated when an
            # opt-in export exists; a later subscriber is served next tick.
            if self.publishers["map"].get_num_connections() > 0:
                rgb = self.engine.pack_rgb_float32(colors)
                self.publishers["map"].publish(
                    _make_pointcloud2(xyz, rgb, stamp,
                                      frame_id=output_frame_id))
        else:
            # Legacy default: always publish the full-resolution map.
            rgb = self.engine.pack_rgb_float32(colors)
            self.publishers["map"].publish(
                _make_pointcloud2(xyz, rgb, stamp, frame_id=output_frame_id))
        self.publishers["trajectory"].publish(
            self._trajectory_message(trajectory, stamp))
        beads_pub = self.publishers.get("trajectory_beads")
        if beads_pub is not None and beads_pub.get_num_connections() > 0:
            beads_pub.publish(
                self._trajectory_beads_message(
                    trajectory, stamp, output_frame_id))
        if latest_pose is not None:
            self.publishers["pose"].publish(self._pose_stamped(latest_pose))
        stats.update({
            "stamp_ns": int(stamp.to_nsec()),
            "frame_id": output_frame_id,
            "gnss_fusion": gnss_fusion,
            "published_voxels": int(len(xyz)),
        })
        if band_xyz is not None:
            stats["ugv_band_topic"] = self.ugv_band_topic
            stats["ugv_band_points"] = int(len(band_xyz))
        if self.viz_topic and self.viz_tiled:
            stats["viz_topic"] = self.viz_topic
            stats["viz_style"] = self.viz_style
            stats["viz_tiled"] = True
            stats["viz_tiles_sent"] = int(self._viz_tiles_sent)
            stats["viz_tile_stats"] = self.engine.tile_stream_stats()
        elif self.viz_topic and (viz_xyz is not None or self._last_viz_points is not None):
            stats["viz_topic"] = self.viz_topic
            stats["viz_style"] = self.viz_style
            stats["viz_tiled"] = False
            stats["viz_points"] = (
                int(len(viz_xyz)) if viz_xyz is not None else int(self._last_viz_points)
            )
        if submap_chunks is not None:
            stats["submap_chunks"] = submap_chunks
            stats["reassemble_count"] = reassemble_count
        if self.ugv_coop:
            with self.lock:
                src_xyz, src_mask, src_labels = self.engine.snapshot_source_arrays()
                ugv_scans = int(self._ugv_scans_ingested)
                ugv_sem_frames = int(self._ugv_semantic_frames_fused)
                ugv_store_n = (
                    len(self.ugv_coop_store) if self.ugv_coop_store is not None else 0
                )
            src_stats = ugv_coop_layer.compute_source_stats(
                src_mask, src_xyz, src_labels, z_low_thresh_m=2.5
            )
            src_stats["ugv_scans_ingested"] = ugv_scans
            src_stats["ugv_semantic_frames_fused"] = ugv_sem_frames
            src_stats["ugv_persistent_voxels"] = ugv_store_n
            stats["ugv_coop"] = src_stats
            src_pub = self.publishers.get("source_viz")
            if src_pub is not None and src_pub.get_num_connections() > 0 and len(src_xyz):
                src_rgb_u8 = ugv_coop_layer.source_mask_to_rgb(src_mask)
                if len(src_xyz) > 350000:
                    stride = max(1, len(src_xyz) // 350000)
                    src_xyz_pub = src_xyz[::stride]
                    src_rgb_u8 = src_rgb_u8[::stride]
                else:
                    src_xyz_pub = src_xyz
                src_rgb_f32 = self.engine.pack_rgb_float32(src_rgb_u8)
                src_pub.publish(
                    _make_pointcloud2(
                        src_xyz_pub, src_rgb_f32, stamp, frame_id=output_frame_id
                    )
                )
        self.publishers["stats"].publish(
            self._String(data=json.dumps(stats, sort_keys=True)))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-frames", type=Path, default=default_sensor_frames(),
                        help="callis_sim/config/sensor_frames.json")
    parser.add_argument("--lidar-install", default="upright_tilted",
                        help="MID-360 installation profile from sensor_frames.json")
    parser.add_argument("--rgb-install", default="forward_down_30",
                        help="RGB installation profile from sensor_frames.json")
    parser.add_argument("--class-config", type=Path, default=default_class_config(),
                        help="semantic_classes_v1.json taxonomy")
    parser.add_argument("--voxel-m", type=float, default=0.10)
    parser.add_argument("--scan-min-range-m", type=float, default=0.0,
                        help="minimum LiDAR point distance from sensor origin in metres (0 disables)")
    parser.add_argument("--scan-max-range-m", type=float, default=0.0,
                        help="maximum LiDAR point distance from sensor origin in metres (0 disables)")
    parser.add_argument("--min-voxel-points", type=int, default=1,
                        help="minimum accumulated LiDAR hits required for a voxel to be published/saved")
    parser.add_argument("--camera-max-depth-m", type=float, default=30.0)
    parser.add_argument("--z-buffer-tolerance-m", type=float, default=0.25)
    parser.add_argument("--zbuf-dilate-px", type=int, default=0,
                        help="foreground z-buffer dilation radius in pixels (0 disables)")
    parser.add_argument("--boundary-erode-px", type=int, default=0,
                        help="semantic class transition erosion radius in pixels (0 disables)")
    parser.add_argument("--weight-ref-range-m", type=float, default=20.0,
                        help="range-dependent vote weight half-value distance in metres")
    parser.add_argument("--denoise-isolated", dest="denoise_isolated",
                        action="store_true", default=False,
                        help="remove isolated 3-D known-class salt-and-pepper voxels on reassembly/save")
    parser.add_argument("--no-denoise-isolated", dest="denoise_isolated",
                        action="store_false",
                        help="disable isolated 3-D voxel label denoising")
    parser.add_argument("--height-prior", dest="height_prior",
                        action="store_true", default=False,
                        help="suppress elevated ground/vehicle misclassifications using local ground height")
    parser.add_argument("--no-height-prior", dest="height_prior",
                        action="store_false",
                        help="disable local ground height prior")
    parser.add_argument("--filter-isolated-geometry", dest="filter_isolated_geometry",
                        action="store_true", default=False,
                        help="drop isolated single-hit stray geometry voxels on submap reassembly")
    parser.add_argument("--isolated-min-neighbors", type=int, default=3,
                        help="minimum coarse-grid 3x3x3 neighbours required to keep a 1-hit voxel")
    parser.add_argument("--isolated-coarse-scale", type=int, default=2,
                        help="coarse-grid cell factor for isolated-geometry filter (e.g. 3 at 0.05 m = 0.15 m)")
    parser.add_argument("--filter-underground-below-m", type=float, default=0.0,
                        help="drop voxels deeper than this many metres below local ground (0 disables)")
    parser.add_argument("--smooth-semantic-passes", type=int, default=0,
                        help="3-D neighbourhood smoothing passes for low-confidence boundary labels")
    parser.add_argument("--max-write-angular-vel-rad-s", type=float, default=0.0,
                        help="skip LiDAR map write above this body angular speed in rad/s (0 disables)")
    parser.add_argument("--max-write-tilt-deg", type=float, default=0.0,
                        help="skip LiDAR map write above this body pitch/roll tilt in degrees (0 disables)")
    parser.add_argument("--mask-dynamic-pose-topic", default="",
                        help="optional PoseStamped topic of a friendly ground agent to mask from static map writes")
    parser.add_argument("--mask-dynamic-radius-m", type=float, default=1.15,
                        help="horizontal exclusion radius around dynamic friendly agent in metres")
    parser.add_argument("--mask-dynamic-max-age-s", type=float, default=2.5,
                        help="maximum pose age before dynamic agent masking expires")
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--single-view-min-confidence", type=float, default=0.75)
    parser.add_argument("--max-gap-ms", type=float, default=220.0)
    parser.add_argument("--fusion-rate-hz", type=float, default=2.5)
    parser.add_argument("--publish-rate-hz", type=float, default=1.5)
    parser.add_argument("--pose-rate-hz", type=float, default=20.0,
                        help="max publish rate for /callis/live/uav_pose from odometry (Hz)")
    parser.add_argument("--viz-publish-interval-s", type=float, default=0.0,
                        help="minimum wall-time seconds between opt-in --viz-topic "
                             "PointCloud2 publishes (0 disables extra throttling)")
    parser.add_argument("--ugv-band-topic", default="",
                        help="optional full-resolution UGV height-band semantic topic (empty disables)")
    parser.add_argument("--ugv-band-z-min", type=float, default=-1.2,
                        help="minimum map Z for the opt-in UGV band export in metres")
    parser.add_argument("--ugv-band-z-max", type=float, default=2.3,
                        help="maximum map Z for the opt-in UGV band export in metres")
    parser.add_argument("--ugv-band-voxel-m", type=float, default=0.10,
                        help="UGV band dedup cube edge in metres (<=0 disables dedup)")
    parser.add_argument("--viz-topic", default="",
                        help="optional decimated or tiled RViz PointCloud2 topic (empty disables)")
    parser.add_argument("--viz-max-points", type=int, default=0,
                        help="max points for non-tiled opt-in viz topic (0 disables decimation)")
    parser.add_argument("--viz-tiled", action="store_true", default=False,
                        help="stream full-resolution 8 m x 8 m dirty tiles to --viz-topic with zero decimation")
    parser.add_argument("--viz-tile-rate-hz", type=float, default=4.0,
                        help="dirty-tile streaming timer frequency in Hz when --viz-tiled is enabled")
    parser.add_argument("--viz-tiles-per-tick", type=int, default=16,
                        help="maximum number of 8 m x 8 m tiles published per tick when --viz-tiled is enabled")
    parser.add_argument("--viz-style", choices=holo_viz_palette.VIZ_STYLES,
                        default="solid",
                        help="RViz color aesthetic for --viz-topic (solid, holo_semantic, holo_elevation)")
    parser.add_argument("--viz-z-min", type=float, default=-0.5,
                        help="lower level-Z bound (m) for holographic color modulation")
    parser.add_argument("--viz-z-max", type=float, default=12.0,
                        help="upper level-Z bound (m) for holographic color modulation")
    parser.add_argument("--viz-bead-spacing-m", type=float, default=4.0,
                        help="arc-length spacing (m) for glowing holographic trajectory beads")
    parser.add_argument("--map-frame", default="callis_map",
                        help="level parent frame for the static map -> camera_init TF")
    parser.add_argument("--publish-level-tf", dest="publish_level_tf",
                        action="store_true", default=True,
                        help="broadcast the latched level /tf_static (default)")
    parser.add_argument("--no-publish-level-tf", dest="publish_level_tf",
                        action="store_false",
                        help="do not broadcast the level transform")
    parser.add_argument("--ready-file", type=Path,
                        help="write this file once first Odometry and cloud arrive")
    parser.add_argument("--save-final-npz", type=Path,
                        help="save the incremental map on clean shutdown")
    parser.add_argument("--gnss-fusion", action="store_true", default=False,
                        help="consume LIO-GNSS pose-graph backend and reassemble keyframe semantic submaps")
    parser.add_argument("--gnss-odom-topic", default="/callis/lio_gnss/odometry",
                        help="corrected odometry topic from lio_gnss_fusion_node")
    parser.add_argument("--gnss-keyframes-topic", default="/callis/lio_gnss/keyframe_poses",
                        help="latched JSON optimized keyframe poses from lio_gnss_fusion_node")
    parser.add_argument("--gnss-stats-topic", default="/callis/lio_gnss/stats",
                        help="JSON diagnostics topic from lio_gnss_fusion_node (for lio_degraded gating)")
    parser.add_argument("--submap-keyframe-dist-m", type=float, default=3.0,
                        help="translation spacing for local semantic submap chunks")
    parser.add_argument("--submap-reassemble-threshold-m", type=float, default=0.35,
                        help="trigger online global submap reassembly when a keyframe shifts by at least this distance")
    parser.add_argument("--submap-reassemble-chunks", type=int, default=25,
                        help="also trigger async submap reassembly every N new submap chunks (0 disables)")
    parser.add_argument("--submap-reassemble-interval-s", type=float, default=45.0,
                        help="also trigger async submap reassembly after this many seconds with new chunks (0 disables)")
    parser.add_argument("--ugv-coop", action="store_true", default=False,
                        help="enable air-ground cooperative mapping from UGV registered LiDAR and RGB segmentation")
    parser.add_argument("--ugv-cloud-topic", default="/callis/ugv/registered_cloud",
                        help="gated UGV registered PointCloud2 topic in callis_map frame")
    parser.add_argument("--ugv-pose-topic", default="/callis/ugv/pose",
                        help="UGV PoseStamped topic in callis_map frame")
    parser.add_argument("--ugv-camera-info-topic", default="/ugv/rgb/camera_info",
                        help="UGV RGB CameraInfo topic")
    parser.add_argument("--ugv-class-topic", default="/ugv/semantic_segmentation/class_id",
                        help="UGV semantic segmentation mono8 class_id topic")
    parser.add_argument("--ugv-confidence-topic", default="/ugv/semantic_segmentation/confidence",
                        help="UGV semantic segmentation mono8 confidence topic")
    parser.add_argument("--ugv-source-weight", type=float, default=0.75,
                        help="prior semantic vote weight for UGV observations relative to UAV=1.0")
    parser.add_argument("--ugv-camera-max-depth-m", type=float, default=18.0,
                        help="maximum projection depth (m) for UGV RGB semantic fusion")
    parser.add_argument("--ugv-camera-xyz", default="0.34,0.0,0.34",
                        help="UGV camera link translation x,y,z (m) in base_link")
    parser.add_argument("--ugv-camera-rpy", default="0.0,0.08,0.0",
                        help="UGV camera link roll,pitch,yaw (rad) in base_link")
    parser.add_argument("--source-viz-topic", default="/callis/live/semantic_map_source_viz",
                        help="optional connection-gated UAV/UGV/Both source-colored PointCloud2 topic")
    parser.add_argument("--uav-prior-topic", default="/callis/live/uav_prior_tiles",
                        help="pure UAV-only 8 m tile stream for UGV ICP localization (zero self-pollution)")
    return parser


def _validate_args(parser, args):
    if not args.sensor_frames.is_file():
        parser.error(f"--sensor-frames does not exist: {args.sensor_frames}")
    if not args.class_config.is_file():
        parser.error(f"--class-config does not exist: {args.class_config}")
    if args.voxel_m <= 0.0:
        parser.error("--voxel-m must be positive")
    if args.scan_min_range_m < 0.0 or not math.isfinite(args.scan_min_range_m):
        parser.error("--scan-min-range-m must be non-negative")
    if args.scan_max_range_m < 0.0 or not math.isfinite(args.scan_max_range_m):
        parser.error("--scan-max-range-m must be non-negative")
    if args.scan_max_range_m > 0.0 and args.scan_max_range_m <= args.scan_min_range_m:
        parser.error("--scan-max-range-m must exceed --scan-min-range-m")
    if args.min_voxel_points < 1:
        parser.error("--min-voxel-points must be positive")
    if args.camera_max_depth_m <= 0.0:
        parser.error("--camera-max-depth-m must be positive")
    if args.z_buffer_tolerance_m < 0.0:
        parser.error("--z-buffer-tolerance-m must be non-negative")
    if args.zbuf_dilate_px < 0:
        parser.error("--zbuf-dilate-px must be non-negative")
    if args.boundary_erode_px < 0:
        parser.error("--boundary-erode-px must be non-negative")
    if args.weight_ref_range_m <= 0.0 or not math.isfinite(args.weight_ref_range_m):
        parser.error("--weight-ref-range-m must be a positive finite value")
    if args.min_views < 1:
        parser.error("--min-views must be positive")
    if not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be within [0, 1]")
    if not 0.0 <= args.single_view_min_confidence <= 1.0:
        parser.error("--single-view-min-confidence must be within [0, 1]")
    if args.max_gap_ms < 0.0:
        parser.error("--max-gap-ms must be non-negative")
    if args.fusion_rate_hz <= 0.0 or not math.isfinite(args.fusion_rate_hz):
        parser.error("--fusion-rate-hz must be a positive finite value")
    if args.publish_rate_hz <= 0.0 or not math.isfinite(args.publish_rate_hz):
        parser.error("--publish-rate-hz must be a positive finite value")
    if args.pose_rate_hz < 0.0 or not math.isfinite(args.pose_rate_hz):
        parser.error("--pose-rate-hz must be a non-negative finite value")
    if (not math.isfinite(args.viz_publish_interval_s)
            or args.viz_publish_interval_s < 0.0):
        parser.error("--viz-publish-interval-s must be a non-negative finite value")
    if not math.isfinite(args.ugv_band_z_min) or not math.isfinite(args.ugv_band_z_max):
        parser.error("--ugv-band-z-min/--ugv-band-z-max must be finite")
    if args.ugv_band_z_min > args.ugv_band_z_max:
        parser.error("--ugv-band-z-min must not exceed --ugv-band-z-max")
    if not math.isfinite(args.ugv_band_voxel_m) or args.ugv_band_voxel_m < 0.0:
        parser.error("--ugv-band-voxel-m must be non-negative and finite")
    if args.viz_max_points < 0:
        parser.error("--viz-max-points must be non-negative")
    if not math.isfinite(args.viz_tile_rate_hz) or args.viz_tile_rate_hz <= 0.0:
        parser.error("--viz-tile-rate-hz must be a positive finite value")
    if args.viz_tiles_per_tick < 1:
        parser.error("--viz-tiles-per-tick must be >= 1")
    if not math.isfinite(args.viz_z_min) or not math.isfinite(args.viz_z_max):
        parser.error("--viz-z-min/--viz-z-max must be finite")
    if args.viz_z_max <= args.viz_z_min:
        parser.error("--viz-z-max must exceed --viz-z-min")
    if not math.isfinite(args.viz_bead_spacing_m) or args.viz_bead_spacing_m <= 0.0:
        parser.error("--viz-bead-spacing-m must be a positive finite value")
    if not args.map_frame:
        parser.error("--map-frame must be a non-empty frame name")


def main(argv=None):
    parser = build_parser()
    raw_argv = sys.argv[1:] if argv is None else argv
    if any(argument in ("-h", "--help") for argument in raw_argv):
        parser.parse_args(raw_argv)
    try:
        import rospy
    except ModuleNotFoundError as error:
        print("live_semantic_fusion.py requires the Callis ROS environment: "
              f"missing {error.name}", file=sys.stderr)
        return 2
    if argv is None:
        raw_argv = rospy.myargv()[1:]
    args = parser.parse_args(raw_argv)
    _validate_args(parser, args)

    engine = LiveSemanticMapEngine(
        voxel_m=args.voxel_m,
        class_config=args.class_config,
        sensor_frames=args.sensor_frames,
        lidar_install=args.lidar_install,
        rgb_install=args.rgb_install,
        camera_max_depth_m=args.camera_max_depth_m,
        z_buffer_tolerance_m=args.z_buffer_tolerance_m,
        min_views=args.min_views,
        min_confidence=args.min_confidence,
        single_view_min_confidence=args.single_view_min_confidence,
        max_gap_ms=args.max_gap_ms,
        zbuf_dilate_px=args.zbuf_dilate_px,
        boundary_erode_px=args.boundary_erode_px,
        weight_ref_range_m=args.weight_ref_range_m,
        denoise_isolated=args.denoise_isolated,
        height_prior=args.height_prior,
        scan_min_range_m=args.scan_min_range_m,
        scan_max_range_m=args.scan_max_range_m,
        min_voxel_points=args.min_voxel_points,
    )
    rospy.init_node("callis_live_semantic_fusion")
    t_base_lidar = None
    if args.publish_level_tf and args.map_frame != FRAME_ID:
        t_base_lidar = load_base_lidar_transform(
            args.sensor_frames, args.lidar_install)
    node = LiveSemanticFusionNode(engine, args, rospy, t_base_lidar=t_base_lidar)
    rospy.loginfo(
        "Live semantic fusion ready: voxel=%.2f m, range=[%.1f, %.1f] m, "
        "min_voxel_pts=%d, %d classes, max_depth=%.1f m, zbuf_dilate=%d px, "
        "boundary_erode=%d px, weight_ref=%.1f m, denoise_isolated=%s, "
        "height_prior=%s, filter_isolated_geom=%s(nb>=%d), smooth_passes=%d, "
        "motion_gate=(omega<=%.2f rad/s, tilt<=%.1f deg), T_lidar_camera loaded from %s (%s/%s)",
        engine.voxel_m, engine.scan_min_range_m, engine.scan_max_range_m,
        engine.min_voxel_points, engine.num_classes,
        engine.camera_max_depth_m, engine.zbuf_dilate_px,
        engine.boundary_erode_px, engine.weight_ref_range_m,
        engine.denoise_isolated, engine.height_prior,
        bool(getattr(args, "filter_isolated_geometry", False)),
        int(getattr(args, "isolated_min_neighbors", 3)),
        int(getattr(args, "smooth_semantic_passes", 0)),
        float(getattr(args, "max_write_angular_vel_rad_s", 0.0)),
        float(getattr(args, "max_write_tilt_deg", 0.0)),
        args.sensor_frames, args.lidar_install, args.rgb_install)
    rospy.loginfo("Publishing /callis/live/{semantic_map,trajectory,uav_pose,stats} "
                  "in %s (gnss_fusion=%s)", node.output_frame_id, node.gnss_fusion)
    if node.ugv_band_topic:
        rospy.loginfo(
            "Opt-in UGV band export %s: z=[%.2f, %.2f] m, voxel=%.2f m",
            node.ugv_band_topic, node.ugv_band_z_min, node.ugv_band_z_max,
            node.ugv_band_voxel_m)
    if node.viz_topic:
        rospy.loginfo(
            "Opt-in RViz export %s: max_points=%d (0 keeps full resolution)",
            node.viz_topic, node.viz_max_points)
    if t_base_lidar is not None and not node.gnss_fusion:
        rospy.loginfo(
            "Level TF %s -> %s: t=%s, pitch=%.2f deg",
            args.map_frame, FRAME_ID,
            np.round(t_base_lidar[:3, 3], 4).tolist(),
            math.degrees(math.asin(max(-1.0, min(1.0, -t_base_lidar[2, 0])))))

    saved = [False]

    def save_final():
        if saved[0] or args.save_final_npz is None:
            return
        saved[0] = True
        node.stop_workers()
        with node.lock:
            if node.gnss_fusion and not engine.odom_diverged:
                needs_reassemble = (
                    node._reassemble_count == 0
                    or node._reassemble_pending
                    or node._submap_mutation_gen > node._last_reassemble_gen
                    or (
                        node.submap_store is not None
                        and node.submap_store.chunk_count > node._last_reassemble_chunk_count
                    )
                )
                if needs_reassemble:
                    node.reassemble_global_map(force=True)
            elif engine.denoise_isolated:
                engine.denoise_labels()
            engine.save_npz(args.save_final_npz, frame_id=node.output_frame_id)
            if node.trajectory:
                traj_csv = Path(args.save_final_npz).with_name("final_trajectory.csv")
                try:
                    with traj_csv.open("w", encoding="utf-8") as fh:
                        fh.write("stamp_s,lio_x_m,lio_y_m,lio_z_m\n")
                        for stamp_ns, p_xyz, _q in node.trajectory:
                            fh.write(
                                f"{int(stamp_ns) * 1e-9:.6f},{float(p_xyz[0]):.6f},"
                                f"{float(p_xyz[1]):.6f},{float(p_xyz[2]):.6f}\n"
                            )
                except Exception:
                    pass
        try:
            rospy.loginfo("Saved final semantic map to %s (frame=%s)",
                          args.save_final_npz, node.output_frame_id)
        except Exception:
            pass

    rospy.on_shutdown(save_final)

    def handle_sigterm(_signum, _frame):
        rospy.signal_shutdown("SIGTERM")

    previous_sigterm = signal.signal(signal.SIGTERM, handle_sigterm)
    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        node.stop_workers()
        save_final()
        for subscriber in node.subscribers:
            subscriber.unregister()
        node.fusion_timer.shutdown()
        node.publish_timer.shutdown()
        signal.signal(signal.SIGTERM, previous_sigterm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())