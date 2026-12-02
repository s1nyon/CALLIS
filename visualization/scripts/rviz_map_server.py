#!/usr/bin/env python3
"""Publish existing Callis PLY maps and a FAST-LIO path for RViz bag replay."""

import bisect
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rosbag
import rospy
import tf.transformations as tft
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path as PathMessage
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "visualization.yaml"


def matrix_from_pose(p, q):
    transform = tft.quaternion_matrix(q)
    transform[:3, 3] = p
    return transform


def pose_from_message(pose):
    p = pose.position
    q = pose.orientation
    return np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])


def interpolate_pose(samples, stamps, target_ns, max_gap_ns, label):
    index = bisect.bisect_left(stamps, target_ns)
    if index < len(stamps) and stamps[index] == target_ns:
        return matrix_from_pose(*samples[target_ns])
    if not 0 < index < len(stamps):
        raise RuntimeError("{} has no samples around route anchor".format(label))
    before, after = stamps[index - 1], stamps[index]
    if after - before > max_gap_ns:
        raise RuntimeError("{} interpolation gap at route anchor is {:.3f}s".format(
            label, (after - before) * 1e-9))
    p0, q0 = samples[before]
    p1, q1 = samples[after]
    ratio = float(target_ns - before) / float(after - before)
    position = p0 + (p1 - p0) * ratio
    orientation = tft.quaternion_slerp(q0, q1, ratio)
    return matrix_from_pose(position, orientation)


def load_alignment(bag_path, config):
    events = {}
    odometry = {}
    static_transforms = {}
    odom_frame = None
    odom_child = None
    topics = [config["event_topic"], config["odometry_topic"],
              config["static_tf_topic"]]

    with rosbag.Bag(str(bag_path), "r") as bag:
        bag_start = bag.get_start_time()
        for topic, message, bag_stamp in bag.read_messages(topics=topics):
            if topic == config["event_topic"]:
                event = json.loads(message.data)
                events[event["event"]] = event
            elif topic == config["odometry_topic"]:
                stamp = message.header.stamp.to_nsec()
                odom_frame = message.header.frame_id.lstrip("/")
                odom_child = message.child_frame_id.lstrip("/")
                odometry[stamp] = pose_from_message(message.pose.pose)
            elif topic == config["static_tf_topic"]:
                for transform in message.transforms:
                    translation = transform.transform.translation
                    rotation = transform.transform.rotation
                    static_transforms[(transform.header.frame_id.lstrip("/"),
                                       transform.child_frame_id.lstrip("/"))] = matrix_from_pose(
                        [translation.x, translation.y, translation.z],
                        [rotation.x, rotation.y, rotation.z, rotation.w])

    required_events = (config["route_start_event"], config["route_end_event"],
                       config["anchor_event"])
    if any(event not in events for event in required_events):
        raise RuntimeError("Bag is missing required Callis route events: {}".format(
            ", ".join(name for name in required_events if name not in events)))
    if not odometry:
        raise RuntimeError("Bag must contain FAST-LIO /Odometry")
    if odom_frame != "camera_init" or odom_child != "body":
        raise RuntimeError("Expected FAST-LIO frame camera_init/body, got {}/{}".format(
            odom_frame, odom_child))

    route_start_ns = int(events[config["route_start_event"]]["stamp_ns"])
    route_end_ns = int(events[config["route_end_event"]]["stamp_ns"])
    anchor_ns = int(events[config["anchor_event"]]["stamp_ns"])
    if route_end_ns <= route_start_ns:
        raise RuntimeError("Route end event must follow route start event")

    body_lidar_key = ("uav/base_link", "uav/lidar_link")
    if body_lidar_key not in static_transforms:
        raise RuntimeError("Bag is missing the uav/base_link to uav/lidar_link static TF")
    t_base_lidar = static_transforms[body_lidar_key]
    odom_stamps = sorted(odometry)
    max_odom_gap = int(config["max_odometry_interpolation_gap_s"] * 1e9)
    max_truth_gap = int(config["max_truth_interpolation_gap_s"] * 1e9)

    truth = {}
    anchor_time = anchor_ns * 1e-9
    with rosbag.Bag(str(bag_path), "r") as bag:
        for _, message, bag_stamp in bag.read_messages(
                topics=[config["truth_topic"]],
                start_time=rospy.Time.from_sec(anchor_time - 1.0),
                end_time=rospy.Time.from_sec(anchor_time + 1.0)):
            try:
                index = message.name.index("callis::base_link")
            except ValueError:
                continue
            truth[bag_stamp.to_nsec()] = pose_from_message(message.pose[index])
    if not truth:
        raise RuntimeError("Bag has no Gazebo base pose near the route anchor")
    truth_stamps = sorted(truth)

    t_lio_body_anchor = interpolate_pose(
        odometry, odom_stamps, anchor_ns, max_odom_gap, "FAST-LIO odometry")
    t_world_base_anchor = interpolate_pose(
        truth, truth_stamps, anchor_ns, max_truth_gap, "Gazebo base pose")
    # This is the same single route-start frame alignment already used to create
    # the saved PLYs. The displayed path remains FAST-LIO /Odometry throughout.
    t_world_lio = t_world_base_anchor @ t_base_lidar @ np.linalg.inv(t_lio_body_anchor)

    return {
        "alignment": t_world_lio,
        "odom_frame": odom_frame,
        "route_start_ns": route_start_ns,
        "route_end_ns": route_end_ns,
        "bag_start_offset_s": route_start_ns * 1e-9 - bag_start,
        "route_duration_s": (route_end_ns - route_start_ns) * 1e-9,
        "alignment_method": "one fixed route-start FAST-LIO to map transform",
    }


def read_ascii_ply(path):
    properties = []
    vertex_count = None
    with Path(path).open("r", encoding="ascii") as stream:
        for line in stream:
            tokens = line.strip().split()
            if not tokens:
                continue
            if tokens[0] == "format" and tokens[1] != "ascii":
                raise RuntimeError("Only ASCII PLY files are supported: {}".format(path))
            if tokens[0] == "element" and tokens[1] == "vertex":
                vertex_count = int(tokens[2])
            elif tokens[0] == "property" and vertex_count is not None:
                properties.append(tokens[-1])
            elif tokens[0] == "end_header":
                break
        if vertex_count is None:
            raise RuntimeError("PLY has no vertex element: {}".format(path))
        values = np.loadtxt(stream, max_rows=vertex_count, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[0] != vertex_count:
        raise RuntimeError("PLY vertex count does not match its header: {}".format(path))
    indices = {name: index for index, name in enumerate(properties)}
    for name in ("x", "y", "z"):
        if name not in indices:
            raise RuntimeError("PLY lacks {} coordinate: {}".format(name, path))
    return values, indices


def semantic_schema(path):
    with Path(path).open("r", encoding="ascii") as stream:
        for line in stream:
            if line.startswith("comment semantic_schema="):
                return line.strip().split("=", 1)[1]
            if line.strip() == "end_header":
                break
    return None


def cloud_xyz(message):
    fields = {field.name: field for field in message.fields}
    if any(name not in fields or fields[name].datatype != PointField.FLOAT32
           for name in ("x", "y", "z")):
        raise RuntimeError("Registered cloud requires float32 x, y and z fields")
    endian = ">" if message.is_bigendian else "<"
    layout = np.dtype({
        "names": ["x", "y", "z"],
        "formats": [endian + "f4"] * 3,
        "offsets": [fields[name].offset for name in ("x", "y", "z")],
        "itemsize": message.point_step,
    })
    rows = np.ndarray((message.height, message.width), dtype=layout,
                      buffer=message.data,
                      strides=(message.row_step, message.point_step))
    xyz = np.column_stack([rows[name].reshape(-1) for name in ("x", "y", "z")])
    return xyz[np.isfinite(xyz).all(axis=1)].astype(np.float32, copy=False)


def make_cloud(values, indices, frame_id, semantic_labels=None,
               label_field="label", fallback_label_id=0):
    xyz = values[:, [indices["x"], indices["y"], indices["z"]]]
    valid = np.isfinite(xyz).all(axis=1)
    xyz = xyz[valid].astype("<f4", copy=False)
    if semantic_labels is not None:
        if label_field not in indices:
            raise RuntimeError("Semantic PLY does not contain label property '{}'".format(
                label_field))
        labels = np.rint(values[valid, indices[label_field]]).astype(np.uint32)
        specs = {int(label_id): spec for label_id, spec in semantic_labels.items()}
        fallback = specs.get(int(fallback_label_id))
        if fallback is None:
            raise RuntimeError("Unmapped semantic label id is missing from semantic_labels")
        fallback_rgb = fallback["rgb"]
        colors = np.broadcast_to(np.asarray(fallback_rgb, dtype=np.uint32),
                                 (len(labels), 3)).copy()
        for label_id, spec in specs.items():
            colors[labels == label_id] = np.asarray(spec["rgb"], dtype=np.uint32)
        rgb = ((colors[:, 0] << 16) | (colors[:, 1] << 8) | colors[:, 2]).astype("<u4")
        packed = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"),
                                           ("z", "<f4"), ("label", "<u4"),
                                           ("rgb", "<u4")])
        packed["x"], packed["y"], packed["z"] = xyz.T
        packed["label"] = labels
        packed["rgb"] = rgb
        data = packed.tobytes()
        fields = [PointField("x", 0, PointField.FLOAT32, 1),
                  PointField("y", 4, PointField.FLOAT32, 1),
                  PointField("z", 8, PointField.FLOAT32, 1),
                  PointField(label_field, 12, PointField.UINT32, 1),
                  PointField("rgb", 16, PointField.FLOAT32, 1)]
        point_step = 20
    else:
        data = xyz.tobytes()
        fields = [PointField("x", 0, PointField.FLOAT32, 1),
                  PointField("y", 4, PointField.FLOAT32, 1),
                  PointField("z", 8, PointField.FLOAT32, 1)]
        point_step = 12

    cloud = PointCloud2()
    cloud.header = Header(stamp=rospy.Time(0), frame_id=frame_id)
    cloud.height = 1
    cloud.width = len(xyz)
    cloud.fields = fields
    cloud.is_bigendian = False
    cloud.point_step = point_step
    cloud.row_step = point_step * len(xyz)
    cloud.data = data
    cloud.is_dense = True
    return cloud


class ProgressiveMap:
    """Build a bounded, voxel-deduplicated map from incoming registered scans."""

    def __init__(self, config, alignment, odom_frame, route_start_ns, route_end_ns):
        self.config = config
        self.frame_id = config["frame_id"]
        self.odom_frame = odom_frame
        self.alignment = alignment
        self.route_start_ns = route_start_ns
        self.route_end_ns = route_end_ns
        self.voxel_size = float(config.get("live_voxel_size_m", 0.05))
        self.publish_period = 1.0 / float(config.get("live_publish_rate_hz", 4.0))
        self.voxels = {}
        self.last_publish = 0.0
        self.dirty = False
        self.scan_count = 0
        self.lock = threading.RLock()
        self.publisher = rospy.Publisher(config["geometry_map_topic"], PointCloud2,
                                         queue_size=1, latch=True)
        self.subscriber = rospy.Subscriber(config["registered_cloud_topic"], PointCloud2,
                                           self.cloud_callback, queue_size=1000,
                                           buff_size=16 * 1024 * 1024,
                                           tcp_nodelay=True)
        self.timer = rospy.Timer(rospy.Duration(self.publish_period), self.timer_callback)
        rospy.set_param("/callis_visualization/map_point_count", 0)
        rospy.set_param("/callis_visualization/map_scan_count", 0)
        rospy.loginfo("Progressive map listening to %s at %.0f cm voxels (up to %.1f Hz)",
                      config["registered_cloud_topic"], self.voxel_size * 100,
                      1.0 / self.publish_period)

    def cloud_callback(self, message):
        stamp_ns = message.header.stamp.to_nsec()
        if not self.route_start_ns <= stamp_ns <= self.route_end_ns:
            return
        source_frame = message.header.frame_id.lstrip("/")
        if source_frame != self.odom_frame:
            rospy.logwarn_throttle(5.0, "Skipping registered cloud in unexpected frame %s (wanted %s)",
                                   source_frame, self.odom_frame)
            return
        try:
            xyz = cloud_xyz(message)
        except Exception as error:
            rospy.logerr_throttle(5.0, "Cannot decode registered cloud: %s", error)
            return
        if not len(xyz):
            return
        xyz = xyz @ self.alignment[:3, :3].T + self.alignment[:3, 3]
        keys, representative_indices = np.unique(
            np.floor(xyz / self.voxel_size).astype(np.int32),
            axis=0, return_index=True)
        points = xyz[representative_indices]
        added = 0
        with self.lock:
            for key, point in zip(keys, points):
                voxel = (int(key[0]), int(key[1]), int(key[2]))
                if voxel not in self.voxels:
                    self.voxels[voxel] = point
                    added += 1
            self.scan_count += 1
            self.dirty = self.dirty or added > 0
            should_publish = self.dirty and (
                self.last_publish == 0.0 or time.monotonic() - self.last_publish >= self.publish_period)
        if should_publish:
            self.publish()

    def timer_callback(self, _event):
        if self.dirty:
            self.publish()

    def publish(self):
        with self.lock:
            if not self.voxels or not self.dirty:
                return
            points = np.asarray(list(self.voxels.values()), dtype="<f4")
            self.last_publish = time.monotonic()
            self.dirty = False
            scan_count = self.scan_count
        message = PointCloud2()
        message.header = Header(stamp=rospy.Time.now(), frame_id=self.frame_id)
        message.height = 1
        message.width = len(points)
        message.fields = [PointField("x", 0, PointField.FLOAT32, 1),
                          PointField("y", 4, PointField.FLOAT32, 1),
                          PointField("z", 8, PointField.FLOAT32, 1)]
        message.is_bigendian = False
        message.point_step = 12
        message.row_step = 12 * len(points)
        message.data = points.tobytes()
        message.is_dense = True
        self.publisher.publish(message)
        rospy.set_param("/callis_visualization/map_point_count", len(points))
        rospy.set_param("/callis_visualization/map_scan_count", scan_count)


class ReplayPublisher:
    def __init__(self, config, alignment, map_mode="live"):
        self.config = config
        self.frame_id = config["frame_id"]
        self.odom_frame = alignment["odom_frame"]
        self.route_start_ns = alignment["route_start_ns"]
        self.route_end_ns = alignment["route_end_ns"]
        self.path = PathMessage()
        self.path.header.frame_id = self.odom_frame
        self.last_stamp_ns = None
        self.path_stamps = []
        rospy.set_param("/callis_visualization/replay_complete", False)
        rospy.set_param("/callis_visualization/path_pose_count", 0)

        self.path_pub = rospy.Publisher(config["path_topic"], PathMessage,
                                        queue_size=1, latch=True)
        self.pose_pub = rospy.Publisher(config["current_pose_topic"], Marker,
                                        queue_size=1, latch=True)
        self.start_pub = rospy.Publisher(config["start_marker_topic"], Marker,
                                         queue_size=1, latch=True)
        self.cloud_publishers = []

        transform = TransformStamped()
        transform.header.stamp = rospy.Time.now()
        transform.header.frame_id = self.frame_id
        transform.child_frame_id = self.odom_frame
        transform.transform.translation.x = float(alignment["alignment"][0, 3])
        transform.transform.translation.y = float(alignment["alignment"][1, 3])
        transform.transform.translation.z = float(alignment["alignment"][2, 3])
        q = tft.quaternion_from_matrix(alignment["alignment"])
        transform.transform.rotation.x = float(q[0])
        transform.transform.rotation.y = float(q[1])
        transform.transform.rotation.z = float(q[2])
        transform.transform.rotation.w = float(q[3])
        self.tf_broadcaster = StaticTransformBroadcaster()
        self.tf_broadcaster.sendTransform(transform)
        self.progressive_map = None
        if map_mode == "live":
            self.progressive_map = ProgressiveMap(
                config, alignment["alignment"], self.odom_frame,
                self.route_start_ns, self.route_end_ns)

        rospy.Subscriber(config["odometry_topic"], Odometry,
                         self.odometry_callback, queue_size=100)
        rospy.loginfo("Visualization map frame %s; FAST-LIO frame %s; route %.3f..%.3fs",
                      self.frame_id, self.odom_frame,
                      self.route_start_ns * 1e-9, self.route_end_ns * 1e-9)

    def publish_map(self, topic, cloud):
        publisher = rospy.Publisher(topic, PointCloud2, queue_size=1, latch=True)
        self.cloud_publishers.append(publisher)
        message = cloud
        message.header.stamp = rospy.Time.now()
        publisher.publish(message)
        rospy.loginfo("Published %d points on %s in %s", message.width,
                      topic, message.header.frame_id)

    def odometry_callback(self, message):
        stamp_ns = message.header.stamp.to_nsec()
        if self.last_stamp_ns is not None and stamp_ns < self.last_stamp_ns - 500_000_000:
            self.path.poses = []
            self.path_stamps = []
            self.last_stamp_ns = None
            rospy.set_param("/callis_visualization/replay_complete", False)
            rospy.set_param("/callis_visualization/path_pose_count", 0)
            rospy.loginfo("Bag time reset; cleared visualization path")
        if not self.route_start_ns <= stamp_ns <= self.route_end_ns:
            self.last_stamp_ns = stamp_ns
            return
        insertion = bisect.bisect_left(self.path_stamps, stamp_ns)
        if insertion < len(self.path_stamps) and self.path_stamps[insertion] == stamp_ns:
            return

        pose = PoseStamped()
        pose.header = message.header
        pose.header.frame_id = self.odom_frame
        pose.pose = message.pose.pose
        self.path_stamps.insert(insertion, stamp_ns)
        self.path.poses.insert(insertion, pose)
        self.path.header.stamp = self.path.poses[-1].header.stamp
        self.path_pub.publish(self.path)
        complete_threshold = self.route_end_ns - int(
            self.config["max_odometry_interpolation_gap_s"] * 1e9)
        if len(self.path.poses) == 1 or len(self.path.poses) % 100 == 0 or stamp_ns >= complete_threshold:
            rospy.set_param("/callis_visualization/path_pose_count", len(self.path.poses))
        if stamp_ns >= complete_threshold:
            rospy.set_param("/callis_visualization/replay_complete", True)

        marker = Marker()
        marker.header = message.header
        marker.header.frame_id = self.odom_frame
        marker.ns = "estimated_uav"
        marker.id = 0
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.pose = message.pose.pose
        marker.scale.x = 0.95
        marker.scale.y = 0.18
        marker.scale.z = 0.16
        current_color = self.config["palette"]["current_pose"]
        marker.color.r = current_color[0] / 255.0
        marker.color.g = current_color[1] / 255.0
        marker.color.b = current_color[2] / 255.0
        marker.color.a = 1.0
        marker.lifetime = rospy.Duration(0)
        self.pose_pub.publish(marker)

        if len(self.path.poses) == 1:
            start = Marker()
            start.header = message.header
            start.header.frame_id = self.odom_frame
            start.ns = "estimated_path"
            start.id = 0
            start.type = Marker.SPHERE
            start.action = Marker.ADD
            start.pose = pose.pose
            start.scale.x = start.scale.y = start.scale.z = 0.42
            start_color = self.config["palette"]["start_marker"]
            start.color.r = start_color[0] / 255.0
            start.color.g = start_color[1] / 255.0
            start.color.b = start_color[2] / 255.0
            start.color.a = 1.0
            start.lifetime = rospy.Duration(0)
            self.start_pub.publish(start)
        self.last_stamp_ns = stamp_ns


def main():
    rospy.init_node("callis_rviz_map_server")
    config = rospy.get_param("/callis_visualization")
    bag_path = Path(rospy.get_param("~bag"))
    view = rospy.get_param("~view", "geometry")
    map_mode = rospy.get_param("~map_mode", "live")
    geometry_path = Path(rospy.get_param("~geometry_ply"))
    semantic_path = Path(rospy.get_param("~semantic_ply"))
    semantic_scheme = rospy.get_param("~semantic_scheme", "auto")
    if map_mode not in ("live", "final"):
        raise RuntimeError("map_mode must be 'live' or 'final'")
    if not bag_path.is_file():
        raise RuntimeError("Bag does not exist: {}".format(bag_path))
    if map_mode == "final" and not geometry_path.is_file():
        raise RuntimeError("Geometry PLY does not exist: {}".format(geometry_path))
    if view == "semantic" and not semantic_path.is_file():
        raise RuntimeError("Semantic PLY does not exist: {}".format(semantic_path))

    alignment = load_alignment(bag_path, config)
    rospy.set_param("/callis_visualization/route_start_ns", str(alignment["route_start_ns"]))
    rospy.set_param("/callis_visualization/route_end_ns", str(alignment["route_end_ns"]))
    rospy.set_param("/callis_visualization/route_replay_start_offset_s",
                    alignment["bag_start_offset_s"])
    rospy.set_param("/callis_visualization/route_replay_duration_s",
                    alignment["route_duration_s"])
    rospy.set_param("/callis_visualization/alignment_method",
                    alignment["alignment_method"])

    publisher = ReplayPublisher(config, alignment, map_mode=map_mode)
    if map_mode == "final":
        values, indices = read_ascii_ply(geometry_path)
        geometry_cloud = make_cloud(values, indices, config["frame_id"])
        publisher.publish_map(config["geometry_map_topic"], geometry_cloud)

    if view == "semantic":
        values, indices = read_ascii_ply(semantic_path)
        schemes = config.get("semantic_schemes", {})
        if semantic_scheme == "auto":
            semantic_scheme = ("callis_semantic_classes_v1"
                               if semantic_schema(semantic_path) == "callis_semantic_classes_v1"
                               else "legacy_binary")
        if semantic_scheme == "legacy_binary":
            labels = config["semantic_labels"]
        elif semantic_scheme in schemes:
            labels = schemes[semantic_scheme]
        else:
            choices = ", ".join(sorted(["legacy_binary"] + list(schemes)))
            raise RuntimeError("Unknown semantic scheme '{}'; choose auto or {}".format(
                semantic_scheme, choices))
        semantic_cloud = make_cloud(values, indices, config["frame_id"],
                                    semantic_labels=labels,
                                    label_field=config.get("semantic_label_field", "label"),
                                    fallback_label_id=config.get(
                                        "unmapped_semantic_label_id", 0))
        publisher.publish_map(config["semantic_map_topic"], semantic_cloud)
        rospy.loginfo("Semantic PLY %s uses palette %s", semantic_path, semantic_scheme)

    rospy.spin()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.stderr.write("rviz_map_server: {}\n".format(error))
        raise
