#!/usr/bin/env python3
"""Bridge Gazebo PointCloud2 scans into livox_ros_driver/CustomMsg for FAST-LIO2."""

from __future__ import annotations

import numpy as np
import rospy
from livox_ros_driver.msg import CustomMsg, CustomPoint
from sensor_msgs.msg import PointCloud2


_FIELD_FLOAT32 = 7


def _unpack_xyz(msg: PointCloud2) -> np.ndarray:
    count = int(msg.width) * int(msg.height)
    if count <= 0 or msg.point_step < 12 or not msg.data:
        return np.empty((0, 3), dtype=np.float32)

    offsets = {}
    for field in msg.fields:
        if field.name in ("x", "y", "z") and field.datatype == _FIELD_FLOAT32:
            offsets[field.name] = int(field.offset)
    if len(offsets) < 3:
        return np.empty((0, 3), dtype=np.float32)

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
    return xyz


class LivoxTimedBridge:
    def __init__(self) -> None:
        self.input_topic = rospy.get_param("~input_topic", "/uav/lidar/points")
        self.output_topic = rospy.get_param("~output_topic", "/uav/lidar/points_custom")
        self.min_range_m = float(rospy.get_param("~self_return_min_range_m", 0.5))
        self.scan_period_ns = int(float(rospy.get_param("~scan_period_s", 0.1)) * 1e9)
        self.scan_lines = int(rospy.get_param("~scan_lines", 4))
        self.pub = rospy.Publisher(self.output_topic, CustomMsg, queue_size=10)
        self.sub = rospy.Subscriber(
            self.input_topic,
            PointCloud2,
            self.callback,
            queue_size=10,
            buff_size=2**23,
            tcp_nodelay=True,
        )
        rospy.loginfo(
            "Livox timed bridge ready: %s -> %s (min_range=%.2f m)",
            self.input_topic,
            self.output_topic,
            self.min_range_m,
        )

    def callback(self, msg: PointCloud2) -> None:
        xyz = _unpack_xyz(msg)
        if len(xyz) == 0:
            return
        finite_mask = np.isfinite(xyz).all(axis=1)
        if self.min_range_m > 0.0:
            r2 = np.sum(xyz * xyz, axis=1)
            valid = finite_mask & (r2 >= self.min_range_m * self.min_range_m)
        else:
            valid = finite_mask
        xyz = xyz[valid]
        n = len(xyz)
        if n == 0:
            return

        out = CustomMsg()
        out.header = msg.header
        out.timebase = msg.header.stamp.to_nsec()
        out.point_num = n
        out.lidar_id = 0
        out.rsvd = [0, 0, 0]

        denom = max(n - 1, 1)
        dt_step = self.scan_period_ns / float(denom)
        xs = xyz[:, 0].tolist()
        ys = xyz[:, 1].tolist()
        zs = xyz[:, 2].tolist()
        lines = self.scan_lines
        out.points = [
            CustomPoint(
                offset_time=int(i * dt_step),
                x=xs[i],
                y=ys[i],
                z=zs[i],
                reflectivity=100,
                tag=0x10,
                line=i % lines,
            )
            for i in range(n)
        ]
        self.pub.publish(out)


def main() -> None:
    rospy.init_node("callis_livox_timed_bridge", anonymous=False)
    LivoxTimedBridge()
    rospy.spin()


if __name__ == "__main__":
    main()
