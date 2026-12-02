#!/usr/bin/env python3

import math
import threading

import numpy as np
import rospy
import tf.transformations as transformations
from gazebo_msgs.msg import LinkStates
from geometry_msgs.msg import PoseStamped, TransformStamped
from mavros_msgs.msg import ExtendedState, State
from tf2_ros import StaticTransformBroadcaster


class UavOdomAligner:
    def __init__(self):
        self.world_frame = rospy.get_param("~world_frame", "callis_map")
        self.odom_frame = rospy.get_param("~odom_frame", "uav/odom")
        self.link_name = rospy.get_param("~gazebo_link", "callis::base_link")
        self.sample_count = int(rospy.get_param("~sample_count", 20))
        self.stationary_duration = float(rospy.get_param("~stationary_duration", 1.0))
        self.position_tolerance = float(rospy.get_param("~position_tolerance", 0.01))
        self.angle_tolerance = math.radians(float(rospy.get_param("~angle_tolerance_deg", 2.0)))

        self.lock = threading.Lock()
        self.gazebo = None
        self.local = None
        self.state = None
        self.extended_state = None
        self.last_pose_stamp = None
        self.samples = []
        self.aligned = False
        self.broadcaster = StaticTransformBroadcaster()

        self.subscribers = [
            rospy.Subscriber("/gazebo/link_states", LinkStates, self._gazebo_callback, queue_size=1),
            rospy.Subscriber("/mavros/local_position/pose", PoseStamped, self._local_callback, queue_size=1),
            rospy.Subscriber("/mavros/state", State, self._state_callback, queue_size=1),
            rospy.Subscriber("/mavros/extended_state", ExtendedState, self._extended_state_callback, queue_size=1),
        ]
        self.timer = rospy.Timer(rospy.Duration(0.05), self._try_align, reset=True)

    def _gazebo_callback(self, msg):
        try:
            index = msg.name.index(self.link_name)
        except ValueError:
            with self.lock:
                self.gazebo = None
                self.samples.clear()
            return

        with self.lock:
            self.gazebo = (msg.pose[index], rospy.Time.now())

    def _local_callback(self, msg):
        with self.lock:
            self.local = (msg, rospy.Time.now())

    def _state_callback(self, msg):
        with self.lock:
            self.state = (msg, rospy.Time.now())
            if msg.armed or not msg.connected:
                self.samples.clear()

    def _extended_state_callback(self, msg):
        with self.lock:
            self.extended_state = (msg, rospy.Time.now())
            if msg.landed_state != ExtendedState.LANDED_STATE_ON_GROUND:
                self.samples.clear()

    @staticmethod
    def _position(pose):
        return np.array([pose.position.x, pose.position.y, pose.position.z])

    @staticmethod
    def _quaternion(pose):
        q = pose.orientation
        return np.array([q.x, q.y, q.z, q.w])

    @staticmethod
    def _fresh(message, now, limit):
        return message is not None and 0.0 <= (now - message[1]).to_sec() <= limit

    def _try_align(self, _event):
        with self.lock:
            if self.aligned:
                return

            now = rospy.Time.now()
            if not (
                self._fresh(self.gazebo, now, 0.5)
                and self._fresh(self.local, now, 0.5)
                and self._fresh(self.state, now, 3.0)
                and self._fresh(self.extended_state, now, 1.0)
                and self.state[0].connected
                and not self.state[0].armed
                and self.extended_state[0].landed_state == ExtendedState.LANDED_STATE_ON_GROUND
            ):
                self.samples.clear()
                return

            local_msg = self.local[0]
            stamp = local_msg.header.stamp
            if local_msg.header.frame_id != self.odom_frame or stamp == rospy.Time(0):
                self.samples.clear()
                return
            if self.last_pose_stamp is not None:
                if stamp == self.last_pose_stamp:
                    return
                if stamp < self.last_pose_stamp or (stamp - self.last_pose_stamp).to_sec() > 0.5:
                    self.samples.clear()
            self.last_pose_stamp = stamp

            world_pose = self.gazebo[0]
            world_position = self._position(world_pose)
            world_q = self._quaternion(world_pose)
            local_position = self._position(local_msg.pose)
            local_q = self._quaternion(local_msg.pose)
            if not all(np.isfinite(v).all() for v in (world_position, world_q, local_position, local_q)):
                self.samples.clear()
                return
            if np.linalg.norm(world_q) < 1e-6 or np.linalg.norm(local_q) < 1e-6:
                self.samples.clear()
                return
            world_q /= np.linalg.norm(world_q)
            local_q /= np.linalg.norm(local_q)

            # The body can vibrate against the ground while its pose stays fixed.
            # Reject motion over the sampling window rather than instantaneous twist.
            min_dot = math.cos(self.angle_tolerance / 2.0)
            if any(
                np.linalg.norm(world_position - sample[1]) > self.position_tolerance
                or abs(np.dot(world_q, sample[2])) < min_dot
                for sample in self.samples
            ):
                self.samples.clear()
            world_yaw = transformations.euler_from_quaternion(world_q)[2]
            odom_yaw = transformations.euler_from_quaternion(local_q)[2]
            self.samples.append((now, world_position, world_q, local_position, world_yaw - odom_yaw))

            if (
                len(self.samples) < self.sample_count
                or (now - self.samples[0][0]).to_sec() < self.stationary_duration
            ):
                return

            # Both world and PX4 ENU are gravity aligned. Align their headings
            # without turning an estimator roll/pitch offset into a tilted map.
            yaw_offsets = np.array([sample[4] for sample in self.samples])
            yaw = math.atan2(np.sin(yaw_offsets).mean(), np.cos(yaw_offsets).mean())
            q = transformations.quaternion_from_euler(0.0, 0.0, yaw)
            rotation = transformations.quaternion_matrix(q)[:3, :3]
            translation = np.median(
                [sample[1] - rotation @ sample[3] for sample in self.samples], axis=0
            )
            sample_count = len(self.samples)
            self.aligned = True

        transform = TransformStamped()
        transform.header.stamp = now
        transform.header.frame_id = self.world_frame
        transform.child_frame_id = self.odom_frame
        transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = (
            float(value) for value in translation
        )
        transform.transform.rotation.x, transform.transform.rotation.y, transform.transform.rotation.z, transform.transform.rotation.w = (
            float(value) for value in q
        )
        self.broadcaster.sendTransform(transform)
        rospy.loginfo(
            "Aligned %s -> %s at %.2f s from %d landed, disarmed pose samples: xyz=(%.3f, %.3f, %.3f)",
            self.world_frame,
            self.odom_frame,
            now.to_sec(),
            sample_count,
            *translation,
        )


if __name__ == "__main__":
    rospy.init_node("align_uav_odom")
    UavOdomAligner()
    rospy.spin()
