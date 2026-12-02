#!/usr/bin/env python3
"""3.3.3.2 Realistic Payload IMU ROS Node (wraps PayloadImuSimulator).

Subscribes to raw Gazebo IMU (/uav/payload/imu_raw @ 250 Hz), applies realistic
surveying-grade gyro/accel turn-on biases (within +/-1 deg/s and +/-20 mg),
random walks, white noise, and Gauss-Markov attitude drift (default: Zenmuse L2
real-time 0.05 deg Roll/Pitch, 0.20 deg Yaw), and republishes on /uav/payload/imu.
"""

from pathlib import Path
import sys

import numpy as np
import rospy
from sensor_msgs.msg import Imu

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from callis_sim.payload_imu_model import PayloadImuSimulator  # noqa: E402


class AerialPayloadImuNode:
    def __init__(self) -> None:
        self.profile_name = str(rospy.get_param("~profile", "l2_realtime"))
        self.seed = int(rospy.get_param("~seed", 42))
        self.input_topic = str(rospy.get_param("~input_topic", "/uav/payload/imu_raw"))
        self.output_topic = str(rospy.get_param("~output_topic", "/uav/payload/imu"))

        self.sim = PayloadImuSimulator(profile_name=self.profile_name, seed=self.seed)
        self.pub = rospy.Publisher(self.output_topic, Imu, queue_size=50)
        self.sub = rospy.Subscriber(self.input_topic, Imu, self._on_raw_imu, queue_size=50)

        rospy.loginfo(
            "aerial_payload_imu_node ready: profile=%s (%s -> %s, within_3_3_3_2=%s)",
            self.profile_name,
            self.input_topic,
            self.output_topic,
            self.sim.is_within_3_3_3_2_spec(),
        )

    def _on_raw_imu(self, msg: Imu) -> None:
        stamp_s = msg.header.stamp.to_sec()
        if stamp_s <= 0.0:
            stamp_s = rospy.Time.now().to_sec()

        true_q = np.array(
            [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w],
            dtype=np.float64,
        )
        true_w = np.array(
            [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z],
            dtype=np.float64,
        )
        true_a = np.array(
            [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z],
            dtype=np.float64,
        )

        out = self.sim.simulate_sample(stamp_s, true_q, true_w, true_a)

        pub_msg = Imu()
        pub_msg.header = msg.header
        pub_msg.header.frame_id = "uav/payload_imu_link"
        q = out["quat_xyzw"]
        pub_msg.orientation.x = float(q[0])
        pub_msg.orientation.y = float(q[1])
        pub_msg.orientation.z = float(q[2])
        pub_msg.orientation.w = float(q[3])
        pub_msg.orientation_covariance = [float(v) for v in out["orient_cov_9"]]

        w = out["ang_vel_rad_s"]
        pub_msg.angular_velocity.x = float(w[0])
        pub_msg.angular_velocity.y = float(w[1])
        pub_msg.angular_velocity.z = float(w[2])
        pub_msg.angular_velocity_covariance = [float(v) for v in out["ang_vel_cov_9"]]

        a = out["lin_acc_m_s2"]
        pub_msg.linear_acceleration.x = float(a[0])
        pub_msg.linear_acceleration.y = float(a[1])
        pub_msg.linear_acceleration.z = float(a[2])
        pub_msg.linear_acceleration_covariance = [float(v) for v in out["lin_acc_cov_9"]]

        self.pub.publish(pub_msg)


def main() -> int:
    rospy.init_node("aerial_payload_imu_node", anonymous=False)
    AerialPayloadImuNode()
    rospy.spin()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
