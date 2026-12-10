#!/usr/bin/env python3
"""Simulated 3.3.3.2 RTK GNSS + dual-antenna heading ROS node for Callis v2.0.

Reads independent Gazebo ground-truth link pose (`callis::base_link`) and runs
:class:`callis_sim.rtk_gnss_model.RtkGnssSimulator` at the profile's rate (>1 Hz,
default 10 Hz) to publish:
  - /uav/gnss/rtk_fix    (sensor_msgs/NavSatFix)
  - /uav/gnss/enu_pose   (geometry_msgs/PoseWithCovarianceStamped)
  - /uav/gnss/heading    (geometry_msgs/QuaternionStamped)
  - /uav/gnss/velocity   (geometry_msgs/TwistWithCovarianceStamped)
  - /uav/truth/pose      (geometry_msgs/PoseStamped, evaluation truth ONLY)
"""

import json
from pathlib import Path
import sys
import threading

import numpy as np
import rospy
from gazebo_msgs.msg import LinkStates
from geometry_msgs.msg import (
    PoseStamped,
    PoseWithCovarianceStamped,
    QuaternionStamped,
    TwistWithCovarianceStamped,
)
from sensor_msgs.msg import NavSatFix, NavSatStatus

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from callis_sim.rtk_gnss_model import RtkGnssSimulator  # noqa: E402


class AerialRtkGnssNode:
    def __init__(self) -> None:
        sensor_frames_path = Path(
            rospy.get_param(
                "~sensor_frames",
                str(Path(__file__).resolve().parents[1] / "config" / "sensor_frames_high_alt.json"),
            )
        )
        frames = json.loads(sensor_frames_path.read_text(encoding="utf-8"))
        gnss_cfg = frames["gnss"]

        self.gazebo_link = str(rospy.get_param("~gazebo_link", "callis::base_link"))
        self.map_frame = str(rospy.get_param("~map_frame", "callis_map"))
        self.profile_name = str(
            rospy.get_param("~profile", gnss_cfg.get("default_profile", "rtk_fix"))
        )
        self.seed = int(rospy.get_param("~seed", 42))
        origin_lla = tuple(float(v) for v in rospy.get_param("~origin_lla", gnss_cfg["origin_lla"]))
        primary_arm = tuple(float(v) for v in gnss_cfg["primary_antenna_base_xyz"])
        secondary_arm = tuple(float(v) for v in gnss_cfg["secondary_antenna_base_xyz"])

        self.sim = RtkGnssSimulator(
            profile_name=self.profile_name,
            origin_lla=origin_lla,
            lever_arm_base_xyz=primary_arm,
            secondary_antenna_base_xyz=secondary_arm,
            seed=self.seed,
        )
        self.rate_hz = float(rospy.get_param("~rate_hz", self.sim.profile.rate_hz))
        self.truth_rate_hz = float(rospy.get_param("~truth_rate_hz", 50.0))

        self._lock = threading.Lock()
        self._latest = None
        self._link_idx = None
        self._last_gnss_s = -1.0
        self._last_truth_s = -1.0

        self.pub_fix = rospy.Publisher("/uav/gnss/rtk_fix", NavSatFix, queue_size=20)
        self.pub_enu = rospy.Publisher("/uav/gnss/enu_pose", PoseWithCovarianceStamped, queue_size=20)
        self.pub_hdg = rospy.Publisher("/uav/gnss/heading", QuaternionStamped, queue_size=20)
        self.pub_vel = rospy.Publisher("/uav/gnss/velocity", TwistWithCovarianceStamped, queue_size=20)
        self.pub_truth = rospy.Publisher("/uav/truth/pose", PoseStamped, queue_size=50)

        self.sub = rospy.Subscriber(
            "/gazebo/link_states", LinkStates, self._on_link_states, queue_size=5
        )
        rospy.loginfo(
            "aerial_rtk_gnss_node ready: profile=%s rate=%.1f Hz link=%s lever_arm=%s",
            self.profile_name,
            self.rate_hz,
            self.gazebo_link,
            primary_arm,
        )

    def _on_link_states(self, msg: LinkStates) -> None:
        idx = self._link_idx
        if idx is None or idx >= len(msg.name) or msg.name[idx] != self.gazebo_link:
            try:
                idx = msg.name.index(self.gazebo_link)
            except ValueError:
                return
            self._link_idx = idx

        stamp = rospy.Time.now()
        now_s = stamp.to_sec()
        if now_s <= 0.0:
            return

        pose = msg.pose[idx]
        twist = msg.twist[idx]

        # Independent Gazebo ground-truth pose for 4.2 evaluation (separate topic)
        if now_s - self._last_truth_s >= (1.0 / self.truth_rate_hz) - 1e-4:
            self._last_truth_s = now_s
            truth_msg = PoseStamped()
            truth_msg.header.stamp = stamp
            truth_msg.header.frame_id = self.map_frame
            truth_msg.pose = pose
            self.pub_truth.publish(truth_msg)

        # Simulated RTK GNSS + dual-antenna heading measurement at configured rate (>1 Hz)
        if now_s - self._last_gnss_s < (1.0 / self.rate_hz) - 1e-4:
            return
        self._last_gnss_s = now_s

        p_enu = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=np.float64)
        q_xyzw = np.array(
            [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w],
            dtype=np.float64,
        )
        v_enu = np.array([twist.linear.x, twist.linear.y, twist.linear.z], dtype=np.float64)
        w_world = np.array([twist.angular.x, twist.angular.y, twist.angular.z], dtype=np.float64)
        R_eb = self.sim.quaternion_to_rotation_matrix(q_xyzw)
        w_body = R_eb.T @ w_world

        meas = self.sim.simulate_measurement(
            stamp_s=now_s,
            base_pos_enu=p_enu,
            base_quat_xyzw=q_xyzw,
            base_vel_enu=v_enu,
            base_ang_vel_body=w_body,
        )

        # 1. NavSatFix
        fix = NavSatFix()
        fix.header.stamp = stamp
        fix.header.frame_id = "uav/gnss_primary_link"
        fix.status.status = int(meas["fix_status"])
        fix.status.service = (
            NavSatStatus.SERVICE_GPS
            | NavSatStatus.SERVICE_GLONASS
            | NavSatStatus.SERVICE_COMPASS
            | NavSatStatus.SERVICE_GALILEO
        )
        lat, lon, alt = meas["wgs84"]
        fix.latitude = float(lat)
        fix.longitude = float(lon)
        fix.altitude = float(alt)
        fix.position_covariance = [float(c) for c in meas["pos_cov_9"]]
        fix.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        self.pub_fix.publish(fix)

        # 2. Dual-antenna heading
        hdg = QuaternionStamped()
        hdg.header.stamp = stamp
        hdg.header.frame_id = self.map_frame
        hq = meas["heading_quat_xyzw"]
        hdg.quaternion.x = float(hq[0])
        hdg.quaternion.y = float(hq[1])
        hdg.quaternion.z = float(hq[2])
        hdg.quaternion.w = float(hq[3])
        self.pub_hdg.publish(hdg)

        # 3. Local ENU antenna pose + heading with 6x6 covariance
        ep = PoseWithCovarianceStamped()
        ep.header.stamp = stamp
        ep.header.frame_id = self.map_frame
        enu = meas["enu_pos"]
        ep.pose.pose.position.x = float(enu[0])
        ep.pose.pose.position.y = float(enu[1])
        ep.pose.pose.position.z = float(enu[2])
        ep.pose.pose.orientation = hdg.quaternion
        cov = [0.0] * 36
        cov9 = meas["pos_cov_9"]
        cov[0] = float(cov9[0])
        cov[7] = float(cov9[4])
        cov[14] = float(cov9[8])
        cov[21] = 1e6  # roll unobserved by GNSS
        cov[28] = 1e6  # pitch unobserved by GNSS
        cov[35] = float(meas["heading_var_rad2"])
        ep.pose.covariance = cov
        self.pub_enu.publish(ep)

        # 4. GNSS Doppler ENU velocity
        vel = TwistWithCovarianceStamped()
        vel.header.stamp = stamp
        vel.header.frame_id = self.map_frame
        ev = meas["enu_vel"]
        vel.twist.twist.linear.x = float(ev[0])
        vel.twist.twist.linear.y = float(ev[1])
        vel.twist.twist.linear.z = float(ev[2])
        vcov = [0.0] * 36
        vvar = float(self.sim.profile.vel_std_mps) ** 2
        vcov[0] = vvar
        vcov[7] = vvar
        vcov[14] = vvar
        vel.twist.covariance = vcov
        self.pub_vel.publish(vel)


def main() -> int:
    rospy.init_node("aerial_rtk_gnss_node", anonymous=False)
    AerialRtkGnssNode()
    rospy.spin()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
