#!/usr/bin/env python3
"""Unit tests for callis_uav_local_planning (adapter, PX4 bridge, waypoint feeder)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pointcloud_odom_adapter as adapter  # noqa: E402
import super_px4_bridge as bridge  # noqa: E402
import super_waypoint_feeder as feeder  # noqa: E402


class TestSuperLocalPlanning(unittest.TestCase):
    def test_adapter_levels_tilted_lidar_and_applies_gnss_correction(self) -> None:
        t_bl = adapter.make_se3(
            adapter.rpy_to_rot(0.0, math.radians(20.0), 0.0),
            [0.0, 0.0, 0.085],
        )
        core = adapter.SuperTransformCore(t_base_lidar=t_bl, gnss_fusion=True)
        # Raw LIO at origin in camera_init
        self.assertIsNone(core.on_raw_lio([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]))
        # Fused GNSS pose places lidar at (10, 5, 7.085) with 20 deg pitch
        q_bl = adapter.rot_to_quat_xyzw(t_bl[:3, :3])
        p_base, q_base = core.on_fused_odom([10.0, 5.0, 7.085], q_bl)
        np.testing.assert_allclose(p_base, [10.0, 5.0, 7.0], atol=1e-6)
        np.testing.assert_allclose(q_base, [0.0, 0.0, 0.0, 1.0], atol=1e-6)

        pts_cam = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        pts_map = core.transform_cloud(pts_cam)
        np.testing.assert_allclose(pts_map[0], [10.0, 5.0, 7.085], atol=1e-5)

    def test_px4_bridge_takeoff_tracking_watchdog_and_land(self) -> None:
        core = bridge.SuperPx4BridgeCore(takeoff_altitude_m=7.0, cmd_watchdog_s=0.5)
        core.update_px4_state(connected=True, armed=False, mode="AUTO.LOITER")
        core.update_px4_pose([0.0, 0.0, 0.1], yaw_rad=0.0)
        core.update_super_odom([3.0, 0.0, 0.1])

        sp, mode, arm = core.step(1.0)
        self.assertEqual(core.state, "TAKEOFF")
        self.assertEqual(mode, "OFFBOARD")
        self.assertTrue(arm)
        self.assertAlmostEqual(sp.position[2], 7.0)

        # Simulate reaching 7 m in OFFBOARD armed
        core.update_px4_state(connected=True, armed=True, mode="OFFBOARD")
        core.update_px4_pose([0.0, 0.0, 7.0], yaw_rad=0.0)
        core.update_super_odom([3.0, 0.0, 7.0])
        sp, mode, arm = core.step(2.0)
        self.assertEqual(core.state, "HOVER_READY")
        self.assertTrue(core.ready_for_goals())

        # Receive a SUPER command at map (4, 2, 7.5) -> PX4 local (1, 2, 7.5)
        core.on_super_cmd(2.1, [4.0, 2.0, 7.5], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.2, 0.0)
        sp, _, _ = core.step(2.2)
        self.assertEqual(core.state, "TRACKING_SUPER")
        np.testing.assert_allclose(sp.position, [1.0, 2.0, 7.5], atol=1e-6)
        self.assertTrue(sp.use_vel_acc)

        # Watchdog triggers after >0.5 s without commands -> safe hover
        sp, _, _ = core.step(3.0)
        self.assertEqual(core.state, "HOVER_READY")
        self.assertTrue(core.watchdog_triggered)
        self.assertFalse(sp.use_vel_acc)

        # Trigger landing
        core.trigger_land()
        sp, mode, _ = core.step(3.5)
        self.assertEqual(core.state, "LANDING")
        self.assertEqual(mode, "AUTO.LAND")
        core.update_landed_state(1)
        core.update_px4_state(connected=True, armed=False, mode="AUTO.LAND")
        core.step(4.0)
        self.assertEqual(core.state, "DONE")

    def _make_hover_ready_bridge(self, **kwargs) -> bridge.SuperPx4BridgeCore:
        core = bridge.SuperPx4BridgeCore(
            takeoff_altitude_m=7.0,
            cmd_watchdog_s=0.5,
            **kwargs,
        )
        core.update_px4_state(connected=True, armed=False, mode="AUTO.LOITER")
        core.update_px4_pose([0.0, 0.0, 0.1], yaw_rad=0.0)
        core.update_super_odom([3.0, 0.0, 0.1])
        core.step(1.0)

        core.update_px4_state(connected=True, armed=True, mode="OFFBOARD")
        core.update_px4_pose([0.0, 0.0, 7.0], yaw_rad=0.0)
        core.update_super_odom([3.0, 0.0, 7.0])
        core.step(2.0)
        self.assertEqual(core.state, "HOVER_READY")
        return core

    def test_bridge_lio_degraded_enters_failsafe_and_hovers(self) -> None:
        core = self._make_hover_ready_bridge()
        core.update_lio_status(True, "fast_lio_diverged")

        sp, mode, arm = core.step(2.1)
        self.assertEqual(core.state, "FAILSAFE_HOVER")
        self.assertTrue(core.failsafe_triggered)
        self.assertIn("fast_lio_diverged", core.failsafe_reason or "")
        self.assertFalse(sp.use_vel_acc)
        np.testing.assert_allclose(sp.position, [0.0, 0.0, 7.0], atol=1e-9)
        self.assertIsNone(mode)
        self.assertFalse(arm)
        self.assertFalse(core.ready_for_goals())

        payload = core.state_payload()
        self.assertTrue(payload["failsafe_triggered"])
        self.assertTrue(payload["lio_degraded"])
        self.assertIsNotNone(payload["failsafe_reason"])

        # Fresh SUPER commands must be ignored while the bridge is in failsafe.
        core.on_super_cmd(2.2, [10.0, 2.0, 7.5], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.2, 0.0)
        sp, _, _ = core.step(2.3)
        self.assertEqual(core.state, "FAILSAFE_HOVER")
        self.assertFalse(sp.use_vel_acc)
        np.testing.assert_allclose(sp.position, [0.0, 0.0, 7.0], atol=1e-9)

    def test_bridge_odom_px4_mismatch_enters_failsafe(self) -> None:
        core = self._make_hover_ready_bridge()
        core.update_super_odom([6.2, 0.0, 7.0])  # map residual 3.2 m > 3.0 m

        sp, _, _ = core.step(2.1)
        self.assertEqual(core.state, "FAILSAFE_HOVER")
        self.assertTrue(core.failsafe_triggered)
        self.assertIn("mismatch", core.failsafe_reason or "")
        self.assertFalse(sp.use_vel_acc)
        np.testing.assert_allclose(sp.position, [0.0, 0.0, 7.0], atol=1e-9)

    def test_bridge_rejects_out_of_range_super_odom_z(self) -> None:
        core = self._make_hover_ready_bridge()
        core.update_super_odom([3.0, 0.0, 30.5])

        sp, _, _ = core.step(2.1)
        self.assertEqual(core.state, "FAILSAFE_HOVER")
        self.assertIn("z_out_of_range", core.failsafe_reason or "")
        self.assertFalse(sp.use_vel_acc)

    def test_bridge_rejects_command_position_jump(self) -> None:
        core = self._make_hover_ready_bridge()
        # Map (20, 0, 7) -> PX4 (17, 0, 7), which is 17 m from the current pose.
        core.on_super_cmd(2.1, [20.0, 0.0, 7.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0, 0.0)

        sp, _, _ = core.step(2.2)
        self.assertEqual(core.state, "FAILSAFE_HOVER")
        self.assertTrue(core.failsafe_triggered)
        self.assertIn("jump", core.failsafe_reason or "")
        self.assertFalse(sp.use_vel_acc)
        np.testing.assert_allclose(sp.position, [0.0, 0.0, 7.0], atol=1e-9)

    def _make_rotated_hover_ready_bridge(self) -> bridge.SuperPx4BridgeCore:
        """Build a hover-ready bridge whose SUPER frame is +90 deg from PX4."""
        core = bridge.SuperPx4BridgeCore(takeoff_altitude_m=7.0, cmd_watchdog_s=0.5)
        core.update_px4_state(connected=True, armed=False, mode="AUTO.LOITER")
        core.update_px4_pose([0.0, 0.0, 0.1], yaw_rad=0.0)
        core.update_super_odom([3.0, 0.0, 0.1], yaw_rad=math.pi / 2.0)
        core.step(1.0)

        core.update_px4_state(connected=True, armed=True, mode="OFFBOARD")
        core.update_px4_pose([0.0, 0.0, 7.0], yaw_rad=0.0)
        core.update_super_odom([3.0, 0.0, 7.0], yaw_rad=math.pi / 2.0)
        core.step(2.0)
        self.assertEqual(core.state, "HOVER_READY")
        return core

    def test_bridge_se2_yaw_offset_maps_command_and_vectors(self) -> None:
        core = self._make_rotated_hover_ready_bridge()
        self.assertAlmostEqual(core.yaw_offset, math.pi / 2.0, places=6)
        payload = core.state_payload()
        self.assertAlmostEqual(payload["yaw_offset_deg"], 90.0, places=4)

        cmd_yaw = math.pi / 2.0 + 0.3
        core.on_super_cmd(
            2.1,
            [4.0, 2.0, 7.5],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            cmd_yaw,
            0.0,
        )
        sp, _, _ = core.step(2.2)
        self.assertEqual(core.state, "TRACKING_SUPER")
        # Rz(-90 deg) @ [4, 2, 7.5] + [0, 3, 0] = [2, -1, 7.5]
        np.testing.assert_allclose(sp.position, [2.0, -1.0, 7.5], atol=1e-6)
        # Vectors are rotated but not translated.
        np.testing.assert_allclose(sp.velocity, [0.0, -1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(sp.acceleration, [1.0, 0.0, 0.0], atol=1e-6)
        # Yaw is de-rotated into the PX4 frame.
        self.assertAlmostEqual(sp.yaw, 0.3, places=6)

    def test_bridge_yaw_offset_wraps_across_pi(self) -> None:
        core = bridge.SuperPx4BridgeCore()
        core.update_px4_state(connected=True, armed=False, mode="AUTO.LOITER")
        core.update_px4_pose([0.0, 0.0, 0.0], yaw_rad=math.pi - 0.01)
        core.update_super_odom([0.0, 0.0, 0.0], yaw_rad=-math.pi + 0.01)
        core.step(1.0)
        # Raw difference is -2*pi + 0.02; wrapping yields +0.02 rad.
        self.assertAlmostEqual(core.yaw_offset, 0.02, places=6)
        self.assertLessEqual(abs(core.yaw_offset), math.pi)

    def test_bridge_residual_failsafe_under_rotated_frames(self) -> None:
        core = self._make_rotated_hover_ready_bridge()
        # Map (3, 3.2, 7) -> PX4 (3.2, 0, 7): residual 3.2 m > 3.0 m.
        core.update_super_odom([3.0, 3.2, 7.0], yaw_rad=math.pi / 2.0)
        sp, _, _ = core.step(2.1)
        self.assertEqual(core.state, "FAILSAFE_HOVER")
        self.assertTrue(core.failsafe_triggered)
        self.assertIn("mismatch", core.failsafe_reason or "")
        self.assertFalse(sp.use_vel_acc)
        np.testing.assert_allclose(sp.position, [0.0, 0.0, 7.0], atol=1e-9)

    def test_should_publish_vision_pose_gates_lio_and_z(self) -> None:
        core = bridge.SuperPx4BridgeCore(min_odom_z_m=-1.5, max_odom_z_m=30.0)
        self.assertFalse(core.should_publish_vision_pose())

        core.update_px4_pose([0.0, 0.0, 7.0], yaw_rad=0.0)
        core.update_super_odom([0.0, 0.0, 7.0])
        self.assertEqual(core.yaw_offset, 0.0)
        self.assertTrue(core.should_publish_vision_pose())

        core.update_lio_status(True, "fast_lio_diverged")
        self.assertFalse(core.should_publish_vision_pose())
        core.update_lio_status(False)
        self.assertTrue(core.should_publish_vision_pose())

        core.update_super_odom([0.0, 0.0, 30.5])
        self.assertFalse(core.should_publish_vision_pose())
        core.update_super_odom([0.0, 0.0, -2.0])
        self.assertFalse(core.should_publish_vision_pose())
        # Bounds are inclusive.
        core.update_super_odom([0.0, 0.0, 30.0])
        self.assertTrue(core.should_publish_vision_pose())
        core.update_super_odom([0.0, 0.0, -1.5])
        self.assertTrue(core.should_publish_vision_pose())

    def test_bridge_limits_velocity_and_acceleration_feedforward(self) -> None:
        core = self._make_hover_ready_bridge()
        core.on_super_cmd(
            2.1,
            [3.0, 0.0, 7.0],
            [10.0, 0.0, 0.0],
            [0.0, 20.0, 0.0],
            0.0,
            0.0,
        )
        cmd = core.last_super_cmd
        self.assertAlmostEqual(float(np.linalg.norm(cmd.velocity)), 4.5, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(cmd.acceleration)), 6.0, places=6)

        sp, _, _ = core.step(2.2)
        self.assertEqual(core.state, "TRACKING_SUPER")
        self.assertTrue(sp.use_vel_acc)
        self.assertAlmostEqual(float(np.linalg.norm(sp.velocity)), 4.5, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(sp.acceleration)), 6.0, places=6)

    def test_bridge_recovers_after_continuous_clear_window(self) -> None:
        core = self._make_hover_ready_bridge()
        core.update_lio_status(True, "fast_lio_diverged")
        core.step(2.1)
        self.assertEqual(core.state, "FAILSAFE_HOVER")

        core.update_lio_status(False)
        core.step(2.2)
        self.assertEqual(core.state, "FAILSAFE_HOVER")

        # Still short of recovery_hold_s = 3.0 s.
        core.step(5.1)
        self.assertEqual(core.state, "FAILSAFE_HOVER")

        # 2.2 + 3.0 = 5.2 s; 5.21 s clears the hold requirement.
        core.step(5.21)
        self.assertEqual(core.state, "HOVER_READY")
        self.assertTrue(core.ready_for_goals())

    def test_bridge_landing_has_priority_in_failsafe(self) -> None:
        core = self._make_hover_ready_bridge()
        core.update_lio_status(True, "fast_lio_diverged")
        core.step(2.1)
        self.assertEqual(core.state, "FAILSAFE_HOVER")

        core.trigger_land()
        sp, mode, arm = core.step(2.2)
        self.assertEqual(core.state, "LANDING")
        self.assertEqual(mode, "AUTO.LAND")
        self.assertFalse(arm)
        self.assertIsNone(sp)

    def test_waypoint_feeder_loads_relative_route(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "route.json"
            p.write_text(
                json.dumps(
                    {
                        "coordinates": "x/y offsets in metres from the takeoff position",
                        "altitude_m": 7.0,
                        "waypoints": [
                            {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                            {"x_m": 10.0, "y_m": -5.0, "yaw_deg": 90.0},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            wps = feeder.load_route_waypoints(p, default_altitude_m=7.0, origin_xy=(3.0, 1.0))
            self.assertEqual(len(wps), 2)
            self.assertAlmostEqual(wps[1][0], 13.0)
            self.assertAlmostEqual(wps[1][1], -4.0)
            self.assertAlmostEqual(wps[1][2], 7.0)
            self.assertAlmostEqual(wps[1][3], math.pi / 2.0, places=5)

    def test_bridge_disables_yaw_alignment_when_flag_false(self) -> None:
        core = bridge.SuperPx4BridgeCore(
            takeoff_altitude_m=7.0,
            enable_yaw_alignment=False,
        )
        core.update_px4_state(True, False, "POSCTL")
        core.update_px4_pose([0.0, 0.0, 0.1], 0.12)
        core.update_super_odom([3.0, 0.0, 0.1], yaw_rad=0.0)
        core.step(0.0)
        core.update_px4_state(True, True, "OFFBOARD")
        core.update_px4_pose([0.0, 0.0, 7.0], 0.12)
        core.update_super_odom([3.0, 0.0, 7.0], yaw_rad=0.0)
        core.step(1.0)
        self.assertEqual(core.state, "HOVER_READY")
        self.assertAlmostEqual(core.yaw_offset, 0.0, places=9)
        # Even 45 m away after GNSS ENU alignment, pure translation holds zero residual.
        core.update_px4_pose([45.0, 0.0, 7.0], 0.0)
        core.update_super_odom([48.0, 0.0, 7.0], yaw_rad=0.0)
        core.step(2.0)
        self.assertEqual(core.state, "HOVER_READY")


if __name__ == "__main__":
    unittest.main()

