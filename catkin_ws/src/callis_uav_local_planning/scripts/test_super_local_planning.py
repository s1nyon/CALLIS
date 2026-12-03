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

        # Receive a SUPER command at map (10, 2, 7.5) -> PX4 local (7, 2, 7.5)
        core.on_super_cmd(2.1, [10.0, 2.0, 7.5], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.2, 0.0)
        sp, _, _ = core.step(2.2)
        self.assertEqual(core.state, "TRACKING_SUPER")
        np.testing.assert_allclose(sp.position, [7.0, 2.0, 7.5], atol=1e-6)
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


if __name__ == "__main__":
    unittest.main()
