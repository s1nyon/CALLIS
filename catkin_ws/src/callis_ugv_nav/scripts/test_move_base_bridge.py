#!/usr/bin/env python3
"""Unit tests for the ROS-free move_base mission bridge.

Run directly (no ROS environment, no catkin build required)::

    python3 test_move_base_bridge.py
    # or
    python3 -m unittest test_move_base_bridge -v
"""

from __future__ import annotations

import json
import math
import os
import sys
import unittest

# Allow running this file directly from the scripts directory without
# installing the package or sourcing a ROS workspace.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import move_base_bridge as bridge_module  # noqa: E402
from move_base_bridge import (  # noqa: E402
    BridgeAction,
    MoveBaseBridgeConfig,
    MoveBaseMissionBridge,
    map_semantic_cell_to_cost,
)


class ConfigAndActionTests(unittest.TestCase):
    def test_config_defaults(self) -> None:
        cfg = MoveBaseBridgeConfig()
        self.assertAlmostEqual(cfg.goal_tolerance_m, 0.65)
        self.assertAlmostEqual(cfg.live_road_wait_timeout_s, 35.0)
        self.assertEqual(cfg.min_initial_road_cells, 80)
        self.assertAlmostEqual(cfg.goal_redispatch_dist_m, 0.50)
        self.assertEqual(cfg.max_goal_retries, 3)
        self.assertAlmostEqual(cfg.retry_backoff_s, 3.0)
        self.assertEqual(cfg.map_frame, "callis_map")

    def test_action_defaults(self) -> None:
        action = BridgeAction()
        self.assertIsNone(action.send_goal_xyyaw)
        self.assertFalse(action.cancel_goal)
        self.assertEqual(action.state, "IDLE")
        self.assertEqual(action.reason, "")

    def test_module_has_no_rospy_dependency(self) -> None:
        self.assertNotIn("rospy", bridge_module.__dict__)

    def test_invalid_goal_is_rejected(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        with self.assertRaises(ValueError):
            bridge.set_goal((float("nan"), 0.0))
        with self.assertRaises(ValueError):
            bridge.set_goal((1.0,))


class StaticMapDispatchTests(unittest.TestCase):
    def test_static_map_dispatches_immediately(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.set_goal((10.0, 5.0), description="static", now_s=0.0)

        self.assertEqual(bridge.state, "NAVIGATING")
        self.assertTrue(bridge.pending_dispatch)
        self.assertEqual(bridge.goal_xy, (10.0, 5.0))
        self.assertEqual(bridge.goal_description, "static")

        action = bridge.step((0.0, 0.0, 0.0), 0.1)
        self.assertEqual(action.state, "NAVIGATING")
        self.assertFalse(action.cancel_goal)
        self.assertIsNotNone(action.send_goal_xyyaw)
        gx, gy, yaw = action.send_goal_xyyaw
        self.assertAlmostEqual(gx, 10.0)
        self.assertAlmostEqual(gy, 5.0)
        self.assertAlmostEqual(yaw, math.atan2(5.0, 10.0))
        self.assertFalse(bridge.pending_dispatch)
        self.assertEqual(bridge.dispatch_count, 1)

    def test_dispatch_without_pose_uses_zero_heading(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.set_goal((3.0, -4.0))
        action = bridge.step(None, 1.0)
        self.assertEqual(action.send_goal_xyyaw, (3.0, -4.0, 0.0))
        self.assertIsNone(bridge.start_xy)

    def test_start_pose_recorded_on_first_valid_pose(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.step((1.0, 2.0, 0.5), 0.0)
        self.assertEqual(bridge.start_xy, (1.0, 2.0))
        bridge.set_goal((5.0, 5.0))
        bridge.step((3.0, 4.0, 0.0), 0.1)
        # Start stays at the first valid pose, not the goal-set pose.
        self.assertEqual(bridge.start_xy, (1.0, 2.0))

    def test_invalid_pose_is_ignored_but_goal_still_dispatches(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.set_goal((2.0, 0.0))
        action = bridge.step((float("nan"), 0.0, 0.0), 1.0)
        self.assertEqual(action.send_goal_xyyaw, (2.0, 0.0, 0.0))
        self.assertIsNone(bridge.start_xy)

    def test_live_map_with_enough_road_dispatches_immediately(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=False)
        bridge.update_map_summary(80, 500, 1)
        bridge.set_goal((6.0, 0.0))
        self.assertEqual(bridge.state, "NAVIGATING")
        action = bridge.step((0.0, 0.0, 0.0), 1.0)
        self.assertEqual(action.send_goal_xyyaw, (6.0, 0.0, 0.0))


class LiveMapGateTests(unittest.TestCase):
    def test_waits_until_road_threshold_then_dispatches(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=False)
        bridge.set_goal((10.0, 0.0), now_s=100.0)
        self.assertEqual(bridge.state, "WAITING_MAP")
        self.assertEqual(bridge.wait_started_s, 100.0)

        action = bridge.step((0.0, 0.0, 0.0), 101.0)
        self.assertEqual(action.state, "WAITING_MAP")
        self.assertIsNone(action.send_goal_xyyaw)

        bridge.update_map_summary(79, 1000, 1)
        self.assertEqual(bridge.state, "WAITING_MAP")
        action = bridge.step((0.0, 0.0, 0.0), 102.0)
        self.assertIsNone(action.send_goal_xyyaw)

        bridge.update_map_summary(80, 1200, 2)
        self.assertEqual(bridge.state, "NAVIGATING")
        self.assertTrue(bridge.pending_dispatch)
        self.assertEqual(bridge.reason, "road_map_ready")

        action = bridge.step((0.0, 0.0, 0.0), 103.0)
        self.assertEqual(action.send_goal_xyyaw, (10.0, 0.0, 0.0))

    def test_map_summary_tracks_counts_and_revision(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=False)
        bridge.update_map_summary(12, 345, 7)
        self.assertEqual(bridge.road_cell_count, 12)
        self.assertEqual(bridge.total_known_cells, 345)
        self.assertEqual(bridge.map_revision, 7)
        bridge.update_map_summary(-4, -9, 8)
        self.assertEqual(bridge.road_cell_count, 0)
        self.assertEqual(bridge.total_known_cells, 0)
        self.assertEqual(bridge.map_revision, 8)

    def test_live_road_wait_timeout_falls_back_to_dispatch(self) -> None:
        cfg = MoveBaseBridgeConfig(live_road_wait_timeout_s=2.0)
        bridge = MoveBaseMissionBridge(config=cfg, static_map_loaded=False)
        bridge.set_goal((5.0, 0.0), now_s=10.0)

        action = bridge.step((0.0, 0.0, 0.0), 11.999)
        self.assertEqual(action.state, "WAITING_MAP")
        self.assertIsNone(action.send_goal_xyyaw)

        action = bridge.step((0.0, 0.0, 0.0), 12.0)
        self.assertEqual(action.state, "NAVIGATING")
        self.assertEqual(action.reason, "live_road_wait_timeout_fallback")
        self.assertEqual(action.send_goal_xyyaw, (5.0, 0.0, 0.0))
        self.assertEqual(bridge.state, "NAVIGATING")
        self.assertIsNone(bridge.wait_started_s)

    def test_wait_timeout_does_not_fire_early(self) -> None:
        cfg = MoveBaseBridgeConfig(live_road_wait_timeout_s=35.0)
        bridge = MoveBaseMissionBridge(config=cfg, static_map_loaded=False)
        bridge.set_goal((5.0, 0.0), now_s=0.0)
        for now in (1.0, 10.0, 34.9):
            action = bridge.step((0.0, 0.0, 0.0), now)
            self.assertEqual(action.state, "WAITING_MAP")
            self.assertIsNone(action.send_goal_xyyaw)
        action = bridge.step((0.0, 0.0, 0.0), 35.0)
        self.assertIsNotNone(action.send_goal_xyyaw)


class ArrivalTests(unittest.TestCase):
    def _dispatched_bridge(self, goal=(2.0, 0.0), tolerance=0.65):
        cfg = MoveBaseBridgeConfig(goal_tolerance_m=tolerance)
        bridge = MoveBaseMissionBridge(config=cfg, static_map_loaded=True)
        bridge.set_goal(goal)
        action = bridge.step((0.0, 0.0, 0.0), 0.0)
        self.assertIsNotNone(action.send_goal_xyyaw)
        return bridge

    def test_arrival_inside_tolerance(self) -> None:
        bridge = self._dispatched_bridge(goal=(2.0, 0.0), tolerance=0.65)
        action = bridge.step((1.35, 0.0, 0.0), 1.0)
        self.assertEqual(action.state, "ARRIVED")
        self.assertIsNone(action.send_goal_xyyaw)
        self.assertTrue(bridge.arrived)
        self.assertEqual(bridge.reason, "goal_reached")

        # Stays arrived on subsequent steps even if the pose drifts.
        action = bridge.step((0.0, 0.0, 0.0), 2.0)
        self.assertEqual(action.state, "ARRIVED")
        self.assertTrue(bridge.arrived)

    def test_arrival_exactly_at_tolerance_boundary(self) -> None:
        bridge = self._dispatched_bridge(goal=(2.0, 0.0), tolerance=0.65)
        action = bridge.step((1.35, 0.0, 0.0), 1.0)
        self.assertEqual(action.state, "ARRIVED")

    def test_no_arrival_just_outside_tolerance(self) -> None:
        bridge = self._dispatched_bridge(goal=(2.0, 0.0), tolerance=0.65)
        action = bridge.step((1.34, 0.0, 0.0), 1.0)
        self.assertEqual(action.state, "NAVIGATING")
        self.assertFalse(bridge.arrived)

    def test_goal_set_while_already_at_goal_arrives_without_dispatch(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.set_goal((1.0, 1.0))
        action = bridge.step((1.1, 1.0, 0.0), 1.0)
        self.assertEqual(action.state, "ARRIVED")
        self.assertIsNone(action.send_goal_xyyaw)
        self.assertEqual(bridge.dispatch_count, 0)

    def test_move_base_succeeded_marks_arrived(self) -> None:
        bridge = self._dispatched_bridge()
        bridge.on_move_base_status(3, 2.0)
        self.assertEqual(bridge.state, "ARRIVED")
        self.assertTrue(bridge.arrived)
        self.assertEqual(bridge.reason, "move_base_succeeded")


class CommandTests(unittest.TestCase):
    def _navigating_bridge(self):
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.set_goal((10.0, 10.0))
        bridge.step((0.0, 0.0, 0.0), 0.0)
        return bridge

    def test_stop_cancels_and_blocks_dispatch(self) -> None:
        bridge = self._navigating_bridge()
        action = bridge.handle_command("stop", (5.0, 5.0, 0.0), 1.0)
        self.assertTrue(action.cancel_goal)
        self.assertEqual(action.state, "STOPPED")
        self.assertTrue(bridge.stopped)
        self.assertEqual(bridge.state, "STOPPED")

        action = bridge.step((5.0, 5.0, 0.0), 2.0)
        self.assertEqual(action.state, "STOPPED")
        self.assertIsNone(action.send_goal_xyyaw)

    def test_pause_has_same_effect_as_stop(self) -> None:
        bridge = self._navigating_bridge()
        action = bridge.handle_command("PAUSE", None, 1.0)
        self.assertTrue(action.cancel_goal)
        self.assertEqual(action.state, "STOPPED")
        self.assertEqual(bridge.reason, "pause_requested")

    def test_resume_redispatches_from_current_pose(self) -> None:
        bridge = self._navigating_bridge()
        bridge.handle_command("stop", (5.0, 5.0, 0.0), 1.0)

        action = bridge.handle_command("resume", (5.0, 5.0, 0.0), 2.0)
        self.assertEqual(action.state, "NAVIGATING")
        self.assertIsNotNone(action.send_goal_xyyaw)
        gx, gy, yaw = action.send_goal_xyyaw
        self.assertAlmostEqual(gx, 10.0)
        self.assertAlmostEqual(gy, 10.0)
        self.assertAlmostEqual(yaw, math.atan2(5.0, 5.0))
        self.assertFalse(bridge.stopped)
        self.assertFalse(bridge.pending_dispatch)

    def test_resume_without_goal_is_a_noop(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        action = bridge.handle_command("resume", (0.0, 0.0, 0.0), 1.0)
        self.assertIsNone(action.send_goal_xyyaw)
        self.assertEqual(action.reason, "resume_without_goal")

    def test_return_start_sets_goal_to_recorded_start(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.step((1.0, 2.0, 0.0), 0.0)  # records start
        bridge.set_goal((10.0, 10.0))
        bridge.step((5.0, 5.0, 0.0), 1.0)

        action = bridge.handle_command("return_start", (5.0, 5.0, 0.0), 2.0)
        self.assertEqual(bridge.goal_xy, (1.0, 2.0))
        self.assertEqual(bridge.goal_description, "return_start")
        self.assertIsNotNone(action.send_goal_xyyaw)
        gx, gy, yaw = action.send_goal_xyyaw
        self.assertAlmostEqual(gx, 1.0)
        self.assertAlmostEqual(gy, 2.0)
        self.assertAlmostEqual(yaw, math.atan2(-3.0, -4.0))

    def test_home_alias_returns_to_start(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.step((3.0, 4.0, 0.0), 0.0)
        bridge.set_goal((9.0, 9.0))
        action = bridge.handle_command("home", (3.0, 4.0, 0.0), 1.0)
        self.assertEqual(bridge.goal_xy, (3.0, 4.0))
        self.assertIsNotNone(action.send_goal_xyyaw)

    def test_return_start_without_recorded_start_is_a_noop(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.set_goal((10.0, 10.0))
        action = bridge.handle_command("return_start", None, 1.0)
        self.assertIsNone(action.send_goal_xyyaw)
        self.assertEqual(action.reason, "return_start_without_recorded_start")
        self.assertEqual(bridge.goal_xy, (10.0, 10.0))

    def test_unknown_command_is_reported(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        action = bridge.handle_command("dance", None, 1.0)
        self.assertIsNone(action.send_goal_xyyaw)
        self.assertIn("unknown_command", action.reason)

    def test_stop_after_success_keeps_goal_but_marks_stopped(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.set_goal((1.0, 0.0))
        bridge.step((1.0, 0.0, 0.0), 0.0)
        self.assertTrue(bridge.arrived)
        bridge.handle_command("stop", (1.0, 0.0, 0.0), 1.0)
        self.assertFalse(bridge.arrived)
        self.assertTrue(bridge.stopped)
        self.assertEqual(bridge.goal_xy, (1.0, 0.0))


class RetryTests(unittest.TestCase):
    def _dispatched_bridge(self):
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.set_goal((10.0, 0.0), now_s=0.0)
        bridge.step((0.0, 0.0, 0.0), 0.0)
        return bridge

    def test_aborted_schedules_retry_with_backoff(self) -> None:
        bridge = self._dispatched_bridge()
        bridge.on_move_base_status(4, 1.0)

        self.assertEqual(bridge.retries, 1)
        self.assertEqual(bridge.retry_at_s, 4.0)
        self.assertEqual(bridge.state, "NAVIGATING")
        self.assertFalse(bridge.pending_dispatch)

        action = bridge.step((0.0, 0.0, 0.0), 3.999)
        self.assertIsNone(action.send_goal_xyyaw)
        self.assertEqual(action.reason, "retry_backoff")

        action = bridge.step((0.0, 0.0, 0.0), 4.0)
        self.assertIsNotNone(action.send_goal_xyyaw)
        self.assertEqual(bridge.reason, "retry_dispatched")
        self.assertIsNone(bridge.retry_at_s)

    def test_rejected_also_schedules_retry(self) -> None:
        bridge = self._dispatched_bridge()
        bridge.on_move_base_status(5, 1.0)
        self.assertEqual(bridge.retries, 1)
        self.assertIsNotNone(bridge.retry_at_s)

    def test_aborted_retries_then_failed(self) -> None:
        bridge = self._dispatched_bridge()
        now = 1.0
        for expected in (1, 2, 3):
            bridge.on_move_base_status(4, now)
            self.assertEqual(bridge.retries, expected)
            self.assertEqual(bridge.state, "NAVIGATING")
            due = bridge.retry_at_s
            self.assertIsNotNone(due)
            action = bridge.step((0.0, 0.0, 0.0), due)
            self.assertIsNotNone(action.send_goal_xyyaw)
            now = due + 1.0

        bridge.on_move_base_status(4, now)
        self.assertEqual(bridge.retries, 3)
        self.assertEqual(bridge.state, "FAILED")
        self.assertIn("max_retries_exceeded", bridge.reason)

        action = bridge.step((0.0, 0.0, 0.0), now + 1.0)
        self.assertEqual(action.state, "FAILED")
        self.assertIsNone(action.send_goal_xyyaw)

    def test_new_map_revision_recovers_failed_mission(self) -> None:
        bridge = self._dispatched_bridge()
        bridge.on_move_base_status(4, 1.0)
        bridge.on_move_base_status(4, 5.0)
        bridge.on_move_base_status(4, 9.0)
        bridge.on_move_base_status(4, 13.0)
        self.assertEqual(bridge.state, "FAILED")

        bridge.update_map_summary(200, 5000, 1)
        self.assertEqual(bridge.state, "NAVIGATING")
        self.assertEqual(bridge.retries, 0)
        self.assertTrue(bridge.pending_dispatch)
        self.assertEqual(bridge.reason, "map_revision_recovery")

        action = bridge.step((0.0, 0.0, 0.0), 14.0)
        self.assertIsNotNone(action.send_goal_xyyaw)
        self.assertEqual(bridge.dispatch_count, 2)

    def test_new_revision_waits_when_live_road_is_still_insufficient(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=False)
        bridge.update_map_summary(80, 1000, 0)
        bridge.set_goal((10.0, 0.0))
        bridge.step((0.0, 0.0, 0.0), 0.0)

        bridge.on_move_base_status(4, 1.0)
        bridge.on_move_base_status(4, 5.0)
        bridge.on_move_base_status(4, 9.0)
        bridge.on_move_base_status(4, 13.0)
        self.assertEqual(bridge.state, "FAILED")

        bridge.update_map_summary(10, 1200, 1)
        self.assertEqual(bridge.state, "WAITING_MAP")
        self.assertEqual(bridge.retries, 0)
        self.assertTrue(bridge.pending_dispatch)

        action = bridge.step((0.0, 0.0, 0.0), 14.0)
        self.assertIsNone(action.send_goal_xyyaw)
        self.assertEqual(action.state, "WAITING_MAP")

        bridge.update_map_summary(81, 1300, 2)
        self.assertEqual(bridge.state, "NAVIGATING")
        action = bridge.step((0.0, 0.0, 0.0), 15.0)
        self.assertIsNotNone(action.send_goal_xyyaw)

    def test_active_status_clears_pending_and_keeps_navigating(self) -> None:
        bridge = self._dispatched_bridge()
        bridge.pending_dispatch = True
        bridge.on_move_base_status(1, 1.0)
        self.assertFalse(bridge.pending_dispatch)
        self.assertEqual(bridge.state, "NAVIGATING")
        self.assertEqual(bridge.reason, "move_base_active")

    def test_preempted_after_stop_stays_stopped(self) -> None:
        bridge = self._dispatched_bridge()
        bridge.handle_command("stop", (0.0, 0.0, 0.0), 1.0)
        bridge.on_move_base_status(2, 2.0)
        self.assertEqual(bridge.state, "STOPPED")
        self.assertEqual(bridge.retries, 0)
        self.assertIn("preempted_after_stop", bridge.reason)

    def test_recalled_schedules_retry_when_navigating(self) -> None:
        bridge = self._dispatched_bridge()
        bridge.on_move_base_status(8, 1.0)
        self.assertEqual(bridge.retries, 1)
        self.assertEqual(bridge.state, "NAVIGATING")

    def test_abort_after_stop_is_ignored(self) -> None:
        bridge = self._dispatched_bridge()
        bridge.handle_command("stop", (0.0, 0.0, 0.0), 1.0)
        bridge.on_move_base_status(4, 2.0)
        self.assertEqual(bridge.state, "STOPPED")
        self.assertEqual(bridge.retries, 0)


class StatusTests(unittest.TestCase):
    def test_status_dict_is_json_safe_and_complete(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.set_goal((4.0, 3.0), description="telemetry")
        bridge.step((0.0, 0.0, 0.0), 0.0)

        status = bridge.get_status((1.0, 1.0, 0.0))
        payload = json.dumps(status)  # must not raise
        self.assertIn('"backend": "move_base"', payload)

        self.assertEqual(status["state"], "NAVIGATING")
        self.assertEqual(status["mode"], "MOVE_BASE_TEB")
        self.assertEqual(status["goal_xy"], [4.0, 3.0])
        self.assertEqual(status["start_xy"], [0.0, 0.0])
        self.assertAlmostEqual(status["goal_dist_m"], math.hypot(3.0, 2.0))
        self.assertEqual(status["retries"], 0)
        self.assertEqual(status["road_cell_count"], 0)
        self.assertEqual(status["map_revision"], 0)
        self.assertFalse(status["arrived"])
        self.assertEqual(status["backend"], "move_base")
        self.assertEqual(status["map_frame"], "callis_map")
        self.assertEqual(status["goal_description"], "telemetry")

    def test_status_without_goal_or_pose_is_json_safe(self) -> None:
        bridge = MoveBaseMissionBridge()
        status = bridge.get_status()
        json.dumps(status)
        self.assertIsNone(status["goal_xy"])
        self.assertIsNone(status["goal_dist_m"])
        self.assertIsNone(status["start_xy"])
        self.assertEqual(status["state"], "IDLE")

    def test_status_uses_last_pose_when_none_supplied(self) -> None:
        bridge = MoveBaseMissionBridge(static_map_loaded=True)
        bridge.set_goal((10.0, 0.0))
        bridge.step((4.0, 0.0, 0.0), 0.0)
        status = bridge.get_status()
        self.assertAlmostEqual(status["goal_dist_m"], 6.0)


class SemanticCostFormulaTests(unittest.TestCase):
    def test_unknown_cell(self) -> None:
        self.assertEqual(map_semantic_cell_to_cost(-1), 140)
        self.assertEqual(map_semantic_cell_to_cost(-99, unknown_cost_value=7), 7)
        self.assertEqual(map_semantic_cell_to_cost(-1, unknown_cost_value=-1), 255)

    def test_free_and_low_occupancy(self) -> None:
        self.assertEqual(map_semantic_cell_to_cost(0), 0)
        self.assertEqual(map_semantic_cell_to_cost(1), 0)  # Road -> FREE_SPACE
        self.assertEqual(map_semantic_cell_to_cost(10), 18)
        self.assertEqual(map_semantic_cell_to_cost(50), 90)
        self.assertEqual(map_semantic_cell_to_cost(94), 169)

    def test_lethal_boundary(self) -> None:
        self.assertEqual(map_semantic_cell_to_cost(95), 254)
        self.assertEqual(map_semantic_cell_to_cost(96), 254)
        self.assertEqual(map_semantic_cell_to_cost(100), 254)

    def test_mark_lethal_false_caps_at_max_soft_cost(self) -> None:
        self.assertEqual(
            map_semantic_cell_to_cost(95, mark_lethal=False), 220
        )
        self.assertEqual(
            map_semantic_cell_to_cost(100, mark_lethal=False), 220
        )

    def test_custom_lethal_threshold(self) -> None:
        self.assertEqual(map_semantic_cell_to_cost(65, lethal_threshold=65), 254)
        self.assertEqual(map_semantic_cell_to_cost(65, lethal_threshold=65, mark_lethal=False), 220)
        self.assertEqual(map_semantic_cell_to_cost(64, lethal_threshold=65), 115)

    def test_max_soft_cost_clamps_scaled_value(self) -> None:
        self.assertEqual(map_semantic_cell_to_cost(94, traversable_scale=3.0), 220)
        self.assertEqual(
            map_semantic_cell_to_cost(50, max_soft_cost=50, traversable_scale=1.8),
            50,
        )

    def test_custom_scale_and_max(self) -> None:
        self.assertEqual(
            map_semantic_cell_to_cost(20, max_soft_cost=100, traversable_scale=1.0),
            20,
        )
        self.assertEqual(
            map_semantic_cell_to_cost(20, max_soft_cost=100, traversable_scale=0.0),
            0,
        )

    def test_rounding_matches_cpp_lround(self) -> None:
        # round(11 * 1.8) == round(19.8) == 20, matching C++ std::lround.
        self.assertEqual(map_semantic_cell_to_cost(11), 20)


class LeapfrogScoutBridgeTests(unittest.TestCase):
    class _FakeAssessment:
        def __init__(
            self,
            *,
            needs_scout=False,
            should_hold_ugv=False,
            scout_target_xy=None,
            horizon_unknown_ratio=0.0,
            horizon_road_ratio=1.0,
            full_road_ratio=1.0,
            full_unknown_ratio=0.0,
            reason="ok",
        ):
            self.needs_scout = needs_scout
            self.should_hold_ugv = should_hold_ugv
            self.scout_target_xy = scout_target_xy
            self.horizon_unknown_ratio = horizon_unknown_ratio
            self.horizon_road_ratio = horizon_road_ratio
            self.full_road_ratio = full_road_ratio
            self.full_unknown_ratio = full_unknown_ratio
            self.reason = reason

    def test_initial_waiting_map_dispatches_uav_corridor_scout_immediately(self) -> None:
        cfg = MoveBaseBridgeConfig(enable_uav_scout=True, min_initial_road_cells=80)
        bridge = MoveBaseMissionBridge(config=cfg, static_map_loaded=False)
        bridge.set_goal((42.0, 44.0), now_s=0.0)
        act = bridge.step((3.0, 0.0, 0.0), now_s=1.0)
        self.assertEqual(act.state, "WAITING_MAP")
        self.assertIsNone(act.send_goal_xyyaw)
        self.assertIsNotNone(act.scout_request)
        self.assertEqual(act.scout_request["mode"], "corridor")
        self.assertEqual(bridge.scout_requests_sent, 1)

    def test_frontier_hold_and_resume_when_corridor_clears(self) -> None:
        cfg = MoveBaseBridgeConfig(enable_uav_scout=True, scout_wait_timeout_s=30.0)
        bridge = MoveBaseMissionBridge(config=cfg, static_map_loaded=True)
        bridge.set_goal((42.0, 44.0), now_s=0.0)
        bridge.step((3.0, 0.0, 0.0), now_s=0.5)

        # UGV reaches frontier edge: hold & cancel move_base + summon UAV
        bridge.update_corridor_assessment(
            self._FakeAssessment(
                needs_scout=True,
                should_hold_ugv=True,
                scout_target_xy=(22.0, 0.0),
                horizon_unknown_ratio=0.65,
                horizon_road_ratio=0.20,
            ),
            now_s=5.0,
        )
        act_hold = bridge.step((18.0, 0.0, 0.0), now_s=5.0)
        self.assertEqual(act_hold.state, "WAITING_UAV_SCOUT")
        self.assertTrue(act_hold.cancel_goal)
        self.assertIsNotNone(act_hold.scout_request)

        # UAV maps the corridor -> unknown drops below resume threshold
        bridge.update_corridor_assessment(
            self._FakeAssessment(
                needs_scout=False,
                should_hold_ugv=False,
                scout_target_xy=None,
                horizon_unknown_ratio=0.10,
                horizon_road_ratio=0.90,
            ),
            now_s=15.0,
        )
        act_go = bridge.step((18.0, 0.0, 0.0), now_s=15.0)
        self.assertEqual(act_go.state, "NAVIGATING")
        self.assertIsNotNone(act_go.send_goal_xyyaw)
        self.assertGreaterEqual(bridge.scout_wait_total_s, 10.0)

    def test_aborted_triggers_flank_sweep_scout(self) -> None:
        cfg = MoveBaseBridgeConfig(enable_uav_scout=True, retry_backoff_s=2.0)
        bridge = MoveBaseMissionBridge(config=cfg, static_map_loaded=True)
        bridge.set_goal((42.0, 44.0), now_s=0.0)
        bridge.step((3.0, 0.0, 0.0), now_s=0.5)
        bridge.update_corridor_assessment(
            self._FakeAssessment(
                needs_scout=False,
                should_hold_ugv=False,
                scout_target_xy=(20.0, 10.0),
            ),
            now_s=4.0,
        )
        bridge.on_move_base_status(4, now_s=5.0)  # ABORTED
        act = bridge.step((15.0, 5.0, 0.0), now_s=5.5)
        self.assertIsNotNone(act.scout_request)
        self.assertEqual(act.scout_request["mode"], "flank_sweep")


class SequentialScoutThenExecuteTests(unittest.TestCase):
    class _FakeAssessment:
        def __init__(
            self,
            *,
            corridor_verified=False,
            scout_target_xy=None,
            full_unknown_ratio=1.0,
            full_road_ratio=0.0,
            reason="scouting",
        ):
            self.corridor_verified = corridor_verified
            self.scout_target_xy = scout_target_xy
            self.full_unknown_ratio = full_unknown_ratio
            self.full_road_ratio = full_road_ratio
            self.horizon_unknown_ratio = full_unknown_ratio
            self.horizon_road_ratio = full_road_ratio
            self.needs_scout = not corridor_verified
            self.should_hold_ugv = not corridor_verified
            self.reason = reason

    def test_ugv_stays_parked_until_two_verified_confirmations_then_launches_with_overwatch(self) -> None:
        cfg = MoveBaseBridgeConfig(
            enable_uav_scout=True,
            scout_policy="sequential",
            verified_confirm_count=2,
            sequential_scout_timeout_s=180.0,
        )
        bridge = MoveBaseMissionBridge(config=cfg, static_map_loaded=False)
        bridge.update_map_summary(road_cell_count=5000, total_known_cells=9000, map_revision=5)
        bridge.set_goal((42.0, 44.0), now_s=0.0)
        self.assertEqual(bridge.state, "WAITING_UAV_SCOUT")

        # Initial tick: UGV remains parked, cancels any old goal, dispatches UAV scout
        a0 = bridge.step((3.0, 0.0, 0.0), now_s=1.0)
        self.assertEqual(a0.state, "WAITING_UAV_SCOUT")
        self.assertTrue(a0.cancel_goal)
        self.assertIsNone(a0.send_goal_xyyaw)
        self.assertIsNotNone(a0.scout_request)
        self.assertEqual(a0.scout_request["mode"], "corridor")

        # Corridor still unverified -> UGV stays parked even if road_cells are huge
        bridge.update_corridor_assessment(
            self._FakeAssessment(corridor_verified=False, scout_target_xy=(22.0, 0.0)),
            now_s=10.0,
        )
        a1 = bridge.step((3.0, 0.0, 0.0), now_s=10.0)
        self.assertEqual(a1.state, "WAITING_UAV_SCOUT")
        self.assertIsNone(a1.send_goal_xyyaw)

        # First verified map snapshot (rev=6): streak=1 < 2 -> still parked!
        bridge.update_map_summary(road_cell_count=20000, total_known_cells=40000, map_revision=6)
        bridge.update_corridor_assessment(
            self._FakeAssessment(corridor_verified=True, full_unknown_ratio=0.01, full_road_ratio=0.95),
            now_s=45.0,
        )
        a2 = bridge.step((3.0, 0.0, 0.0), now_s=45.0)
        self.assertEqual(a2.state, "WAITING_UAV_SCOUT")
        self.assertEqual(bridge.verified_streak, 1)
        self.assertIsNone(a2.send_goal_xyyaw)

        # Second verified map snapshot (rev=7): streak=2 -> release UGV + UAV overwatch at goal!
        bridge.update_map_summary(road_cell_count=20500, total_known_cells=41000, map_revision=7)
        a3 = bridge.step((3.0, 0.0, 0.0), now_s=47.0)
        self.assertEqual(a3.state, "NAVIGATING")
        self.assertIsNotNone(a3.send_goal_xyyaw)
        self.assertAlmostEqual(a3.send_goal_xyyaw[0], 42.0)
        self.assertAlmostEqual(a3.send_goal_xyyaw[1], 44.0)
        self.assertIsNotNone(a3.scout_request)
        self.assertEqual(a3.scout_request["mode"], "overwatch")
        self.assertEqual(a3.scout_request["target_xy"], [42.0, 44.0])

    def test_dynamic_new_goal_re_enters_sequential_scout_and_cancels_ugv(self) -> None:
        cfg = MoveBaseBridgeConfig(enable_uav_scout=True, scout_policy="sequential", verified_confirm_count=1)
        bridge = MoveBaseMissionBridge(config=cfg, static_map_loaded=False)
        bridge.set_goal((42.0, 44.0), now_s=0.0)
        bridge.update_map_summary(20000, 40000, 1)
        bridge.update_corridor_assessment(self._FakeAssessment(corridor_verified=True), now_s=10.0)
        a_go = bridge.step((3.0, 0.0, 0.0), now_s=10.0)
        self.assertEqual(a_go.state, "NAVIGATING")

        # Operator clicks new Goal 2 (-18, 44): UGV immediately parks & sends UAV westward!
        bridge.set_goal((-18.0, 44.0), now_s=50.0)
        self.assertEqual(bridge.state, "WAITING_UAV_SCOUT")
        a_p2 = bridge.step((42.0, 44.0, 0.0), now_s=50.5)
        self.assertEqual(a_p2.state, "WAITING_UAV_SCOUT")
        self.assertTrue(a_p2.cancel_goal)
        self.assertIsNone(a_p2.send_goal_xyyaw)
        self.assertIsNotNone(a_p2.scout_request)

    def test_aborted_during_execution_re_enters_scout_with_flank_sweep(self) -> None:
        cfg = MoveBaseBridgeConfig(enable_uav_scout=True, scout_policy="sequential", verified_confirm_count=1)
        bridge = MoveBaseMissionBridge(config=cfg, static_map_loaded=False)
        bridge.set_goal((42.0, 44.0), now_s=0.0)
        bridge.update_map_summary(20000, 40000, 1)
        bridge.update_corridor_assessment(self._FakeAssessment(corridor_verified=True), now_s=10.0)
        bridge.step((3.0, 0.0, 0.0), now_s=10.0)
        self.assertEqual(bridge.state, "NAVIGATING")

        bridge.on_move_base_status(4, now_s=25.0)  # ABORTED
        act = bridge.step((20.0, 0.0, 0.0), now_s=25.5)
        self.assertEqual(act.state, "WAITING_UAV_SCOUT")
        self.assertTrue(act.cancel_goal)
        self.assertIsNotNone(act.scout_request)
        self.assertEqual(act.scout_request["mode"], "flank_sweep")

    def test_stagnation_flank_sweep_waits_for_completion_without_preemption(self) -> None:
        cfg = MoveBaseBridgeConfig(
            enable_uav_scout=True,
            scout_policy="sequential",
            verified_confirm_count=2,
            stagnation_timeout_s=28.0,
        )
        bridge = MoveBaseMissionBridge(config=cfg, static_map_loaded=False)
        bridge.set_goal((42.0, 44.0), now_s=0.0)
        bridge.update_map_summary(20000, 40000, 1)
        bridge.update_corridor_assessment(self._FakeAssessment(corridor_verified=True), now_s=5.0)
        bridge.step((3.0, 0.0, 0.0), now_s=5.0)
        bridge.update_map_summary(20100, 40100, 2)
        a_go = bridge.step((3.0, 0.0, 0.0), now_s=7.0)
        self.assertEqual(a_go.state, "NAVIGATING")
        overwatch_id = a_go.scout_request["mission_id"]

        # UAV finishes overwatch and sits in HOVER_STANDBY while UGV stalls at (44, 8.5)
        bridge.update_uav_scout_status(
            {"state": "HOVER_STANDBY", "last_completed_mission_id": overwatch_id},
            now_s=20.0,
        )
        bridge.step((44.0, 8.5, 1.5), now_s=20.0)
        a_stall = bridge.step((44.0, 8.5, 1.5), now_s=49.0)
        self.assertEqual(a_stall.state, "WAITING_UAV_SCOUT")
        self.assertIsNotNone(a_stall.scout_request)
        self.assertEqual(a_stall.scout_request["mode"], "flank_sweep")
        sweep_id = a_stall.scout_request["mission_id"]
        # Target should be ~6 m ahead of stalled UGV toward (42, 44), not 14 m away
        tx, ty = a_stall.scout_request["target_xy"]
        self.assertAlmostEqual(math.hypot(tx - 44.0, ty - 8.5), 6.0, places=1)

        # 30 ms later (UAV telemetry still shows HOVER_STANDBY): must NOT overwrite sweep_id!
        bridge.update_corridor_assessment(
            self._FakeAssessment(corridor_verified=False, scout_target_xy=(50.0, 7.5)),
            now_s=49.03,
        )
        a_next = bridge.step((44.0, 8.5, 1.5), now_s=49.03)
        self.assertEqual(a_next.state, "WAITING_UAV_SCOUT")
        self.assertIsNone(a_next.scout_request)

        # 2 s later stale corridor_verified=True arrives BEFORE UAV completes sweep_id:
        # must NOT cancel flank_sweep and rush back to overwatch!
        bridge.update_map_summary(20200, 40200, 3)
        bridge.update_corridor_assessment(self._FakeAssessment(corridor_verified=True), now_s=51.0)
        bridge.step((44.0, 8.5, 1.5), now_s=51.0)
        bridge.update_map_summary(20300, 40300, 4)
        a_still_wait = bridge.step((44.0, 8.5, 1.5), now_s=53.0)
        self.assertEqual(a_still_wait.state, "WAITING_UAV_SCOUT")
        self.assertIsNone(a_still_wait.send_goal_xyyaw)

        # Once UAV completes sweep_id, bridge immediately releases UGV + overwatch!
        bridge.update_uav_scout_status(
            {"state": "HOVER_STANDBY", "last_completed_mission_id": sweep_id},
            now_s=62.0,
        )
        a_resume = bridge.step((44.0, 8.5, 1.5), now_s=62.0)
        self.assertEqual(a_resume.state, "NAVIGATING")
        self.assertIsNotNone(a_resume.send_goal_xyyaw)
        self.assertEqual(a_resume.scout_request["mode"], "overwatch")


if __name__ == "__main__":
    unittest.main(verbosity=2)