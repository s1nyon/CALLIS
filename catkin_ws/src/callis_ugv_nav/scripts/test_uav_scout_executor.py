#!/usr/bin/env python3
"""Unit tests for :mod:`uav_scout_executor` (host-only, no ROS required)."""

import ast
import importlib.util
import json
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_PATH = os.path.join(HERE, 'uav_scout_executor.py')

if HERE not in sys.path:
    sys.path.insert(0, HERE)

import uav_scout_executor as mod  # noqa: E402


def _load_module_from_path(path):
    """Import the executor by path so the test is location-independent."""
    spec = importlib.util.spec_from_file_location(
        'uav_scout_executor_under_test', path
    )
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves postponed annotations through sys.modules, so the
    # freshly loaded module must be registered before execution.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


class ParseMissionPayloadTest(unittest.TestCase):
    def test_target_xy_only_builds_single_waypoint(self):
        mission = mod.parse_mission_payload(
            json.dumps({'target_xy': [1.5, -2.5], 'mission_id': 't1'}),
            default_altitude_m=9.0,
        )
        self.assertIsNotNone(mission)
        self.assertEqual(mission['waypoints'], [(1.5, -2.5, 9.0, 0.0)])
        self.assertEqual(mission['target_xy'], (1.5, -2.5))
        self.assertEqual(mission['mission_id'], 't1')

    def test_two_and_four_element_waypoints_are_normalised(self):
        mission = mod.parse_mission_payload(json.dumps({
            'waypoints': [[1, 2], [3, 4, 5], [6, 7, 8, 1.57]],
            'mission_id': 'w1',
        }), default_altitude_m=7.0)
        self.assertIsNotNone(mission)
        self.assertEqual(mission['waypoints'], [
            (1.0, 2.0, 7.0, 0.0),
            (3.0, 4.0, 5.0, 0.0),
            (6.0, 7.0, 8.0, 1.57),
        ])
        self.assertEqual(mission['target_xy'], (6.0, 7.0))

    def test_optional_metadata_is_preserved(self):
        mission = mod.parse_mission_payload(json.dumps({
            'waypoints': [[0, 0, 7, 0]],
            'mode': 'standby',
            'reason': 'shadow the UGV',
            'budget_s': 42,
            'ugv_xy': [3, 4],
        }))
        self.assertIsNotNone(mission)
        self.assertEqual(mission['mode'], 'standby')
        self.assertEqual(mission['reason'], 'shadow the UGV')
        self.assertEqual(mission['budget_s'], 42.0)
        self.assertEqual(mission['ugv_xy'], (3.0, 4.0))

    def test_unknown_mode_falls_back_to_corridor(self):
        mission = mod.parse_mission_payload(json.dumps({
            'waypoints': [[0, 0]],
            'mode': 'something_else',
        }))
        self.assertIsNotNone(mission)
        self.assertEqual(mission['mode'], 'corridor')

    def test_invalid_payloads_return_none(self):
        bad_payloads = [
            '',
            'not json',
            '[]',
            '{}',
            '{"waypoints": []}',
            '{"waypoints": [[1]]}',
            '{"waypoints": [[1, 2]], "target_xy": [1]}',
            '{"waypoints": [["a", 0]]}',
            '{"target_xy": [1, 2, 3]}',
            '{"waypoints": [[NaN, 0]]}',
        ]
        for raw in bad_payloads:
            with self.subTest(raw=raw):
                self.assertIsNone(mod.parse_mission_payload(raw))

    def test_invalid_ugv_xy_returns_none(self):
        raw = json.dumps({'waypoints': [[0, 0]], 'ugv_xy': [1]})
        self.assertIsNone(mod.parse_mission_payload(raw))


class BridgeStateTest(unittest.TestCase):
    def test_json_ready_for_goals_true(self):
        core = mod.UavScoutExecutorCore()
        core.update_bridge_state(json.dumps({'ready_for_goals': True}))
        self.assertTrue(core.bridge_ready)
        self.assertEqual(core.state, mod.STATE_WAIT_BRIDGE)

    def test_json_bridge_states(self):
        for state in ('HOVER_READY', 'TRACKING_SUPER', 'READY'):
            with self.subTest(state=state):
                core = mod.UavScoutExecutorCore()
                core.update_bridge_state(json.dumps({'state': state}))
                self.assertTrue(core.bridge_ready)

    def test_json_false_disables_bridge(self):
        core = mod.UavScoutExecutorCore()
        core.update_bridge_state(json.dumps({'ready_for_goals': True}))
        core.update_bridge_state(json.dumps({'ready_for_goals': False}))
        self.assertFalse(core.bridge_ready)

    def test_plain_text_status(self):
        core = mod.UavScoutExecutorCore()
        core.update_bridge_state('TRACKING_SUPER')
        self.assertTrue(core.bridge_ready)
        core.update_bridge_state('  ready  ')
        self.assertTrue(core.bridge_ready)
        core.update_bridge_state('garbage')
        self.assertFalse(core.bridge_ready)
        core.update_bridge_state('')
        self.assertFalse(core.bridge_ready)


class ExecutorStepTest(unittest.TestCase):
    def _core(self, **overrides):
        config = mod.ScoutExecutorConfig(**overrides)
        core = mod.UavScoutExecutorCore(config)
        core.update_bridge_state('READY')
        return core

    def _mission(self, waypoints, **metadata):
        payload = {
            'waypoints': [list(wp) for wp in waypoints],
            'mission_id': metadata.pop('mission_id', 'm1'),
        }
        payload.update(metadata)
        mission = mod.parse_mission_payload(json.dumps(payload))
        self.assertIsNotNone(mission)
        return mission

    def test_waits_for_bridge_before_dispatch(self):
        core = mod.UavScoutExecutorCore(
            mod.ScoutExecutorConfig(waypoint_timeout_s=10.0)
        )
        core.submit_mission(
            self._mission([(1.0, 2.0, 7.0, 0.0)], mission_id='wait'), 0.0
        )

        # Even if PX4 takeoff takes longer than waypoint_timeout_s, timeout
        # must NOT expire while waiting for bridge_ready.
        output = core.step(25.0)
        self.assertEqual(output.state, mod.STATE_WAIT_BRIDGE)
        self.assertIsNone(output.publish_goal_xyzyaw)
        self.assertFalse(output.status_dict['bridge_ready'])

        core.update_bridge_state('READY')
        output = core.step(25.1)
        self.assertEqual(output.state, mod.STATE_SCOUTING)
        self.assertEqual(output.publish_goal_xyzyaw, (1.0, 2.0, 7.0, 0.0))

    def test_sequential_waypoints_and_resend_throttle(self):
        core = self._core(resend_interval_s=2.5)
        self.assertTrue(core.submit_mission(
            self._mission([(0.0, 0.0, 7.0, 0.0), (5.0, 0.0, 7.0, 1.57)]),
            0.0,
        ))

        first = core.step(0.0)
        self.assertEqual(first.publish_goal_xyzyaw, (0.0, 0.0, 7.0, 0.0))

        self.assertIsNone(core.step(1.0).publish_goal_xyzyaw)
        self.assertIsNone(core.step(2.49).publish_goal_xyzyaw)
        resent = core.step(2.5)
        self.assertEqual(resent.publish_goal_xyzyaw, (0.0, 0.0, 7.0, 0.0))

        core.update_uav_odom((0.1, 0.1, 7.0))
        advanced = core.step(2.6)
        self.assertEqual(advanced.state, mod.STATE_SCOUTING)
        self.assertEqual(advanced.publish_goal_xyzyaw, (5.0, 0.0, 7.0, 1.57))

        core.update_uav_odom((5.1, 0.0, 7.0))
        finished = core.step(2.7)
        self.assertIsNone(finished.publish_goal_xyzyaw)

    def test_reach_progression_and_completion_counter(self):
        core = self._core()
        self.assertTrue(core.submit_mission(
            self._mission(
                [(0.0, 0.0, 7.0, 0.0), (5.0, 0.0, 7.0, 1.57)],
                mission_id='m1',
            ),
            0.0,
        ))

        self.assertEqual(
            core.step(0.0).publish_goal_xyzyaw, (0.0, 0.0, 7.0, 0.0)
        )

        core.update_uav_odom((0.5, 0.5, 7.1))
        second = core.step(0.5)
        self.assertEqual(second.status_dict['waypoint_idx'], 1)
        self.assertEqual(second.publish_goal_xyzyaw, (5.0, 0.0, 7.0, 1.57))

        core.update_uav_odom((5.2, 0.0, 7.0))
        finished = core.step(1.0)
        self.assertIsNone(finished.publish_goal_xyzyaw)
        self.assertEqual(finished.state, mod.STATE_HOVER_STANDBY)
        self.assertEqual(finished.status_dict['completed_missions'], 1)
        self.assertEqual(finished.status_dict['last_completed_mission_id'], 'm1')
        self.assertIsNone(finished.status_dict['mission_id'])
        self.assertEqual(finished.status_dict['waypoints_total'], 0)

        idle = core.step(100.0)
        self.assertEqual(idle.state, mod.STATE_HOVER_STANDBY)
        self.assertIsNone(idle.publish_goal_xyzyaw)
        self.assertEqual(idle.status_dict['completed_missions'], 1)

    def test_immediate_preemption_on_new_mission(self):
        core = self._core()
        self.assertTrue(core.submit_mission(
            self._mission([(0.0, 0.0, 7.0, 0.0)], mission_id='old'), 0.0
        ))
        self.assertEqual(
            core.step(0.0).publish_goal_xyzyaw, (0.0, 0.0, 7.0, 0.0)
        )

        self.assertTrue(core.submit_mission(
            self._mission(
                [(20.0, 0.0, 7.0, 0.0), (25.0, 0.0, 7.0, 0.0)],
                mission_id='new',
            ),
            1.0,
        ))
        output = core.step(1.0)
        self.assertEqual(output.publish_goal_xyzyaw, (20.0, 0.0, 7.0, 0.0))
        status = output.status_dict
        self.assertEqual(status['mission_id'], 'new')
        self.assertEqual(status['missions_received'], 2)
        self.assertEqual(status['preemptions'], 1)
        self.assertEqual(status['waypoint_idx'], 0)
        self.assertEqual(status['waypoints_total'], 2)

    def test_waypoint_timeout_advances_mission(self):
        core = self._core(
            waypoint_timeout_s=10.0,
            resend_interval_s=100.0,
        )
        self.assertTrue(core.submit_mission(
            self._mission([(0.0, 0.0, 7.0, 0.0), (5.0, 0.0, 7.0, 0.0)]),
            0.0,
        ))
        self.assertEqual(
            core.step(0.0).publish_goal_xyzyaw, (0.0, 0.0, 7.0, 0.0)
        )

        before = core.step(9.99)
        self.assertEqual(before.status_dict['waypoint_idx'], 0)
        self.assertIsNone(before.publish_goal_xyzyaw)

        advanced = core.step(10.0)
        self.assertEqual(advanced.status_dict['waypoint_idx'], 1)
        self.assertEqual(advanced.publish_goal_xyzyaw, (5.0, 0.0, 7.0, 0.0))

        finished = core.step(20.0)
        self.assertEqual(finished.state, mod.STATE_HOVER_STANDBY)
        self.assertEqual(finished.status_dict['completed_missions'], 1)

    def test_standby_mode_flies_to_ugv_then_hovers(self):
        core = self._core()
        self.assertTrue(core.submit_mission(
            self._mission(
                [(3.0, 4.0, 7.0, 0.0)],
                mission_id='standby-1',
                mode='standby',
            ),
            0.0,
        ))
        first = core.step(0.0)
        self.assertEqual(first.state, mod.STATE_SCOUTING)
        self.assertEqual(first.publish_goal_xyzyaw, (3.0, 4.0, 7.0, 0.0))

        core.update_uav_odom((3.1, 4.1, 7.0))
        arrived = core.step(1.0)
        self.assertEqual(arrived.state, mod.STATE_HOVER_STANDBY)
        self.assertIsNone(arrived.publish_goal_xyzyaw)
        self.assertEqual(arrived.status_dict['completed_missions'], 1)
        self.assertEqual(arrived.status_dict['last_completed_mission_id'], 'standby-1')

    def test_status_is_json_safe(self):
        core = self._core()
        core.submit_mission(
            self._mission([(1.0, 2.0, 7.0, 0.0)], mission_id='json'), 0.0
        )
        core.step(0.0)
        encoded = json.dumps(core.get_status())
        decoded = json.loads(encoded)
        expected_keys = {
            'state', 'bridge_ready', 'uav_xy', 'uav_z', 'mission_id',
            'last_completed_mission_id', 'mode', 'target_xy', 'waypoint_idx',
            'waypoints_total', 'missions_received', 'completed_missions',
            'preemptions',
        }
        self.assertEqual(set(decoded), expected_keys)
        self.assertEqual(decoded['state'], mod.STATE_SCOUTING)
        self.assertEqual(decoded['uav_xy'], [0.0, 0.0])

    def test_default_config_values(self):
        config = mod.ScoutExecutorConfig()
        self.assertEqual(config.default_altitude_m, 7.0)
        self.assertEqual(config.reach_radius_xy_m, 2.6)
        self.assertEqual(config.reach_radius_z_m, 2.0)
        self.assertEqual(config.intermediate_reach_radius_xy_m, 3.4)
        self.assertEqual(config.waypoint_timeout_s, 40.0)
        self.assertEqual(config.resend_interval_s, 1.5)
        self.assertEqual(config.map_frame, 'callis_map')


class SamRoadGlobalModeTest(unittest.TestCase):
    """``mode='sam_road_global'`` must be accepted without a fallback."""

    def test_mode_is_in_valid_modes(self):
        self.assertIn('sam_road_global', mod.VALID_MODES)

    def test_parse_accepts_sam_road_global(self):
        mission = mod.parse_mission_payload(json.dumps({
            'waypoints': [[0.0, 0.0, 7.0], [10.0, 0.0, 7.0]],
            'mode': 'sam_road_global',
        }))
        self.assertIsNotNone(mission)
        self.assertEqual(mission['mode'], 'sam_road_global')

    def test_parse_normalises_case_and_whitespace(self):
        mission = mod.parse_mission_payload(json.dumps({
            'waypoints': [[0.0, 0.0, 7.0]],
            'mode': '  SAM_ROAD_GLOBAL  ',
        }))
        self.assertIsNotNone(mission)
        self.assertEqual(mission['mode'], 'sam_road_global')

    def test_submit_mission_keeps_sam_road_global_mode(self):
        core = mod.UavScoutExecutorCore()
        core.update_bridge_state('READY')
        mission = mod.parse_mission_payload(json.dumps({
            'waypoints': [[0.0, 0.0, 7.0], [10.0, 0.0, 7.0]],
            'mode': 'sam_road_global',
            'mission_id': 'sam-1',
        }))
        self.assertIsNotNone(mission)
        self.assertTrue(core.submit_mission(mission, 0.0))
        self.assertEqual(core.mode, 'sam_road_global')

        output = core.step(0.0)
        self.assertEqual(output.state, mod.STATE_SCOUTING)
        self.assertEqual(output.publish_goal_xyzyaw, (0.0, 0.0, 7.0, 0.0))
        self.assertEqual(output.status_dict['mode'], 'sam_road_global')
        self.assertEqual(output.status_dict['mission_id'], 'sam-1')


class IntermediateReachRadiusTest(unittest.TestCase):
    """Intermediate waypoints fly through wide; the final one must be tight."""

    WAYPOINTS = [
        (0.0, 0.0, 7.0, 0.0),
        (30.0, 0.0, 7.0, 0.0),
        (60.0, 0.0, 7.0, 0.0),
    ]

    def _core(self):
        core = mod.UavScoutExecutorCore(mod.ScoutExecutorConfig())
        core.update_bridge_state('READY')
        return core

    def _start(self, core):
        mission = mod.parse_mission_payload(json.dumps({
            'waypoints': [list(wp) for wp in self.WAYPOINTS],
            'mission_id': 'reach',
        }))
        self.assertIsNotNone(mission)
        self.assertTrue(core.submit_mission(mission, 0.0))
        self.assertEqual(
            core.step(0.0).publish_goal_xyzyaw, (0.0, 0.0, 7.0, 0.0)
        )

    def test_intermediate_advances_at_intermediate_radius(self):
        core = self._core()
        self._start(core)

        # 3.1 m from the intermediate waypoint is outside the 2.6 m final
        # radius but inside the 3.4 m fly-through radius -> advance.
        core.update_uav_odom((3.1, 0.0, 7.0))
        output = core.step(1.0)
        self.assertEqual(output.status_dict['waypoint_idx'], 1)
        self.assertEqual(output.publish_goal_xyzyaw, (30.0, 0.0, 7.0, 0.0))

    def test_intermediate_does_not_advance_beyond_intermediate_radius(self):
        core = self._core()
        self._start(core)

        core.update_uav_odom((3.6, 0.0, 7.0))
        output = core.step(1.0)
        self.assertEqual(output.status_dict['waypoint_idx'], 0)

    def test_final_waypoint_requires_final_radius(self):
        core = self._core()
        self._start(core)

        # Fly through the first (intermediate) waypoint at 3.1 m (inside 3.4 m).
        core.update_uav_odom((3.1, 0.0, 7.0))
        self.assertEqual(core.step(1.0).status_dict['waypoint_idx'], 1)

        # Fly through the second (intermediate) waypoint at 3.0 m.
        core.update_uav_odom((27.0, 0.0, 7.0))
        output = core.step(2.0)
        self.assertEqual(output.status_dict['waypoint_idx'], 2)
        self.assertEqual(output.publish_goal_xyzyaw, (60.0, 0.0, 7.0, 0.0))

        # 3.0 m from the final waypoint is inside the intermediate radius but
        # outside the 2.6 m final radius -> the mission must NOT complete.
        core.update_uav_odom((57.0, 0.0, 7.0))
        output = core.step(3.0)
        self.assertEqual(output.status_dict['waypoint_idx'], 2)
        self.assertEqual(output.state, mod.STATE_SCOUTING)
        self.assertEqual(output.status_dict['completed_missions'], 0)

        # 2.5 m from the final waypoint is inside 2.6 m -> complete.
        core.update_uav_odom((57.5, 0.0, 7.0))
        finished = core.step(4.0)
        self.assertEqual(finished.state, mod.STATE_HOVER_STANDBY)
        self.assertEqual(finished.status_dict['completed_missions'], 1)
        self.assertIsNone(finished.publish_goal_xyzyaw)

    def test_single_waypoint_mission_uses_final_radius(self):
        core = mod.UavScoutExecutorCore(mod.ScoutExecutorConfig())
        core.update_bridge_state('READY')
        mission = mod.parse_mission_payload(json.dumps({
            'waypoints': [[10.0, 0.0, 7.0]],
            'mission_id': 'single',
        }))
        self.assertIsNotNone(mission)
        self.assertTrue(core.submit_mission(mission, 0.0))
        core.step(0.0)

        core.update_uav_odom((6.0, 0.0, 7.0))
        output = core.step(1.0)
        self.assertEqual(output.state, mod.STATE_SCOUTING)
        self.assertEqual(output.status_dict['completed_missions'], 0)

        core.update_uav_odom((7.5, 0.0, 7.0))
        finished = core.step(2.0)
        self.assertEqual(finished.state, mod.STATE_HOVER_STANDBY)
        self.assertEqual(finished.status_dict['completed_missions'], 1)

    def test_z_tolerance_still_applies_to_intermediate_waypoints(self):
        core = self._core()
        self._start(core)

        core.update_uav_odom((1.0, 0.0, 12.0))
        output = core.step(1.0)
        self.assertEqual(output.status_dict['waypoint_idx'], 0)


class NoTopLevelRosTest(unittest.TestCase):
    FORBIDDEN = {
        'rospy', 'tf', 'geometry_msgs', 'nav_msgs', 'visualization_msgs',
        'std_msgs', 'roslib', 'sensor_msgs',
    }
    ALLOWED = {'__future__', 'json', 'math', 'dataclasses'}

    def test_source_has_no_top_level_ros_imports(self):
        with open(MODULE_PATH, 'r', encoding='utf-8') as handle:
            source = handle.read()
        tree = ast.parse(source)

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split('.')[0]
                    self.assertNotIn(root, self.FORBIDDEN)
                    self.assertIn(root, self.ALLOWED)
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or '').split('.')[0]
                self.assertNotIn(root, self.FORBIDDEN)
                self.assertIn(root, self.ALLOWED)

    def test_ros_imports_are_scoped_to_main(self):
        with open(MODULE_PATH, 'r', encoding='utf-8') as handle:
            tree = ast.parse(handle.read())
        main_node = next(
            (node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name == 'main'),
            None,
        )
        self.assertIsNotNone(main_node)
        imported = set()
        for node in ast.walk(main_node):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split('.')[0]
                                for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or '').split('.')[0])
        self.assertIn('rospy', imported)
        self.assertIn('geometry_msgs', imported)
        self.assertIn('visualization_msgs', imported)

    def test_module_import_does_not_expose_rospy(self):
        reloaded = _load_module_from_path(MODULE_PATH)
        self.assertFalse(hasattr(reloaded, 'rospy'))
        self.assertTrue(hasattr(reloaded, 'UavScoutExecutorCore'))
        self.assertTrue(hasattr(reloaded, 'parse_mission_payload'))
        self.assertTrue(math.isfinite(reloaded.ScoutExecutorConfig().default_altitude_m))


if __name__ == '__main__':
    unittest.main(verbosity=2)