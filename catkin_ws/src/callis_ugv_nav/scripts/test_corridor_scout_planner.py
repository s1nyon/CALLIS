#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for :mod:`corridor_scout_planner`.

Run from this directory::

    python3 -m unittest -v test_corridor_scout_planner

The tests use a tiny stand-in grid that mirrors the production 2.5D semantic
costmap interface (``width``/``height``/``resolution_m``/``origin_*``,
``semantic_id``, ``unknown_mask``, ``lethal_mask``, ``world_to_grid``,
``in_bounds``) so the planner stays ROS-free.
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corridor_scout_planner as csp  # noqa: E402  (path fixed above)


# ---------------------------------------------------------------------------
# Fake semantic grid
# ---------------------------------------------------------------------------
class FakeGrid:
    """Minimal semantic grid matching the planner's duck-typed contract."""

    def __init__(
        self,
        width=100,
        height=16,
        resolution_m=1.0,
        origin_x=0.0,
        origin_y=-8.0,
    ):
        self.width = int(width)
        self.height = int(height)
        self.resolution_m = float(resolution_m)
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        # Everything starts as Unknown (semantic 0, unknown True).
        self.semantic_id = np.zeros((self.height, self.width), dtype=np.uint8)
        self.unknown_mask = np.ones((self.height, self.width), dtype=bool)
        self.lethal_mask = np.zeros((self.height, self.width), dtype=bool)

    # -- path/grid contract ------------------------------------------------
    def world_to_grid(self, x, y):
        gx = int(math.floor((float(x) - self.origin_x) / self.resolution_m))
        gy = int(math.floor((float(y) - self.origin_y) / self.resolution_m))
        return gx, gy

    def in_bounds(self, gx, gy):
        return 0 <= int(gx) < self.width and 0 <= int(gy) < self.height

    # -- test helpers ------------------------------------------------------
    def _slices(self, x0, x1, y0, y1):
        gx0 = max(0, int(math.floor((x0 - self.origin_x) / self.resolution_m)))
        gx1 = min(
            self.width, int(math.ceil((x1 - self.origin_x) / self.resolution_m))
        )
        gy0 = max(0, int(math.floor((y0 - self.origin_y) / self.resolution_m)))
        gy1 = min(
            self.height, int(math.ceil((y1 - self.origin_y) / self.resolution_m))
        )
        return slice(gy0, gy1), slice(gx0, gx1)

    def fill_road(self, x0, x1, y0, y1):
        ys, xs = self._slices(x0, x1, y0, y1)
        self.semantic_id[ys, xs] = 1
        self.unknown_mask[ys, xs] = False
        self.lethal_mask[ys, xs] = False
        return self

    def fill_unknown(self, x0, x1, y0, y1):
        ys, xs = self._slices(x0, x1, y0, y1)
        self.semantic_id[ys, xs] = 0
        self.unknown_mask[ys, xs] = True
        self.lethal_mask[ys, xs] = False
        return self

    def fill_lethal(self, x0, x1, y0, y1):
        ys, xs = self._slices(x0, x1, y0, y1)
        self.semantic_id[ys, xs] = 1
        self.unknown_mask[ys, xs] = False
        self.lethal_mask[ys, xs] = True
        return self

    def fill_road_with_unknown_flag(self, x0, x1, y0, y1):
        """Semantic says Road but the unknown mask still flags the cells."""
        ys, xs = self._slices(x0, x1, y0, y1)
        self.semantic_id[ys, xs] = 1
        self.unknown_mask[ys, xs] = True
        self.lethal_mask[ys, xs] = False
        return self


def corridor_grid(road_end_m=10.0, width=100, height=16, origin_y=-8.0):
    """Road strip along +X up to ``road_end_m``, unknown beyond."""
    grid = FakeGrid(width=width, height=height, origin_y=origin_y)
    grid.fill_road(0.0, road_end_m, -4.0, 4.0)
    return grid


# ---------------------------------------------------------------------------
# analyze_corridor
# ---------------------------------------------------------------------------
class TestAnalyzeCorridor(unittest.TestCase):
    def test_none_grid_is_fully_unknown_and_holds(self):
        cfg = csp.CorridorScoutConfig()
        result = csp.analyze_corridor(None, (0.0, 0.0), (30.0, 0.0), None, cfg)

        self.assertEqual(result.horizon_unknown_ratio, 1.0)
        self.assertEqual(result.full_unknown_ratio, 1.0)
        self.assertEqual(result.horizon_road_ratio, 0.0)
        self.assertEqual(result.full_road_ratio, 0.0)
        self.assertEqual(result.dist_to_first_unknown_m, 0.0)
        self.assertAlmostEqual(result.first_unknown_xy[0], 10.0)
        self.assertAlmostEqual(result.first_unknown_xy[1], 0.0)
        self.assertTrue(result.needs_scout)
        self.assertTrue(result.should_hold_ugv)
        self.assertIsNone(result.safe_advance_xy)
        self.assertIsNotNone(result.scout_target_xy)
        self.assertAlmostEqual(result.scout_target_xy[0], result.first_unknown_xy[0])
        self.assertAlmostEqual(result.scout_target_xy[1], result.first_unknown_xy[1])
        self.assertGreater(result.sample_count, 0)
        self.assertIn("unknown", result.reason)

    def test_none_grid_clamps_probe_at_goal(self):
        result = csp.analyze_corridor(None, (0.0, 0.0), (6.0, 0.0))
        self.assertAlmostEqual(result.first_unknown_xy[0], 6.0)
        self.assertAlmostEqual(result.first_unknown_xy[1], 0.0)
        self.assertAlmostEqual(result.scout_target_xy[0], 6.0)

        # Degenerate goal: the probe collapses onto the UGV itself.
        result = csp.analyze_corridor(None, (2.0, 3.0), (2.0, 3.0))
        self.assertAlmostEqual(result.first_unknown_xy[0], 2.0)
        self.assertAlmostEqual(result.first_unknown_xy[1], 3.0)

    def test_none_grid_diagonal_probe(self):
        result = csp.analyze_corridor(None, (0.0, 0.0), (30.0, 40.0))
        # 10 m along the UGV -> goal bearing: (6, 8).
        self.assertAlmostEqual(result.first_unknown_xy[0], 6.0)
        self.assertAlmostEqual(result.first_unknown_xy[1], 8.0)

    def test_fully_mapped_road_no_scout_no_hold(self):
        grid = FakeGrid()
        grid.fill_road(0.0, 100.0, -8.0, 8.0)
        result = csp.analyze_corridor(grid, (0.0, 0.0), (40.0, 0.0))

        self.assertEqual(result.horizon_unknown_ratio, 0.0)
        self.assertEqual(result.full_unknown_ratio, 0.0)
        self.assertAlmostEqual(result.horizon_road_ratio, 1.0)
        self.assertAlmostEqual(result.full_road_ratio, 1.0)
        self.assertEqual(result.dist_to_first_unknown_m, math.inf)
        self.assertIsNone(result.first_unknown_xy)
        self.assertIsNone(result.safe_advance_xy)
        self.assertIsNone(result.scout_target_xy)
        self.assertFalse(result.needs_scout)
        self.assertFalse(result.should_hold_ugv)
        self.assertGreater(result.sample_count, 1)

    def test_leapfrog_near_road_far_unknown(self):
        grid = corridor_grid(road_end_m=10.0)
        result = csp.analyze_corridor(grid, (0.0, 0.0), (40.0, 0.0))

        # ~10 m of mapped road, then a blind corridor.
        self.assertAlmostEqual(result.dist_to_first_unknown_m, 10.0)
        self.assertIsNotNone(result.first_unknown_xy)
        self.assertAlmostEqual(result.first_unknown_xy[0], 10.0)
        self.assertGreater(result.horizon_unknown_ratio, 0.35)
        self.assertTrue(result.needs_scout)
        self.assertFalse(result.should_hold_ugv)
        self.assertIsNotNone(result.safe_advance_xy)
        # 10 m frontier - 3 m margin => farthest safe sample at 7 m.
        self.assertAlmostEqual(result.safe_advance_xy[0], 7.0)
        self.assertAlmostEqual(result.safe_advance_xy[1], 0.0)
        # Scout target dives ~4 m past the near edge of the blind spot.
        self.assertIsNotNone(result.scout_target_xy)
        self.assertAlmostEqual(result.scout_target_xy[0], 14.0)
        self.assertTrue(math.isfinite(result.dist_to_first_unknown_m))

    def test_close_frontier_requires_hold(self):
        grid = corridor_grid(road_end_m=3.0)
        result = csp.analyze_corridor(grid, (0.0, 0.0), (40.0, 0.0))

        self.assertAlmostEqual(result.dist_to_first_unknown_m, 3.0)
        self.assertTrue(result.needs_scout)
        self.assertTrue(result.should_hold_ugv)
        self.assertGreaterEqual(result.horizon_unknown_ratio, 0.40)
        # 3 m frontier is inside the 3 m margin: no safe advance point.
        self.assertIsNone(result.safe_advance_xy)

    def test_far_frontier_does_not_hold(self):
        grid = corridor_grid(road_end_m=18.0)
        result = csp.analyze_corridor(grid, (0.0, 0.0), (60.0, 0.0))

        self.assertAlmostEqual(result.dist_to_first_unknown_m, 18.0)
        # 18 m > lookahead * 0.75 and only ~10% of the horizon is unknown.
        self.assertFalse(result.needs_scout)
        self.assertFalse(result.should_hold_ugv)
        self.assertIsNotNone(result.safe_advance_xy)
        self.assertAlmostEqual(result.safe_advance_xy[0], 15.0)

    def test_out_of_bounds_counts_as_unknown(self):
        grid = FakeGrid(width=20, height=16, origin_y=-8.0)
        grid.fill_road(0.0, 30.0, -4.0, 4.0)
        result = csp.analyze_corridor(grid, (0.0, 0.0), (40.0, 0.0))

        self.assertAlmostEqual(result.dist_to_first_unknown_m, 20.0)
        self.assertAlmostEqual(result.first_unknown_xy[0], 20.0)
        self.assertGreater(result.full_unknown_ratio, 0.0)

    def test_unknown_mask_overrides_road_label(self):
        grid = FakeGrid()
        grid.fill_road(0.0, 40.0, -4.0, 4.0)
        grid.fill_road_with_unknown_flag(15.0, 16.0, -4.0, 4.0)
        result = csp.analyze_corridor(grid, (0.0, 0.0), (40.0, 0.0))

        self.assertAlmostEqual(result.dist_to_first_unknown_m, 15.0)
        self.assertAlmostEqual(result.first_unknown_xy[0], 15.0)

    def test_lethal_cell_is_not_road(self):
        grid = FakeGrid()
        grid.fill_road(0.0, 40.0, -4.0, 4.0)
        grid.fill_lethal(10.0, 11.0, -4.0, 4.0)
        # Goal short of the road edge so the endpoint is not an unknown cell.
        result = csp.analyze_corridor(grid, (0.0, 0.0), (39.0, 0.0))

        self.assertLess(result.full_road_ratio, 1.0)
        self.assertIsNone(result.first_unknown_xy)
        self.assertFalse(result.needs_scout)

    def test_global_path_projection_uses_only_remaining_path(self):
        grid = FakeGrid(width=100, height=40, origin_y=-10.0)
        grid.fill_road(0.0, 10.0, -4.0, 4.0)
        path = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]
        result = csp.analyze_corridor(grid, (5.0, 0.0), (20.0, 20.0), path)

        # The 5 m already driven must not count towards the frontier distance.
        self.assertAlmostEqual(result.dist_to_first_unknown_m, 5.0)
        self.assertIsNotNone(result.first_unknown_xy)
        self.assertAlmostEqual(result.first_unknown_xy[0], 10.0)
        self.assertAlmostEqual(result.first_unknown_xy[1], 0.0)

    def test_single_point_path_falls_back_to_straight_line(self):
        grid = corridor_grid(road_end_m=10.0)
        result = csp.analyze_corridor(
            grid, (0.0, 0.0), (40.0, 0.0), [(0.0, 0.0)]
        )
        self.assertAlmostEqual(result.dist_to_first_unknown_m, 10.0)

    def test_non_finite_path_points_are_ignored(self):
        grid = corridor_grid(road_end_m=10.0)
        result = csp.analyze_corridor(
            grid,
            (0.0, 0.0),
            (40.0, 0.0),
            [(float("nan"), 0.0), (0.0, 0.0)],
        )
        self.assertAlmostEqual(result.dist_to_first_unknown_m, 10.0)

    def test_default_config_used_when_none(self):
        grid = corridor_grid(road_end_m=10.0)
        result = csp.analyze_corridor(grid, (0.0, 0.0), (40.0, 0.0), None, None)
        self.assertGreater(result.sample_count, 1)
        self.assertIsNotNone(result.first_unknown_xy)


# ---------------------------------------------------------------------------
# plan_uav_scout_waypoints
# ---------------------------------------------------------------------------
class TestScoutWaypoints(unittest.TestCase):
    def test_camera_standoff_and_yaw_alignment(self):
        cfg = csp.CorridorScoutConfig()
        wps = csp.plan_uav_scout_waypoints(
            (-20.0, 0.0), (-15.0, 0.0), (0.0, 0.0), (40.0, 0.0), "corridor", cfg
        )
        self.assertEqual(len(wps), 2)

        approach = wps[0]
        self.assertAlmostEqual(approach[0], -cfg.camera_standoff_m)
        self.assertAlmostEqual(approach[1], 0.0)
        self.assertAlmostEqual(approach[2], cfg.uav_cruise_alt_m)
        # Yaw points from the standoff point at the target (+X here).
        self.assertAlmostEqual(approach[3], 0.0)

        overflight = wps[1]
        self.assertAlmostEqual(overflight[0], cfg.overflight_past_m)
        self.assertAlmostEqual(overflight[1], 0.0)
        self.assertAlmostEqual(overflight[2], cfg.uav_cruise_alt_m)
        self.assertAlmostEqual(overflight[3], 0.0)

        # Standoff really is the configured distance behind the target.
        self.assertAlmostEqual(
            math.hypot(approach[0] - 0.0, approach[1] - 0.0),
            cfg.camera_standoff_m,
        )
        # Thus the camera's forward axis hits the target.
        self.assertAlmostEqual(math.atan2(0.0 - approach[1], 0.0 - approach[0]), approach[3])

    def test_corridor_yaw_diagonal(self):
        cfg = csp.CorridorScoutConfig()
        wps = csp.plan_uav_scout_waypoints(
            (-15.0, -15.0), (0.0, 0.0), (10.0, 10.0), (30.0, 30.0), "corridor", cfg
        )
        u = 1.0 / math.sqrt(2.0)
        self.assertEqual(len(wps), 2)

        expected_approach = (
            10.0 - cfg.camera_standoff_m * u,
            10.0 - cfg.camera_standoff_m * u,
        )
        self.assertAlmostEqual(wps[0][0], expected_approach[0])
        self.assertAlmostEqual(wps[0][1], expected_approach[1])
        self.assertAlmostEqual(wps[0][3], math.pi / 4.0)

        expected_overflight = (
            10.0 + cfg.overflight_past_m * u,
            10.0 + cfg.overflight_past_m * u,
        )
        self.assertAlmostEqual(wps[1][0], expected_overflight[0])
        self.assertAlmostEqual(wps[1][1], expected_overflight[1])
        self.assertAlmostEqual(wps[1][3], math.pi / 4.0)

    def test_corridor_skips_backtracking_approach(self):
        # UAV is 8 m from the target, ahead of the standoff point: flying back
        # to it would give up > 4 m of progress, so only the overflight stays.
        wps = csp.plan_uav_scout_waypoints(
            (0.0, 8.0), (-15.0, 0.0), (0.0, 0.0), (40.0, 0.0), "corridor"
        )
        self.assertEqual(len(wps), 1)
        self.assertAlmostEqual(wps[0][0], 6.0)
        self.assertAlmostEqual(wps[0][1], 0.0)
        self.assertAlmostEqual(wps[0][2], 7.0)

        # Just behind the standoff point: approach is retained.
        wps = csp.plan_uav_scout_waypoints(
            (-12.0, 0.0), (-15.0, 0.0), (0.0, 0.0), (40.0, 0.0), "corridor"
        )
        self.assertEqual(len(wps), 2)
        self.assertAlmostEqual(wps[0][0], -10.0)

    def test_corridor_does_not_skip_when_uav_too_far(self):
        wps = csp.plan_uav_scout_waypoints(
            (-20.0, 0.0), (-15.0, 0.0), (0.0, 0.0), (40.0, 0.0), "corridor"
        )
        self.assertEqual(len(wps), 2)

    def test_corridor_does_not_skip_when_backtrack_small(self):
        # 9.5 m out: ahead of the standoff point by only 0.5 m.
        wps = csp.plan_uav_scout_waypoints(
            (-9.5, 0.0), (-15.0, 0.0), (0.0, 0.0), (40.0, 0.0), "corridor"
        )
        self.assertEqual(len(wps), 2)
        self.assertAlmostEqual(wps[0][0], -10.0)

    def test_corridor_goal_none_uses_corridor_direction(self):
        wps = csp.plan_uav_scout_waypoints(
            (-20.0, 0.0), (-10.0, 0.0), (0.0, 0.0), None, "corridor"
        )
        self.assertEqual(len(wps), 2)
        self.assertAlmostEqual(wps[0][0], -10.0)
        self.assertAlmostEqual(wps[1][0], 6.0)

    def test_flank_sweep_nearest_side_ordering_from_left(self):
        cfg = csp.CorridorScoutConfig()
        # Target at origin, corridor along +X, so left is +Y.
        wps = csp.plan_uav_scout_waypoints(
            (0.0, 8.0), (-10.0, 0.0), (0.0, 0.0), (20.0, 0.0), "flank_sweep", cfg
        )
        self.assertEqual(len(wps), 3)
        self.assertAlmostEqual(wps[0][0], 0.0)
        self.assertAlmostEqual(wps[0][1], cfg.flank_sweep_offset_m)
        self.assertAlmostEqual(wps[1][1], -cfg.flank_sweep_offset_m)
        # Flank yaws look back at the target.
        self.assertAlmostEqual(wps[0][3], -math.pi / 2.0)
        self.assertAlmostEqual(wps[1][3], math.pi / 2.0)
        # Centre overflight 4 m past the target along the next direction.
        self.assertAlmostEqual(wps[2][0], 4.0)
        self.assertAlmostEqual(wps[2][1], 0.0)
        self.assertAlmostEqual(wps[2][2], cfg.uav_cruise_alt_m)
        self.assertAlmostEqual(wps[2][3], 0.0)

    def test_flank_sweep_nearest_side_ordering_from_right(self):
        cfg = csp.CorridorScoutConfig()
        wps = csp.plan_uav_scout_waypoints(
            (0.0, -8.0), (-10.0, 0.0), (0.0, 0.0), (20.0, 0.0), "flank_sweep", cfg
        )
        self.assertEqual(len(wps), 3)
        self.assertAlmostEqual(wps[0][1], -cfg.flank_sweep_offset_m)
        self.assertAlmostEqual(wps[1][1], cfg.flank_sweep_offset_m)
        self.assertAlmostEqual(wps[0][3], math.pi / 2.0)
        self.assertAlmostEqual(wps[1][3], -math.pi / 2.0)

    def test_flank_sweep_respects_perpendicular_direction(self):
        # Corridor heading +Y (u_dir = (0, 1)): normal is (-1, 0), so the
        # "left" flank sits at -X and the "right" flank at +X.
        cfg = csp.CorridorScoutConfig()
        wps = csp.plan_uav_scout_waypoints(
            (-20.0, 0.0), (0.0, 0.0), (0.0, 10.0), (0.0, 30.0), "flank_sweep", cfg
        )
        self.assertEqual(len(wps), 3)
        self.assertAlmostEqual(wps[0][0], -cfg.flank_sweep_offset_m)
        self.assertAlmostEqual(wps[0][1], 10.0)
        self.assertAlmostEqual(wps[1][0], cfg.flank_sweep_offset_m)
        self.assertAlmostEqual(wps[2][1], 14.0)  # target + 4 * g_dir

    def test_standby_hover_above_ugv(self):
        cfg = csp.CorridorScoutConfig()
        wps = csp.plan_uav_scout_waypoints(
            (10.0, 10.0), (0.0, 0.0), (5.0, 0.0), (20.0, 0.0), "standby", cfg
        )
        self.assertEqual(len(wps), 1)
        self.assertAlmostEqual(wps[0][0], 0.0)
        self.assertAlmostEqual(wps[0][1], 0.0)
        self.assertAlmostEqual(wps[0][2], cfg.uav_cruise_alt_m)
        self.assertAlmostEqual(wps[0][3], 0.0)

    def test_standby_yaw_towards_goal(self):
        wps = csp.plan_uav_scout_waypoints(
            (10.0, 10.0), (0.0, 0.0), (0.0, 0.0), (0.0, 20.0), "standby"
        )
        self.assertEqual(len(wps), 1)
        self.assertAlmostEqual(wps[0][3], math.pi / 2.0)

    def test_standby_without_goal_has_zero_yaw(self):
        wps = csp.plan_uav_scout_waypoints(
            (10.0, 10.0), (1.0, 2.0), (5.0, 5.0), None, "standby"
        )
        self.assertEqual(len(wps), 1)
        self.assertAlmostEqual(wps[0][0], 1.0)
        self.assertAlmostEqual(wps[0][1], 2.0)
        self.assertEqual(wps[0][3], 0.0)

    def test_degenerate_direction_falls_back_to_east(self):
        wps = csp.plan_uav_scout_waypoints(
            (-30.0, 5.0), (5.0, 5.0), (5.0, 5.0), None, "corridor"
        )
        self.assertEqual(len(wps), 2)
        self.assertAlmostEqual(wps[0][0], 5.0 - 10.0)
        self.assertAlmostEqual(wps[0][1], 5.0)
        self.assertAlmostEqual(wps[0][3], 0.0)
        self.assertAlmostEqual(wps[1][0], 5.0 + 6.0)
        self.assertAlmostEqual(wps[1][1], 5.0)

    def test_unknown_mode_defaults_to_corridor(self):
        wps = csp.plan_uav_scout_waypoints(
            (-20.0, 0.0), (-15.0, 0.0), (0.0, 0.0), (40.0, 0.0), "mystery_mode"
        )
        self.assertEqual(len(wps), 2)
        self.assertAlmostEqual(wps[0][0], -10.0)


class TestConfigContract(unittest.TestCase):
    def test_default_values(self):
        cfg = csp.CorridorScoutConfig()
        self.assertEqual(cfg.sample_step_m, 0.5)
        self.assertEqual(cfg.lookahead_m, 20.0)
        self.assertEqual(cfg.unknown_trigger_ratio, 0.35)
        self.assertEqual(cfg.hold_dist_to_unknown_m, 5.5)
        self.assertEqual(cfg.hold_unknown_ratio, 0.40)
        self.assertEqual(cfg.resume_unknown_ratio, 0.22)
        self.assertEqual(cfg.safe_advance_margin_m, 3.0)
        self.assertEqual(cfg.uav_cruise_alt_m, 7.0)
        self.assertEqual(cfg.camera_standoff_m, 10.0)
        self.assertEqual(cfg.overflight_past_m, 6.0)
        self.assertEqual(cfg.flank_sweep_offset_m, 12.0)
        self.assertEqual(cfg.min_retarget_dist_m, 6.0)
        self.assertEqual(cfg.corridor_half_width_m, 1.6)

    def test_assessment_defaults_are_sane(self):
        result = csp.CorridorAssessment()
        self.assertEqual(result.dist_to_first_unknown_m, math.inf)
        self.assertIsNone(result.first_unknown_xy)
        self.assertFalse(result.needs_scout)
        self.assertFalse(result.should_hold_ugv)


if __name__ == "__main__":
    unittest.main()